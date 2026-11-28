import hashlib
import json
import unittest

import numpy as np

from atlas import ROOT
from model import population
from selection.core import (auroc, candidate_deltas, channel_cue, choose, noisy_argmax_probabilities,
                            readout_values, selective_accuracy)

SELECTION = ROOT / "selection"


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

    def test_two_channels_keep_original_labels_and_four_channels_keep_positions(self):
        two = population(self.config, None, 11)
        rng = np.random.default_rng(np.random.SeedSequence([11, 0]))
        counts = [g["n"] for g in self.config["groups"].values()]
        original = np.concatenate([rng.permutation(np.repeat([0, 1], n // 2)) for n in counts])
        np.testing.assert_array_equal(two.channel, original)
        four = population(self.config, None, 11, channels=4)
        np.testing.assert_array_equal(four.xyz, two.xyz)
        for t in range(len(four.names)):
            np.testing.assert_array_equal(np.bincount(four.channel[four.cell_type == t], minlength=4),
                                          np.full(4, counts[t] // 4))
        with self.assertRaises(ValueError):
            population(self.config, None, 11, channels=3)

    def test_channel_cue_adds_drive_only_to_striatal_cells_of_each_channel(self):
        pop = population(self.config, None, 11, channels=4)
        sim = self.config["simulation"]
        deltas = np.array([0.0, 1.0, 2.5, 5.0])
        difference = channel_cue(pop, sim, deltas) - channel_cue(pop, sim, np.zeros(4))
        spn = np.isin(pop.cell_type, [0, 1])
        np.testing.assert_allclose(difference, deltas[pop.channel] * spn)


class SelectorTests(unittest.TestCase):
    def test_candidate_deltas(self):
        np.testing.assert_allclose(candidate_deltas([-1.0, -2.0, -9.0], 5.0, 1.0), [5.0, 4.0, 0.0])
        np.testing.assert_allclose(candidate_deltas([-3.0, -1.0], 5.0, 2.0), [1.0, 5.0])

    def test_readouts_and_ties(self):
        base, cue, cal = [40, 40, 40, 40], [30, 35, 30, 41], [38, 40, 32, 40]
        self.assertEqual(choose(readout_values("absolute", base, cue), [0, 1, 2, 3]), ([0, 2], 0.0))
        winners, conf = choose(readout_values("calibrated", base, cue, cal), [0, 1, 2, 3])
        self.assertEqual(winners, [0])
        self.assertAlmostEqual(conf, 3.0)  # values -8, -5, -2, 1
        self.assertEqual(choose(readout_values("absolute", base, cue), [1, 3])[0], [1])
        with self.assertRaises(ValueError):
            readout_values("calibrated", base, cue)

    def test_auroc_matches_pairwise_definition_with_fractional_labels(self):
        rng = np.random.default_rng(0)
        scores = rng.integers(0, 5, 60).astype(float)
        labels = rng.choice([0.0, 0.5, 1.0], 60)
        pos, neg = labels, 1 - labels
        wins = (scores[:, None] > scores[None]) + 0.5 * (scores[:, None] == scores[None])
        expected = (pos[:, None] * neg[None] * wins).sum() / (pos.sum() * neg.sum())
        self.assertAlmostEqual(auroc(scores, labels), expected)
        self.assertEqual(auroc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)
        self.assertEqual(auroc([1, 2, 3, 4], [1, 1, 0, 0]), 0.0)

    def test_noisy_argmax_limits_and_selective_accuracy(self):
        rng = np.random.default_rng(1)
        np.testing.assert_array_equal(noisy_argmax_probabilities([0, 3, 1], 0, 10, rng), [0, 1, 0])
        p = noisy_argmax_probabilities([0, 0.01, 0, 0], 1000, 40000, rng)
        np.testing.assert_allclose(p, 0.25, atol=0.02)
        self.assertEqual(selective_accuracy([3, 2, 1, 0], [1, 1, 0, 0], 0.5), 1.0)
        self.assertEqual(selective_accuracy([3, 2, 1, 0], [1, 1, 0, 0], 1.0), 0.5)


class CandidateFileTests(unittest.TestCase):
    def test_pinned_candidates_are_consistent(self):
        data = json.loads((SELECTION / "data" / "ajimee_zenz_candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(data["manifest"]["benchmark_sha256"],
                         "e9eb668fd6aa14b1e26436f429b5550108af0a1dfd443b8cea0bcb3ab3028fca")
        self.assertEqual(len(data["items"]), 200)
        for item in data["items"]:
            cands = item["candidates"]
            self.assertTrue(2 <= len(cands) <= 4)
            self.assertEqual(len({c["text"] for c in cands}), len(cands))
            logp = [c["logprob"] for c in cands]
            self.assertEqual(logp, sorted(logp, reverse=True))
            self.assertTrue(all(c["correct"] == (c["text"] in item["expected_output"]) for c in cands))

    def test_committed_results_match_manifest(self):
        results = SELECTION / "results"
        manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
        for name, digest in manifest["files_sha256"].items():
            self.assertEqual(hashlib.sha256((results / name).read_bytes()).hexdigest(), digest)
        cand = SELECTION / "data" / "ajimee_zenz_candidates.json"
        self.assertEqual(hashlib.sha256(cand.read_bytes()).hexdigest(), manifest["candidates_file_sha256"])


if __name__ == "__main__":
    unittest.main()
