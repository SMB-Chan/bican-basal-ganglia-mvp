import json
import unittest

import numpy as np

from atlas import ROOT
from model import connect, population, simulate
from selection.core import channel_cue
from selection.dynamics import simulate_channels, window_rates
from selection.learning import update, want_sequence
from selection.run import stimuli
from selection.sequential import bg_gap_series, first_crossing, interpolate, lca
from selection.streaming import assign_channels, common_prefix, item_schedule, rewrites, timeline


class DynamicsTests(unittest.TestCase):
    def test_constant_drive_reproduces_model_simulate_spike_for_spike(self):
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        sim = config["simulation"]
        pop = population(config, None, 11, channels=4)
        graph = connect("D", pop, config, 11)
        noise, initial = stimuli(pop, sim, 11, 99, 0)
        deltas = np.array([5.0, 3.0, 1.0, 0.0])
        spikes = simulate(pop, graph, sim, noise, initial, channel_cue(pop, sim, deltas))
        steps = len(noise)
        on = np.arange(steps) >= sim["baseline_ms"]
        drive = np.tile(deltas, (steps, 1))
        counts = simulate_channels(pop, graph, sim, None, initial, on, drive, drive, 4, noise=noise)
        gpi = pop.cell_type == pop.names.index("GPi")
        expected = np.stack([spikes[:, gpi & (pop.channel == k)].sum(axis=1) for k in range(4)], axis=1)
        np.testing.assert_array_equal(counts, expected)
        expected_rates = [spikes[-200:, gpi & (pop.channel == k)].sum() * (1000 / 200) / 45 for k in range(4)]
        np.testing.assert_allclose(window_rates(counts, steps, 200, 45), expected_rates)


class StreamingTests(unittest.TestCase):
    def test_lineages_follow_longest_common_prefix(self):
        k = 4
        slots, nxt = assign_channels([None] * k, [{"text": "家"}, {"text": "火"}], k, 0)
        self.assertEqual(slots, [(0, 0), (1, 1), None, None])
        previous = [("家", 0), ("火", 1), None, None]
        slots, nxt = assign_channels(previous, [{"text": "火計"}, {"text": "家計"}, {"text": "化"}], k, nxt)
        self.assertEqual(slots, [(1, 0), (0, 1), (2, 2), None])
        schedule = item_schedule([[{"text": "家"}], [{"text": "家計"}, {"text": "火形"}]], k)
        self.assertEqual(schedule[1][0], (0, 0))

    def test_rewrites_and_timeline(self):
        self.assertEqual(common_prefix("家計を", "家系"), 1)
        shown = [("家", 0), ("家計", 0), ("火刑", 1), ("家計を", 0)]
        self.assertEqual(rewrites(shown), (0 + 2 + 2, 2))
        keys, reads, total = timeline(3, {"baseline_ms": 200, "keystroke_ms": 150, "final_hold_ms": 300})
        self.assertEqual((keys, reads, total), ([200, 350, 500], [350, 500], 800))


class SequentialTests(unittest.TestCase):
    def test_helpers(self):
        counts = np.zeros((100, 2), dtype=np.uint8)
        counts[50:, 1] = 9
        t, rates = bg_gap_series(counts, np.zeros(2), 50, 45)
        self.assertEqual(t[0], 50)
        np.testing.assert_allclose(rates[-1], [0, 200])
        self.assertEqual(first_crossing(np.array([0, 1, 3, 2]), 2), 2)
        self.assertIsNone(first_crossing(np.array([0, 1]), 5))
        self.assertTrue(np.isnan(interpolate([100, 200], [0.5, 0.9], 50)))
        self.assertAlmostEqual(interpolate([200, 100], [0.9, 0.5], 150), 0.7)
        x = lca(np.array([[1.0, 0.0]] * 300), 100, 0.1, 0.1)
        self.assertTrue((x >= 0).all() and x[-1, 0] > x[-1, 1])


class LearningTests(unittest.TestCase):
    def test_update_and_wants(self):
        q = np.zeros(3)
        update(q, 0, 2, 0.5)
        np.testing.assert_allclose(q, [0, 0, 0.5])
        update(q, 2, 2, 0.5)
        np.testing.assert_allclose(q, [0, 0, 0.75])
        self.assertEqual(want_sequence(11, 0, 3, 2, 4, 10, 1.0), [2] * 10)
        wants = want_sequence(11, 1, 3, 2, 4, 2000, 0.8)
        self.assertAlmostEqual(np.mean(np.array(wants) == 2), 0.8, delta=0.03)


class PinnedDataTests(unittest.TestCase):
    def test_prefix_candidates_cover_every_prefix(self):
        selection = ROOT / "selection"
        prefix = json.loads((selection / "data" / "ajimee_zenz_prefix_candidates.json").read_text(encoding="utf-8"))
        static = json.loads((selection / "data" / "ajimee_zenz_candidates.json").read_text(encoding="utf-8"))["items"]
        self.assertEqual([r["item"] for r in prefix["items"]], list(range(200)))
        self.assertEqual(sum(len(r["steps"]) for r in prefix["items"]), 5820)
        empty = 0
        for row, item in zip(prefix["items"], static):
            self.assertEqual(len(row["steps"]), len(item["input"]))
            self.assertTrue(row["steps"][0] and row["steps"][-1])
            for cands in row["steps"]:
                empty += not cands
                logp = [c["logprob"] for c in cands]
                self.assertLessEqual(len(cands), 4)
                self.assertEqual(logp, sorted(logp, reverse=True))
        self.assertEqual(empty, 5)

    def test_committed_runs_match_their_manifests(self):
        import hashlib
        for name in ("results_sequential", "results_sequential_scaled3", "results_learning", "results_streaming"):
            out = ROOT / "selection" / name
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            for file, digest in manifest["files_sha256"].items():
                with self.subTest(run=name, file=file):
                    self.assertEqual(hashlib.sha256((out / file).read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
