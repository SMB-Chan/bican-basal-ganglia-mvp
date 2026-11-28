"""Simulate K-channel selection on synthetic cues and on fixed zenz candidates for AJIMEE-Bench."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from atlas import ROOT, load_atlas
from model import connect, population, simulate, ticks
from run import rates, write_csv
from selection.core import candidate_deltas, channel_cue

HERE = Path(__file__).resolve().parent
# SeedSequence stream identifiers; graphs use the model's own streams 0 and 1.
CALIBRATION, EQUAL, PSYCHOMETRIC, IME_NOISE, IME_MAPPING = 32, 33, 34, 31, 30


def stimuli(pop, sim, seed, stream, index):
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream, index]))
    n = len(pop.cell_type)
    steps = ticks(sim["baseline_ms"], sim["dt_ms"]) + ticks(sim["cue_ms"], sim["dt_ms"])
    initial = rng.uniform(sim["reset_mv"], sim["threshold_mv"], n)
    noise = rng.standard_normal((steps, n)) * sim["noise_mv_sqrt_ms"] * np.sqrt(sim["dt_ms"])
    return noise, initial


def run_trial(pop, graph, sim, seed, stream, index, deltas, channels):
    noise, initial = stimuli(pop, sim, seed, stream, index)
    start = time.perf_counter()
    spikes = simulate(pop, graph, sim, noise, initial, channel_cue(pop, sim, deltas))
    elapsed = time.perf_counter() - start
    base, cue = rates(spikes, sim)
    gpi = pop.cell_type == pop.names.index("GPi")
    row = {}
    for ch in range(channels):
        use = gpi & (pop.channel == ch)
        row[f"gpi_base_ch{ch}_hz"] = float(base[use].mean())
        row[f"gpi_cue_ch{ch}_hz"] = float(cue[use].mean())
    return row, elapsed


def synthetic_plan(protocol):
    k = protocol["channels"]
    plan = [("calibration", CALIBRATION, t, None, 0.0) for t in range(protocol["calibration_equal_trials"])]
    plan += [("equal", EQUAL, t, None, 0.0) for t in range(protocol["equal_trials"])]
    t = 0
    for delta in protocol["psychometric_deltas_mv"]:
        for target in range(k):
            for _ in range(protocol["psychometric_repeats_per_channel"]):
                plan.append(("psychometric", PSYCHOMETRIC, t, target, delta))
                t += 1
    return plan


def load_candidates(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["manifest"], data["items"]


def execute(config, protocol, out, data, seeds, max_items=None):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    k = protocol["channels"]
    sim = config["simulation"]
    ime = protocol["ime"]
    cand_path = HERE / ime["candidates_file"]
    cand_manifest, items = load_candidates(cand_path)
    items = items[:max_items] if max_items else items
    atlas, atlas_info = load_atlas(data)
    out.mkdir(parents=True, exist_ok=True)
    synthetic, ime_rows, timing = [], [], []
    for seed in seeds:
        pop = population(config, atlas, seed, channels=k)
        graph = connect(protocol["condition"], pop, config, seed)
        for phase, stream, index, target, delta in synthetic_plan(protocol):
            deltas = np.zeros(k)
            if target is not None:
                deltas[target] = delta
            row, elapsed = run_trial(pop, graph, sim, seed, stream, index, deltas, k)
            synthetic.append({"seed": seed, "phase": phase, "trial": index,
                              "target_channel": target, "delta_mv": delta, **row})
            timing.append({"seed": seed, "kind": phase, "seconds": elapsed})
        print(f"seed {seed:>2}  synthetic done", flush=True)
        for number, item in enumerate(items):
            cands = item["candidates"]
            if len(cands) < 2:
                continue
            # Candidate j (rank order) is shown on channel mapping[j]; remaining channels stay at zero drive.
            mapping = np.random.default_rng(np.random.SeedSequence([seed, IME_MAPPING, number])).permutation(k)
            logprobs = [c["logprob"] for c in cands]
            for gain in ime["gains_mv_per_nat"]:
                deltas = np.zeros(k)
                deltas[mapping[:len(cands)]] = candidate_deltas(logprobs, ime["top_delta_mv"], gain)
                row, elapsed = run_trial(pop, graph, sim, seed, IME_NOISE, number, deltas, k)
                ime_rows.append({"seed": seed, "item": number, "index": item["index"], "gain_mv_per_nat": gain,
                                 "n_candidates": len(cands),
                                 **{f"channel_of_rank{j}": int(mapping[j]) if j < len(cands) else -1 for j in range(k)},
                                 **{f"delta_ch{ch}_mv": float(deltas[ch]) for ch in range(k)}, **row})
                timing.append({"seed": seed, "kind": "ime", "seconds": elapsed})
        print(f"seed {seed:>2}  {len(items)} IME items done", flush=True)

    write_csv(out / "synthetic_trials.csv", synthetic)
    write_csv(out / "ime_trials.csv", ime_rows)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    write_csv(out / "timing.csv", timing)  # wall-clock, not reproducible; excluded from hashes
    manifest = {
        "protocol": protocol, "seeds": seeds, "items_used": len(items), "atlas": atlas_info,
        "candidates_file_sha256": hashlib.sha256(cand_path.read_bytes()).hexdigest(),
        "candidates_manifest": cand_manifest, "config": config,
        "software": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "files_sha256": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "atlas_data")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-items", type=int, help="smoke test on the first N benchmark items")
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    execute(config, protocol, args.out, args.data, args.seeds or protocol["seeds"], args.max_items)


if __name__ == "__main__":
    main()
