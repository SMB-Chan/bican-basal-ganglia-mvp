"""Stage 5: learning from user confirmations; BG with value-modulated D1/D2 drive vs MRU and tabular rules."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from atlas import ROOT, load_atlas
from model import connect, population, simulate
from run import rates, write_csv
from selection.core import candidate_deltas
from selection.dynamics import cell_masks
from selection.run import CALIBRATION, stimuli

HERE = Path(__file__).resolve().parent
TRIAL_NOISE, WANTS, MAPPING, TABLE_NOISE = 60, 61, 62, 63
METHODS = ("no_learning", "mru", "tabular", "noisy_tabular", "bg_d1d2", "bg_d1")


def opponent_cue(pop, sim, d1_channel, d2_channel):
    d1, d2, stn, _ = cell_masks(pop)
    common = sim["cue_common_mv"] * (d1 | d2) + sim["cue_stn_common_mv"] * stn
    return common + d1 * np.asarray(d1_channel)[pop.channel] + d2 * np.asarray(d2_channel)[pop.channel]


def gpi_channel_rates(pop, spikes, sim, k):
    _, cue = rates(spikes, sim)
    gpi = pop.cell_type == pop.names.index("GPi")
    return np.array([cue[gpi & (pop.channel == ch)].mean() for ch in range(k)])


def want_sequence(seed, scenario, item, preferred, n, presentations, probability):
    rng = np.random.default_rng(np.random.SeedSequence([seed, WANTS, scenario, item]))
    others = [c for c in range(n) if c != preferred]
    return [preferred if rng.random() < probability else int(rng.choice(others)) for _ in range(presentations)]


def update(q, shown, wanted, rate):
    q[wanted] += rate * (1 - q[wanted])
    if shown != wanted:
        q[shown] += rate * (0 - q[shown])


def execute(config, protocol, out, data, seeds, max_items=None):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    k = protocol["channels"]
    p = protocol["learning"]
    sim = config["simulation"]
    cand_path = HERE / "data" / "ajimee_zenz_candidates.json"
    items = json.loads(cand_path.read_text(encoding="utf-8"))["items"]
    usable = [(i, it) for i, it in enumerate(items) if any(c["correct"] for c in it["candidates"])]
    usable = usable[:max_items] if max_items else usable
    atlas, atlas_info = load_atlas(data)
    rows = []
    for seed in seeds:
        pop = population(config, atlas, seed, channels=k)
        graph = connect(protocol["condition"], pop, config, seed)
        calibration = []
        for r in range(protocol["calibration_runs"]):
            noise, initial = stimuli(pop, sim, seed, CALIBRATION, r)
            spikes = simulate(pop, graph, sim, noise, initial, opponent_cue(pop, sim, np.zeros(k), np.zeros(k)))
            calibration.append(gpi_channel_rates(pop, spikes, sim, k))
        calibration = np.mean(calibration, axis=0)
        for scenario, probability in enumerate(p["consistent_probability"]):
            for number, item in usable:
                cands = item["candidates"]
                n = len(cands)
                preferred = next(j for j, c in enumerate(cands) if c["correct"])
                delta = candidate_deltas([c["logprob"] for c in cands], p["top_delta_mv"], p["gain_mv_per_nat"])
                wants = want_sequence(seed, scenario, number, preferred, n, p["presentations"], probability)
                q = {m: np.zeros(n) for m in METHODS}
                last = None
                table_rng = np.random.default_rng(np.random.SeedSequence([seed, TABLE_NOISE, scenario, number]))
                for t, wanted in enumerate(wants):
                    shown = {"no_learning": 0, "mru": 0 if last is None else last,
                             "tabular": int(np.argmax(delta + p["value_drive_mv"] * q["tabular"])),
                             "noisy_tabular": int(np.argmax(delta + p["value_drive_mv"] * q["noisy_tabular"]
                                                            + protocol["static_noise_sigma_mv"] * table_rng.standard_normal(n)))}
                    mapping = np.random.default_rng(np.random.SeedSequence([seed, MAPPING, number, t])).permutation(k)[:n]
                    noise, initial = stimuli(pop, sim, seed, TRIAL_NOISE, (scenario * 1000 + number) * 100 + t)
                    for m in ("bg_d1d2", "bg_d1"):
                        value = p["value_drive_mv"] * q[m]
                        d1, d2 = np.zeros(k), np.zeros(k)
                        d1[mapping] = delta + value
                        d2[mapping] = delta - value if m == "bg_d1d2" else delta
                        spikes = simulate(pop, graph, sim, noise, initial, opponent_cue(pop, sim, d1, d2))
                        readout = gpi_channel_rates(pop, spikes, sim, k)[mapping] - calibration[mapping]
                        best = np.flatnonzero(np.isclose(readout, readout.min(), rtol=0, atol=1e-10))
                        shown[m] = int(best[0])
                    for m in METHODS:
                        rows.append({"seed": seed, "scenario": scenario, "consistent_probability": probability,
                                     "item": number, "presentation": t + 1, "preferred": preferred, "wanted": wanted,
                                     "method": m, "shown": shown[m], "correct": int(shown[m] == wanted)})
                        if m not in ("no_learning", "mru"):
                            update(q[m], shown[m], wanted, p["learning_rate"])
                    last = wanted
            print(f"seed {seed}  scenario {scenario} done", flush=True)
    write_csv(out / "presentations.csv", rows)
    manifest = {"protocol": protocol, "seeds": seeds, "items": len(usable), "atlas": atlas_info, "config": config,
                "candidates_file_sha256": hashlib.sha256(cand_path.read_bytes()).hexdigest(),
                "software": {"python": platform.python_version(), "numpy": np.__version__},
                "files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir())}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def analyze(out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    p = protocol["learning"]
    with (out / "presentations.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = sorted({int(r["item"]) for r in rows})
    seeds = manifest["seeds"]
    n_pres = p["presentations"]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    boot = rng.integers(len(items), size=(protocol["bootstrap_replicates"], len(items)))
    summary, curves = [], []
    hyp = {}
    for scenario, probability in enumerate(p["consistent_probability"]):
        acc = {m: np.zeros((len(items), len(seeds), n_pres)) for m in METHODS}
        for r in rows:
            if int(r["scenario"]) != scenario:
                continue
            acc[r["method"]][items.index(int(r["item"])), seeds.index(int(r["seed"])), int(r["presentation"]) - 1] = \
                float(r["correct"])
        later = {m: a[:, :, 1:].mean(axis=(1, 2)) for m, a in acc.items()}
        for m in METHODS:
            row = {"consistent_probability": probability, "method": m, "items": len(items),
                   "accuracy_first": float(acc[m][:, :, 0].mean()), "accuracy_2_to_10": float(later[m].mean())}
            for ref in ("tabular", "mru"):
                d = later[m] - later[ref]
                bd = np.array([d[idx].mean() for idx in boot])
                row[f"minus_{ref}_points"] = float(100 * d.mean())
                row[f"minus_{ref}_ci_low"], row[f"minus_{ref}_ci_high"] = (100 * np.percentile(bd, [2.5, 97.5])).tolist()
            summary.append(row)
            for t in range(n_pres):
                curves.append({"consistent_probability": probability, "method": m, "presentation": t + 1,
                               "accuracy": float(acc[m][:, :, t].mean())})
        bg = next(r for r in summary if r["consistent_probability"] == probability and r["method"] == "bg_d1d2")
        hyp[f"H7_p{probability:g}"] = bool(bg["minus_tabular_ci_low"] > -p["noninferiority_margin_points"])
    write_csv(out / "summary.csv", summary)
    write_csv(out / "curves.csv", curves)
    (out / "summary.json").write_text(json.dumps(hyp, indent=2) + "\n", encoding="utf-8")
    figure(out, curves, p)
    for r in summary:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(hyp)


def figure(out, curves, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "xtick.color": "#666666", "ytick.color": "#666666",
                         "savefig.dpi": 170})
    style = {"no_learning": ("No learning", "#9c9c9c", "-"), "mru": ("Most recent", "#f47230", "-"),
             "tabular": ("Tabular value", "#257de0", "-"), "noisy_tabular": ("Tabular + noise", "#257de0", "--"),
             "bg_d1d2": ("Basal ganglia D1/D2", "#00b894", "-"), "bg_d1": ("Basal ganglia D1 only", "#00b894", "--")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True, sharey=True)
    for ax, probability in zip(axes, p["consistent_probability"]):
        for m, (label, color, ls) in style.items():
            rows = [r for r in curves if r["consistent_probability"] == probability and r["method"] == m]
            ax.plot([r["presentation"] for r in rows], [100 * r["accuracy"] for r in rows], color=color, ls=ls,
                    lw=2, marker="o", ms=4, label=label)
        ax.set(xlabel="Presentation", xticks=range(1, p["presentations"] + 1), ylim=(0, 102),
               title=f"User wants preferred candidate with p = {probability:g}")
    axes[0].set_ylabel("Shown = wanted (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out / "learning.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "atlas_data")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if not args.analyze_only:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        protocol = json.loads((HERE / "protocol_dynamic.json").read_text(encoding="utf-8"))
        execute(config, protocol, args.out, args.data, args.seeds or protocol["seeds"], args.max_items)
    analyze(args.out)


if __name__ == "__main__":
    main()
