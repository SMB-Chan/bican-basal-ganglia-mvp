"""Stage 3: live conversion, one kana per 150 ms; BG vs argmax, hysteresis, noise-matched argmax and LCA."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from atlas import ROOT, load_atlas
from model import connect, population
from run import write_csv
from selection.core import candidate_deltas
from selection.dynamics import simulate_channels, window_rates

HERE = Path(__file__).resolve().parent
CAL_STREAM, ITEM_STREAM, NOISY = 70, 71, 72


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def assign_channels(previous, candidates, k, next_lineage):
    """previous: list of (text, lineage) or None per channel. Returns new per-channel list and next lineage id.

    Candidates go to the channel whose previous text shares the longest common prefix (greedy over all pairs,
    ties to the higher-ranked candidate, then the lower channel); unmatched candidates start new lineages in
    the lowest free channels.
    """
    pairs = []
    for j, c in enumerate(candidates):
        for ch in range(k):
            if previous[ch] is not None:
                lcp = common_prefix(c["text"], previous[ch][0])
                if lcp > 0:
                    pairs.append((-lcp, j, ch))
    pairs.sort()
    slots = [None] * k
    placed = set()
    for _, j, ch in pairs:
        if j in placed or slots[ch] is not None:
            continue
        slots[ch] = (j, previous[ch][1])
        placed.add(j)
    for j in range(len(candidates)):
        if j in placed:
            continue
        ch = slots.index(None)
        slots[ch] = (j, next_lineage)
        next_lineage += 1
    return slots, next_lineage


def item_schedule(steps, k):
    """Per keystroke: list of channel slots (candidate index, lineage) or None."""
    previous = [None] * k
    lineage = 0
    schedule = []
    for cands in steps:
        slots, lineage = assign_channels(previous, cands, k, lineage)
        schedule.append(slots)
        previous = [None if s is None else (cands[s[0]]["text"], s[1]) for s in slots]
    return schedule


def timeline(n_steps, p):
    """Keystroke onset times, display read times (end of window) and total length in ms."""
    keys = [p["baseline_ms"] + s * p["keystroke_ms"] for s in range(n_steps)]
    reads = [keys[s + 1] for s in range(n_steps - 1)]
    total = keys[-1] + p["final_hold_ms"]
    return keys, reads, total


def channel_drive(steps, schedule, keys, total, k, gain, top):
    drive = np.zeros((total, k))
    for s, (cands, slots) in enumerate(zip(steps, schedule)):
        delta = candidate_deltas([c["logprob"] for c in cands], top, gain)
        end = keys[s + 1] if s + 1 < len(keys) else total
        for ch, slot in enumerate(slots):
            if slot is not None:
                drive[keys[s]:end, ch] = delta[slot[0]]
    return drive


def display_sequence(choose, steps, schedule, reads, total, p):
    """choose(step, read_end_ms, window_ms, occupied channels) -> channel; returns [(text, lineage), ...]."""
    shown = []
    for s in range(len(steps)):
        last = s == len(steps) - 1
        end = total if last else reads[s]
        window = p["final_window_ms"] if last else p["display_window_ms"]
        slots = schedule[s]
        ch = choose(s, end, window, [c for c in range(len(slots)) if slots[c] is not None])
        j, lineage = slots[ch]
        shown.append((steps[s][j]["text"], lineage))
    return shown


def rewrites(shown):
    texts = [t for t, _ in shown]
    chars = sum(len(a) - common_prefix(a, b) for a, b in zip(texts, texts[1:]))
    switches = sum(a[1] != b[1] for a, b in zip(shown, shown[1:]))
    return chars, switches


def by_rank_channel(schedule_s, rank):
    return next(ch for ch, slot in enumerate(schedule_s) if slot is not None and slot[0] == rank)


def deterministic_displays(steps, schedule, reads, total, p, gain):
    """Selectors without randomness (computed once per item and gain): argmax, hysteresis, LCA."""
    out = {}
    out["argmax"] = display_sequence(lambda s, e, w, occ: by_rank_channel(schedule[s], 0), steps, schedule, reads, total, p)
    for h in p["hysteresis_nats"]:
        state = {"lineage": None}

        def choose(s, e, w, occ, h=h, state=state):
            cands, slots = steps[s], schedule[s]
            top = by_rank_channel(slots, 0)
            keep = next((ch for ch in occ if slots[ch][1] == state["lineage"]), None)
            if keep is not None and cands[slots[keep][0]]["logprob"] >= cands[0]["logprob"] - h:
                return keep
            state["lineage"] = slots[top][1]
            return top

        out[f"hysteresis_{h:g}"] = display_sequence(choose, steps, schedule, reads, total, p)
    keys, _, _ = timeline(len(steps), p)
    drive = channel_drive(steps, schedule, keys, total, len(schedule[0]), gain, p["top_delta_mv"])
    for tau in p["lca"]["tau_ms"]:
        for beta in p["lca"]["inhibition"]:
            x = np.zeros(drive.shape[1])
            trace = np.zeros_like(drive)
            for t in range(total):
                x = np.maximum(0.0, x + (drive[t] - p["lca"]["leak"] * x - beta * (x.sum() - x)) / tau)
                trace[t] = x

            def lca_choose(s, e, w, occ, trace=trace):
                values = trace[e - 1, occ]
                best = np.flatnonzero(values == values.max())
                ranks = [schedule[s][occ[b]][0] for b in best]
                return occ[best[int(np.argmin(ranks))]]

            out[f"lca_tau{tau:g}_b{beta:g}"] = display_sequence(lca_choose, steps, schedule, reads, total, p)
    return out


def noisy_displays(steps, schedule, reads, total, p, gain, rng):
    def noisy(s, e, w, occ):
        cands, slots = steps[s], schedule[s]
        delta = candidate_deltas([c["logprob"] for c in cands], p["top_delta_mv"], gain)
        sigma = p["noise_sigma_display_mv"] if w == p["display_window_ms"] else p["static_sigma_mv"]
        return by_rank_channel(slots, int(np.argmax(delta + sigma * rng.standard_normal(len(delta)))))

    return display_sequence(noisy, steps, schedule, reads, total, p)


def record(rows, seed, number, gain, method, seq, n_steps, expected):
    chars, switches = rewrites(seq)
    rows.append({"seed": seed, "item": number, "gain_mv_per_nat": gain, "method": method, "keystrokes": n_steps,
                 "final_text": seq[-1][0], "final_correct": int(seq[-1][0] in expected),
                 "rewritten_chars": chars, "lineage_switches": switches})


def load_items():
    prefix = json.loads((HERE / "data" / "ajimee_zenz_prefix_candidates.json").read_text(encoding="utf-8"))
    static = json.loads((HERE / "data" / "ajimee_zenz_candidates.json").read_text(encoding="utf-8"))["items"]
    rows = sorted(prefix["items"], key=lambda r: r["item"])
    if [r["item"] for r in rows] != list(range(len(static))):
        raise ValueError("Prefix candidates must cover every benchmark item once")
    items = []
    for r in rows:
        steps = []
        for cands in r["steps"]:
            # 5 of 5,820 prefixes produced no complete beam; the display then keeps the previous candidates.
            steps.append(cands if cands else steps[-1])
        items.append((steps, static[r["item"]]["expected_output"]))
    return prefix["manifest"], items


def execute(config, protocol, out, data, seeds, max_items=None):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    k = protocol["channels"]
    p = {**protocol["streaming"], "static_sigma_mv": protocol["static_noise_sigma_mv"]}
    sim = config["simulation"]
    prefix_manifest, items = load_items()
    items = items[:max_items] if max_items else items
    atlas, atlas_info = load_atlas(data)
    rows = []
    plans = [(item_schedule(steps, k), *timeline(len(steps), p)) for steps, _ in items]
    for number, ((steps, expected), (schedule, keys, reads, total)) in enumerate(zip(items, plans)):
        for gain in p["gains_mv_per_nat"]:
            for method, seq in deterministic_displays(steps, schedule, reads, total, p, gain).items():
                record(rows, -1, number, gain, method, seq, len(steps), expected)
    print("deterministic selectors done", flush=True)
    for seed in seeds:
        pop = population(config, atlas, seed, channels=k)
        graph = connect(protocol["condition"], pop, config, seed)
        cells = int(((pop.cell_type == pop.names.index("GPi")) & (pop.channel == 0)).sum())
        cal = []
        for r in range(protocol["calibration_runs"]):
            rng = np.random.default_rng(np.random.SeedSequence([seed, CAL_STREAM, r]))
            initial = rng.uniform(sim["reset_mv"], sim["threshold_mv"], len(pop.cell_type))
            steps = p["baseline_ms"] + p["calibration_cue_ms"]
            on = np.arange(steps) >= p["baseline_ms"]
            zero = np.zeros((steps, k))
            counts = simulate_channels(pop, graph, sim, rng, initial, on, zero, zero, k)
            cal.append(counts[p["baseline_ms"] + p["calibration_skip_ms"]:].mean(axis=0) * 1000.0 / cells)
        calibration = np.mean(cal, axis=0)
        for number, ((steps, expected), (schedule, keys, reads, total)) in enumerate(zip(items, plans)):
            on = np.arange(total) >= keys[0]
            for gain in p["gains_mv_per_nat"]:
                rng = np.random.default_rng(np.random.SeedSequence([seed, NOISY, number, int(gain * 1000)]))
                record(rows, seed, number, gain, "noisy_argmax",
                       noisy_displays(steps, schedule, reads, total, p, gain, rng), len(steps), expected)
                drive = channel_drive(steps, schedule, keys, total, k, gain, p["top_delta_mv"])
                net_rng = np.random.default_rng(np.random.SeedSequence([seed, ITEM_STREAM, number]))
                initial = net_rng.uniform(sim["reset_mv"], sim["threshold_mv"], len(pop.cell_type))
                counts = simulate_channels(pop, graph, sim, net_rng, initial, on, drive, drive, k)

                def bg_choose(s, e, w, occ, counts=counts, schedule=schedule):
                    values = window_rates(counts, e, w, cells)[occ] - calibration[occ]
                    best = np.flatnonzero(np.isclose(values, values.min(), rtol=0, atol=1e-10))
                    ranks = [schedule[s][occ[b]][0] for b in best]
                    return occ[best[int(np.argmin(ranks))]]

                record(rows, seed, number, gain, "bg",
                       display_sequence(bg_choose, steps, schedule, reads, total, p), len(steps), expected)
        print(f"seed {seed} done", flush=True)
    write_csv(out / "items.csv", rows)
    manifest = {"protocol": protocol, "seeds": seeds, "items": len(items), "atlas": atlas_info, "config": config,
                "prefix_candidates_manifest": prefix_manifest,
                "prefix_candidates_sha256": hashlib.sha256(
                    (HERE / "data" / "ajimee_zenz_prefix_candidates.json").read_bytes()).hexdigest(),
                "software": {"python": platform.python_version(), "numpy": np.__version__},
                "files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir())}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def analyze(out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    with (out / "items.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = sorted({int(r["item"]) for r in rows})
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    boot = rng.integers(len(items), size=(protocol["bootstrap_replicates"], len(items)))
    summary, hyp = [], {}
    for gain in protocol["streaming"]["gains_mv_per_nat"]:
        sub = [r for r in rows if float(r["gain_mv_per_nat"]) == gain]
        methods = list(dict.fromkeys(r["method"] for r in sub))
        per = {}
        for m in methods:
            arr = {key: np.zeros(len(items)) for key in ("final_correct", "rewritten_chars", "lineage_switches")}
            n = np.zeros(len(items))
            for r in sub:
                if r["method"] == m:
                    i = items.index(int(r["item"]))
                    n[i] += 1
                    for key in arr:
                        arr[key][i] += float(r[key])
            per[m] = {key: v / n for key, v in arr.items()}
        for m in methods:
            row = {"gain_mv_per_nat": gain, "method": m, "items": len(items),
                   "final_accuracy": float(per[m]["final_correct"].mean()),
                   "rewritten_chars_per_item": float(per[m]["rewritten_chars"].mean()),
                   "lineage_switches_per_item": float(per[m]["lineage_switches"].mean())}
            for key in ("rewritten_chars", "final_correct"):
                d = per[m][key] - per["bg"][key]
                bd = np.array([d[idx].mean() for idx in boot])
                row[f"{key}_minus_bg"] = float(d.mean())
                row[f"{key}_minus_bg_ci_low"], row[f"{key}_minus_bg_ci_high"] = np.percentile(bd, [2.5, 97.5]).tolist()
            summary.append(row)
        bg = next(r for r in summary if r["gain_mv_per_nat"] == gain and r["method"] == "bg")
        noisy = next(r for r in summary if r["gain_mv_per_nat"] == gain and r["method"] == "noisy_argmax")
        # noisy − bg > 0 with CI low > 0 means BG rewrites fewer characters.
        hyp[f"H4_G{gain:g}"] = bool(noisy["rewritten_chars_minus_bg_ci_low"] > 0)
        dominators = [r["method"] for r in summary if r["gain_mv_per_nat"] == gain
                      and (r["method"] == "argmax" or r["method"].startswith("hysteresis"))
                      and r["final_accuracy"] >= bg["final_accuracy"]
                      and r["rewritten_chars_per_item"] <= bg["rewritten_chars_per_item"]]
        lca_dominators = [r["method"] for r in summary if r["gain_mv_per_nat"] == gain and r["method"].startswith("lca")
                          and r["final_accuracy"] >= bg["final_accuracy"]
                          and r["rewritten_chars_per_item"] <= bg["rewritten_chars_per_item"]]
        hyp[f"H5_G{gain:g}"] = not dominators
        hyp[f"H5_G{gain:g}_dominated_by"] = dominators
        hyp[f"lca_dominating_bg_G{gain:g}"] = lca_dominators
    write_csv(out / "summary.csv", summary)
    (out / "summary.json").write_text(json.dumps(hyp, indent=2) + "\n", encoding="utf-8")
    figure(out, summary, protocol)
    for r in summary:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(hyp)


def figure(out, summary, protocol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "xtick.color": "#666666", "ytick.color": "#666666",
                         "savefig.dpi": 170})
    gains = protocol["streaming"]["gains_mv_per_nat"]
    fig, axes = plt.subplots(1, len(gains), figsize=(10.5, 3.8), constrained_layout=True, sharey=True)
    for ax, gain in zip(np.atleast_1d(axes), gains):
        rows = [r for r in summary if r["gain_mv_per_nat"] == gain]
        hyst = sorted([r for r in rows if r["method"] == "argmax" or r["method"].startswith("hysteresis")],
                      key=lambda r: 0.0 if r["method"] == "argmax" else float(r["method"].split("_")[1]))
        ax.plot([r["rewritten_chars_per_item"] for r in hyst], [100 * r["final_accuracy"] for r in hyst],
                color="#666666", lw=2, marker="o", ms=5, label="argmax → hysteresis h (nats)")
        for r in hyst:
            ax.annotate("h=0" if r["method"] == "argmax" else "h=" + r["method"].split("_")[1],
                        (r["rewritten_chars_per_item"], 100 * r["final_accuracy"]), textcoords="offset points",
                        xytext=(4, 4), fontsize=7, color="#666666")
        lca = [r for r in rows if r["method"].startswith("lca")]
        ax.scatter([r["rewritten_chars_per_item"] for r in lca], [100 * r["final_accuracy"] for r in lca],
                   color="#f47230", s=36, marker="s", edgecolor="white", linewidth=1.5, label="LCA variants", zorder=3)
        for name, color, marker, label in (("noisy_argmax", "#257de0", "D", "noise-matched argmax"),
                                           ("bg", "#00b894", "o", "basal ganglia")):
            r = next(r for r in rows if r["method"] == name)
            ax.scatter(r["rewritten_chars_per_item"], 100 * r["final_accuracy"], color=color, s=70, marker=marker,
                       edgecolor="white", linewidth=1.5, label=label, zorder=4)
        ax.set(xlabel="Rewritten characters per item (fewer = steadier)", title=f"G = {gain:g} mV/nat")
    np.atleast_1d(axes)[0].set_ylabel("Final conversion correct (%)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out / "streaming.png")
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
