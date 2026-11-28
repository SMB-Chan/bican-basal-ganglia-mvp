"""Stage 4: four-way decisions from noisy evidence streams; BG vs MSPRT, fixed-time argmax and LCA."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from atlas import ROOT, load_atlas
from model import connect, population
from run import write_csv
from selection.dynamics import simulate_channels

HERE = Path(__file__).resolve().parent
EVIDENCE, NETWORK, CAL_EVIDENCE, CAL_NETWORK = 50, 51, 52, 53


def evidence(seed, stream, level, trial, target, steps, k, drift, sigma):
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream, level, trial]))
    e = sigma * rng.standard_normal((steps, k))
    if target is not None:
        e[:, target] += drift
    return e


def run_stream(pop, graph, sim, seed, stream, level, trial, ev, base_ms, k):
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream, level, trial]))
    initial = rng.uniform(sim["reset_mv"], sim["threshold_mv"], len(pop.cell_type))
    steps = base_ms + len(ev)
    drive = np.zeros((steps, k))
    drive[base_ms:] = ev
    on = np.arange(steps) >= base_ms
    return simulate_channels(pop, graph, sim, rng, initial, on, drive, drive, k)[base_ms:]


def bg_gap_series(counts, calibration, window, cells):
    """Calibrated causal-window GPi rates; returns rates (T, k) valid from t = window onward (t = end index)."""
    csum = np.vstack([np.zeros((1, counts.shape[1])), np.cumsum(counts, axis=0, dtype=float)])
    t = np.arange(window, len(counts) + 1)
    rates = (csum[t] - csum[t - window]) * (1000.0 / window) / cells - calibration
    return t, rates


def first_crossing(signal, threshold):
    hit = np.flatnonzero(signal >= threshold)
    return hit[0] if len(hit) else None


def lca(ev, tau, leak, inhibition):
    x = np.zeros(ev.shape[1])
    out = np.empty_like(ev)
    for t in range(len(ev)):
        total = x.sum()
        x = np.maximum(0.0, x + (ev[t] - leak * x - inhibition * (total - x)) / tau)
        out[t] = x
    return out


def decide_all(ev, counts, calibration, target, p, cells):
    """Per-trial decisions for every rule and parameter: rows of (method, param, correct, rt_ms)."""
    steps = len(ev)
    rows = []
    s = np.cumsum(ev, axis=0)
    llr = p["drift_mv"] / p["sigma"] ** 2 * s
    post = np.exp(llr - llr.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    for theta in p["msprt_thresholds"]:
        i = first_crossing(post.max(axis=1), theta)
        i = steps - 1 if i is None else i
        rows.append(("msprt", theta, int(post[i].argmax() == target), i + 1))
    for T in p["fixed_times_ms"]:
        rows.append(("fixed_argmax", T, int(s[T - 1].argmax() == target), T))
    lc = p["lca"]
    x = lca(ev, lc["tau_ms"], lc["leak"], lc["inhibition"])
    for z in lc["thresholds"]:
        i = first_crossing(x.max(axis=1), z)
        i = steps - 1 if i is None else i
        rows.append(("lca", z, int(x[i].argmax() == target), i + 1))
    t, rates = bg_gap_series(counts, calibration, p["window_ms"], cells)
    ordered = np.sort(rates, axis=1)
    gap = ordered[:, 1] - ordered[:, 0]
    usable = t >= p["first_decision_ms"]
    for theta in p["bg_thresholds_hz"]:
        i = first_crossing(np.where(usable, gap, -np.inf), theta)
        i = len(t) - 1 if i is None else i
        rows.append(("bg", theta, int(rates[i].argmin() == target), int(t[i])))
    for T in p["fixed_times_ms"]:
        if T >= p["window_ms"]:
            j = int(np.flatnonzero(t == T)[0])
            rows.append(("bg_fixed", T, int(rates[j].argmin() == target), T))
    return rows


def interpolate(rt, acc, target):
    order = np.argsort(rt, kind="mergesort")
    rt, acc = np.asarray(rt)[order], np.asarray(acc)[order]
    if target < rt[0] or target > rt[-1]:
        return np.nan
    return float(np.interp(target, rt, acc))


def matched(table, seeds, method, target_rt):
    """Mean over seeds of the accuracy interpolated at target_rt; table[seed][method] = (params, rt, acc)."""
    vals = [interpolate(table[s][method][1], table[s][method][2], target_rt) for s in seeds]
    return float(np.mean(vals)) if not np.isnan(vals).any() else np.nan


def execute(config, protocol, out, data, seeds):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    k = protocol["channels"]
    p = protocol["sequential"]
    sim = config["simulation"]
    atlas, atlas_info = load_atlas(data)
    trial_rows, counts_store = [], {}
    for seed in seeds:
        pop = population(config, atlas, seed, channels=k)
        graph = connect(protocol["condition"], pop, config, seed)
        cells = int(((pop.cell_type == pop.names.index("GPi")) & (pop.channel == 0)).sum())
        for level, sigma in enumerate(p["noise_mv_per_ms"]):
            cal = []
            for r in range(protocol["calibration_runs"]):
                ev = evidence(seed, CAL_EVIDENCE, level, r, None, p["evidence_ms"], k, p["drift_mv"], sigma)
                c = run_stream(pop, graph, sim, seed, CAL_NETWORK, level, r, ev, p["baseline_ms"], k)
                cal.append(c[p["first_decision_ms"]:].mean(axis=0) * 1000.0 / cells)
            calibration = np.mean(cal, axis=0)
            targets = np.repeat(np.arange(k), p["trials_per_target"])
            stored = []
            for trial, target in enumerate(targets):
                ev = evidence(seed, EVIDENCE, level, trial, int(target), p["evidence_ms"], k, p["drift_mv"], sigma)
                c = run_stream(pop, graph, sim, seed, NETWORK, level, trial, ev, p["baseline_ms"], k)
                stored.append(c)
                for method, param, correct, rt in decide_all(ev, c, calibration, int(target), {**p, "sigma": sigma}, cells):
                    trial_rows.append({"seed": seed, "noise_mv": sigma, "trial": trial, "target": int(target),
                                       "method": method, "param": param, "correct": correct, "rt_ms": rt})
            counts_store[f"seed{seed}_noise{sigma:g}"] = np.stack(stored)
            counts_store[f"seed{seed}_noise{sigma:g}_calibration_hz"] = calibration
            print(f"seed {seed}  noise {sigma:g} mV done", flush=True)
    write_csv(out / "decisions.csv", trial_rows)
    np.savez_compressed(out / "gpi_counts.npz", **counts_store)
    manifest = {"protocol": protocol, "seeds": seeds, "atlas": atlas_info, "config": config,
                "software": {"python": platform.python_version(), "numpy": np.__version__},
                "files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir())}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def analyze(out):
    import csv

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    protocol, seeds = manifest["protocol"], manifest["seeds"]
    p = protocol["sequential"]
    with (out / "decisions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    methods = ["msprt", "fixed_argmax", "lca", "bg", "bg_fixed"]
    sat_rows, matched_rows, hyp = [], [], {}
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    for sigma in p["noise_mv_per_ms"]:
        # arrays[seed][method] = (params, correct (trials x params), rt (trials x params))
        arrays = {}
        for seed in seeds:
            arrays[seed] = {}
            for m in methods:
                sub = [r for r in rows if int(r["seed"]) == seed and float(r["noise_mv"]) == sigma and r["method"] == m]
                params = sorted({float(r["param"]) for r in sub})
                trials = sorted({int(r["trial"]) for r in sub})
                cor = np.zeros((len(trials), len(params)))
                rt = np.zeros_like(cor)
                for r in sub:
                    i, j = trials.index(int(r["trial"])), params.index(float(r["param"]))
                    cor[i, j], rt[i, j] = float(r["correct"]), float(r["rt_ms"])
                arrays[seed][m] = (params, cor, rt)

        def table(idx):
            return {s: {m: (arrays[s][m][0], arrays[s][m][2][idx[s]].mean(axis=0), arrays[s][m][1][idx[s]].mean(axis=0))
                        for m in methods} for s in seeds}

        full = {s: np.arange(len(arrays[s]["bg"][1])) for s in seeds}
        base = table(full)
        for s in seeds:
            for m in methods:
                for param, rt, acc in zip(*base[s][m]):
                    sat_rows.append({"noise_mv": sigma, "seed": s, "method": m, "param": param,
                                     "mean_rt_ms": float(rt), "accuracy": float(acc)})
        boots = []
        for _ in range(protocol["bootstrap_replicates"]):
            idx = {s: rng.integers(len(full[s]), size=len(full[s])) for s in seeds}
            t = table(idx)
            boots.append({m: [matched(t, seeds, m, rt) for rt in p["matched_rt_ms"]] for m in methods})
        for j, target_rt in enumerate(p["matched_rt_ms"]):
            row = {"noise_mv": sigma, "rt_ms": target_rt}
            for m in methods:
                row[m] = matched(base, seeds, m, target_rt)
            for other in ("fixed_argmax", "msprt", "lca"):
                d = np.array([b["bg"][j] - b[other][j] for b in boots])
                row[f"bg_minus_{other}"] = row["bg"] - row[other]
                row[f"bg_minus_{other}_ci_low"], row[f"bg_minus_{other}_ci_high"] = (
                    (np.nan, np.nan) if np.isnan(d).mean() > 0.05 else tuple(np.nanpercentile(d, [2.5, 97.5])))
                row[f"bg_minus_{other}_nan_fraction"] = float(np.isnan(d).mean())
            matched_rows.append(row)
            if target_rt == 300:
                hyp[f"H6_noise{sigma:g}"] = bool(row["bg_minus_fixed_argmax_ci_low"] > 0)
    write_csv(out / "sat.csv", sat_rows)
    write_csv(out / "matched_rt.csv", matched_rows)
    (out / "summary.json").write_text(json.dumps(hyp, indent=2) + "\n", encoding="utf-8")
    figure(out, sat_rows, p)
    for r in matched_rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(hyp)


def exploratory_windows(out, windows):
    """Post hoc: BG decisions with longer causal readout windows, from the stored GPi spike counts."""
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    protocol, seeds = manifest["protocol"], manifest["seeds"]
    p = protocol["sequential"]
    k = protocol["channels"]
    stored = np.load(out / "gpi_counts.npz")
    cells = 180 // k
    rows = []
    for sigma in p["noise_mv_per_ms"]:
        targets = np.repeat(np.arange(k), p["trials_per_target"])
        for window in windows:
            curves = {}
            for seed in seeds:
                counts = stored[f"seed{seed}_noise{sigma:g}"]
                calibration = stored[f"seed{seed}_noise{sigma:g}_calibration_hz"]
                thr_rt, thr_acc, fixed = [], [], {}
                per_trial = []
                for c, target in zip(counts, targets):
                    t, rates = bg_gap_series(c, calibration, window, cells)
                    ordered = np.sort(rates, axis=1)
                    gap = ordered[:, 1] - ordered[:, 0]
                    res = []
                    for theta in p["bg_thresholds_hz"]:
                        i = first_crossing(gap, theta)
                        i = len(t) - 1 if i is None else i
                        res.append((rates[i].argmin() == target, t[i]))
                    per_trial.append(res)
                    for T in p["fixed_times_ms"]:
                        if T >= window:
                            fixed.setdefault(T, []).append(rates[int(np.flatnonzero(t == T)[0])].argmin() == target)
                arr = np.array(per_trial, dtype=float)  # trials x thresholds x (correct, rt)
                curves[seed] = (arr[:, :, 1].mean(axis=0), arr[:, :, 0].mean(axis=0), {T: np.mean(v) for T, v in fixed.items()})
            for target_rt in p["matched_rt_ms"]:
                vals = [interpolate(curves[s][0], curves[s][1], target_rt) for s in seeds]
                rows.append({"noise_mv": sigma, "window_ms": window, "kind": "threshold", "rt_ms": target_rt,
                             "accuracy": float(np.mean(vals)) if not np.isnan(vals).any() else np.nan})
            for T in p["fixed_times_ms"]:
                if T >= window:
                    rows.append({"noise_mv": sigma, "window_ms": window, "kind": "fixed_time", "rt_ms": T,
                                 "accuracy": float(np.mean([curves[s][2][T] for s in seeds]))})
    write_csv(out / "exploratory_windows.csv", rows)
    for r in rows:
        print(r)


def figure(out, sat_rows, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "xtick.color": "#666666", "ytick.color": "#666666",
                         "savefig.dpi": 170})
    style = {"msprt": ("MSPRT (ideal observer)", "#257de0"), "fixed_argmax": ("Fixed-time argmax", "#666666"),
             "lca": ("LCA", "#f47230"), "bg": ("Basal ganglia (threshold)", "#00b894"),
             "bg_fixed": ("Basal ganglia (fixed time)", "#00b894")}
    fig, axes = plt.subplots(1, len(p["noise_mv_per_ms"]), figsize=(10, 4.0), layout="constrained", sharey=True)
    for ax, sigma in zip(np.atleast_1d(axes), p["noise_mv_per_ms"]):
        for m, (label, color) in style.items():
            rows = [r for r in sat_rows if r["noise_mv"] == sigma and r["method"] == m]
            params = sorted({r["param"] for r in rows})
            rt = [np.mean([r["mean_rt_ms"] for r in rows if r["param"] == q]) for q in params]
            acc = [100 * np.mean([r["accuracy"] for r in rows if r["param"] == q]) for q in params]
            order = np.argsort(rt)
            ax.plot(np.array(rt)[order], np.array(acc)[order], color=color, lw=2, marker="o", ms=4,
                    ls="--" if m == "bg_fixed" else "-", label=label)
        ax.axhline(25, color="#9c9c9c", ls=":", lw=1)
        ax.set(xlabel="Mean decision time (ms)", title=f"Evidence noise {sigma:g} mV/ms, drift {p['drift_mv']:g} mV",
               xlim=(0, 1020), ylim=(15, 102))
    np.atleast_1d(axes)[0].set_ylabel("Correct (%)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="outside lower center", ncol=len(labels))
    fig.savefig(out / "sequential.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "atlas_data")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--scale", type=float, help="post hoc: multiply drift and evidence noise by this factor")
    parser.add_argument("--windows", type=int, nargs="*", default=[100, 200],
                        help="post hoc: extra BG readout windows (ms) evaluated from the stored GPi counts")
    args = parser.parse_args()
    if not args.analyze_only:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        protocol = json.loads((HERE / "protocol_dynamic.json").read_text(encoding="utf-8"))
        if args.scale:
            seq = protocol["sequential"]
            seq["drift_mv"] *= args.scale
            seq["noise_mv_per_ms"] = [v * args.scale for v in seq["noise_mv_per_ms"]]
            protocol["post_hoc"] = f"drift and noise scaled by {args.scale:g} after seeing the pre-registered run"
        execute(config, protocol, args.out, args.data, args.seeds or protocol["seeds"])
    analyze(args.out)
    if args.windows:
        exploratory_windows(args.out, args.windows)


if __name__ == "__main__":
    main()
