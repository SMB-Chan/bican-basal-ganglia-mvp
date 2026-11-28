"""Score the K-channel selection runs: bias, noise-matched argmax, IME accuracy and confidence."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from run import write_csv
from selection.core import (READOUTS, auroc, choose, noisy_argmax_loglik, noisy_argmax_probabilities,
                            readout_values, selective_accuracy)

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def channel_rates(row, k, phase):
    return np.array([float(row[f"gpi_{phase}_ch{ch}_hz"]) for ch in range(k)])


def chi2_sf_df3(x):
    # Survival function of the chi-square distribution with 3 degrees of freedom.
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def ci(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def synthetic_analysis(rows, k, seeds, protocol):
    calibration = {seed: np.mean([channel_rates(r, k, "cue") for r in rows
                                  if int(r["seed"]) == seed and r["phase"] == "calibration"], axis=0)
                   for seed in seeds}
    choices, bias_rows, psych_rows, fit_rows = {}, [], [], []
    for readout in READOUTS:
        trials = []
        for r in rows:
            if r["phase"] == "calibration":
                continue
            seed = int(r["seed"])
            values = readout_values(readout, channel_rates(r, k, "base"), channel_rates(r, k, "cue"), calibration[seed])
            winners, _ = choose(values, list(range(k)))
            deltas = np.zeros(k)
            if r["target_channel"]:
                deltas[int(r["target_channel"])] = float(r["delta_mv"])
            trials.append((seed, r["phase"], float(r["delta_mv"]), r["target_channel"], deltas, winners))
        choices[readout] = trials
        pooled = np.zeros(k)
        for seed in seeds:
            counts = np.zeros(k)
            for s, phase, _, _, _, winners in trials:
                if s == seed and phase == "equal":
                    counts[winners] += 1 / len(winners)
            pooled += counts
            bias_rows.append({"readout": readout, "seed": seed, **{f"ch{ch}_share": counts[ch] / counts.sum() for ch in range(k)},
                              "max_share": counts.max() / counts.sum(), "chi2": None, "chi2_p": None})
        stat = float(((pooled - pooled.mean()) ** 2 / pooled.mean()).sum())
        bias_rows.append({"readout": readout, "seed": "pooled", **{f"ch{ch}_share": pooled[ch] / pooled.sum() for ch in range(k)},
                          "max_share": pooled.max() / pooled.sum(), "chi2": stat, "chi2_p": chi2_sf_df3(stat)})
        for delta in protocol["psychometric_deltas_mv"]:
            per_seed = []
            for seed in seeds:
                hit = [(int(t) in w) / len(w) for s, phase, d, t, _, w in trials
                       if s == seed and phase == "psychometric" and d == delta]
                per_seed.append(np.mean(hit))
            psych_rows.append({"readout": readout, "delta_mv": delta, "accuracy_mean": float(np.mean(per_seed)),
                               "accuracy_sd": float(np.std(per_seed, ddof=1)), "seeds": len(per_seed)})
        start, stop, step = protocol["noise_fit_grid_mv"]
        grid = np.round(np.arange(start, stop + step / 2, step), 6)
        fit_trials = [(d, w) for _, _, _, _, d, w in trials]
        ll = [noisy_argmax_loglik(fit_trials, s, protocol["noise_matched_draws"], protocol["bootstrap_seed"]) for s in grid]
        best = int(np.argmax(ll))
        fit_rows.append({"readout": readout, "sigma_mv": float(grid[best]), "loglik": float(ll[best]),
                         "at_grid_edge": best in (0, len(grid) - 1), "trials": len(fit_trials)})
    return calibration, bias_rows, psych_rows, fit_rows


def ime_analysis(rows, items, calibration, k, seeds, protocol, sigmas):
    ime = protocol["ime"]
    shown_items = [i for i, item in enumerate(items) if len(item["candidates"]) >= 2]
    lm_correct = np.array([items[i]["candidates"][0]["correct"] for i in shown_items], dtype=float)
    lm_margin = np.array([items[i]["candidates"][0]["logprob"] - items[i]["candidates"][1]["logprob"] for i in shown_items])
    oracle = np.array([any(c["correct"] for c in items[i]["candidates"]) for i in shown_items], dtype=float)
    position = {item: j for j, item in enumerate(shown_items)}
    rng_boot = np.random.default_rng(protocol["bootstrap_seed"])
    boot = rng_boot.integers(len(shown_items), size=(protocol["bootstrap_replicates"], len(shown_items)))
    summary, per_item_rows = [], []
    for gain in ime["gains_mv_per_nat"]:
        sub = [r for r in rows if float(r["gain_mv_per_nat"]) == gain]
        # Noise-matched argmax prediction uses only the candidate deltas, independent of the simulation.
        rng_pred = np.random.default_rng([protocol["bootstrap_seed"], int(gain * 1000)])
        for readout in READOUTS:
            correct = np.full((len(shown_items), len(seeds)), np.nan)
            confidence = np.full_like(correct, np.nan)
            chosen_rank = np.full_like(correct, np.nan)
            for r in sub:
                item, seed = int(r["item"]), int(r["seed"])
                n = int(r["n_candidates"])
                channel_of = [int(r[f"channel_of_rank{j}"]) for j in range(n)]
                values = readout_values(readout, channel_rates(r, k, "base"), channel_rates(r, k, "cue"), calibration[seed])
                winners, conf = choose(values, channel_of)
                ranks = [channel_of.index(w) for w in winners]
                a, b = position[item], seeds.index(seed)
                correct[a, b] = np.mean([items[item]["candidates"][j]["correct"] for j in ranks])
                confidence[a, b] = conf
                chosen_rank[a, b] = np.mean(ranks)
            if np.isnan(correct).any():
                raise ValueError("Missing IME trials")
            item_acc = correct.mean(axis=1)
            predicted = []
            for i in shown_items:
                cands = items[i]["candidates"]
                deltas = np.maximum(0.0, ime["top_delta_mv"] + gain * (np.array([c["logprob"] for c in cands]) - cands[0]["logprob"]))
                p = noisy_argmax_probabilities(deltas, sigmas[readout], protocol["noise_matched_draws"], rng_pred)
                predicted.append(float(p @ np.array([c["correct"] for c in cands], dtype=float)))
            predicted = np.array(predicted)
            diff = item_acc - lm_correct
            flat_conf, flat_correct = confidence.ravel(), correct.ravel()
            bg_auc = auroc(flat_conf, flat_correct)
            lm_auc = auroc(lm_margin, lm_correct)
            boot_diff, boot_auc, boot_pred = [], [], []
            for idx in boot:
                boot_diff.append(diff[idx].mean())
                boot_auc.append(auroc(confidence[idx].ravel(), correct[idx].ravel()) - auroc(lm_margin[idx], lm_correct[idx]))
                boot_pred.append(item_acc[idx].mean() - predicted[idx].mean())
            row = {"gain_mv_per_nat": gain, "readout": readout, "items": len(shown_items),
                   "bg_accuracy": float(item_acc.mean()), "argmax_accuracy": float(lm_correct.mean()),
                   "oracle_top4": float(oracle.mean()), "diff_points": float(100 * diff.mean()),
                   "diff_ci_low": 100 * ci(boot_diff)[0], "diff_ci_high": 100 * ci(boot_diff)[1],
                   "bg_chose_rank1": float((chosen_rank == 0).mean()),
                   "noise_matched_accuracy": float(predicted.mean()), "sigma_mv": sigmas[readout],
                   "observed_minus_predicted_points": float(100 * (item_acc.mean() - predicted.mean())),
                   "obs_pred_ci_low": 100 * ci(boot_pred)[0], "obs_pred_ci_high": 100 * ci(boot_pred)[1],
                   "bg_auroc": bg_auc, "argmax_auroc": lm_auc, "auroc_diff": bg_auc - lm_auc,
                   "auroc_diff_ci_low": ci(boot_auc)[0], "auroc_diff_ci_high": ci(boot_auc)[1]}
            for cov in protocol["selective_coverages"]:
                row[f"bg_selective_acc_{int(cov * 100)}"] = selective_accuracy(flat_conf, flat_correct, cov)
                row[f"argmax_selective_acc_{int(cov * 100)}"] = selective_accuracy(lm_margin, lm_correct, cov)
            summary.append(row)
            if readout == protocol["primary_readout"]:
                for j, i in enumerate(shown_items):
                    per_item_rows.append({"gain_mv_per_nat": gain, "item": i, "index": items[i]["index"],
                                          "n_candidates": len(items[i]["candidates"]),
                                          "argmax_correct": lm_correct[j], "oracle_top4": oracle[j],
                                          "lm_margin_nat": lm_margin[j], "bg_accuracy": item_acc[j],
                                          "bg_mean_confidence_hz": float(confidence[j].mean()),
                                          "noise_matched_accuracy": predicted[j]})
    excluded = [items[i]["index"] for i, item in enumerate(items) if len(item["candidates"]) < 2]
    return summary, per_item_rows, excluded


def figure(out, psych_rows, bias_rows, summary, protocol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "axes.labelcolor": "#191919", "text.color": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "figure.facecolor": "white",
                         "savefig.dpi": 170})
    colors = dict(zip(READOUTS, ["#257de0", "#f47230", "#00b894"]))
    labels = {"absolute": "Absolute GPi rate", "baseline_relative": "Drop from own baseline",
              "calibrated": "Calibrated (primary)"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 0.9, 1.25, 0.9]})
    ax = axes[0]
    for readout in READOUTS:
        rows = [r for r in psych_rows if r["readout"] == readout]
        x = [r["delta_mv"] for r in rows]
        ax.errorbar(x, [100 * r["accuracy_mean"] for r in rows], yerr=[100 * r["accuracy_sd"] for r in rows],
                    color=colors[readout], lw=2, marker="o", ms=5, capsize=3, label=labels[readout])
    ax.axhline(25, color="#9c9c9c", ls="--", lw=1)
    ax.text(5.0, 27, "chance 25%", ha="right", color="#666666", fontsize=8)
    ax.set(xlabel="Extra drive to one channel (mV)", ylabel="Target chosen (%)", ylim=(0, 105),
           title="A  Synthetic 4-way selection")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[1]
    for j, readout in enumerate(READOUTS):
        shares = [100 * r["max_share"] for r in bias_rows if r["readout"] == readout and r["seed"] != "pooled"]
        ax.scatter(np.full(len(shares), j) + np.linspace(-0.12, 0.12, len(shares)), shares, s=36,
                   color=colors[readout], edgecolor="white", linewidth=1.5, zorder=3)
        pooled = next(r for r in bias_rows if r["readout"] == readout and r["seed"] == "pooled")
        ax.text(j, 101, f"p={pooled['chi2_p']:.2g}", ha="center", fontsize=8, color="#666666")
    # Expected share of the most-chosen channel when choices are truly uniform (finite-sample maximum).
    n = protocol["equal_trials"]
    k = protocol["channels"]
    uniform = np.random.default_rng(protocol["bootstrap_seed"]).multinomial(n, [1 / k] * k, 200000).max(axis=1).mean() / n
    ax.axhline(100 * uniform, color="#9c9c9c", ls="--", lw=1)
    ax.text(-0.45, 100 * uniform - 7, f"uniform ≈{100 * uniform:.0f}%", ha="left", color="#666666", fontsize=8)
    ax.set(xticks=range(len(READOUTS)), xticklabels=["Absolute", "Baseline\ndrop", "Calibrated"], xlim=(-0.5, 2.5),
           ylabel="Most-chosen channel, equal input (%)", ylim=(0, 108), title="B  Bias (pooled χ² p above)")
    ax = axes[2]
    gain = protocol["ime"]["primary_gain_mv_per_nat"]
    rows = [r for r in summary if r["gain_mv_per_nat"] == gain]
    names = ["zenz argmax"] + [labels[r["readout"]].replace(" (primary)", "") for r in rows] + ["Top-4 oracle"]
    vals = [100 * rows[0]["argmax_accuracy"]] + [100 * r["bg_accuracy"] for r in rows] + [100 * rows[0]["oracle_top4"]]
    cols = ["#666666"] + [colors[r["readout"]] for r in rows] + ["#c4c4c4"]
    bars = ax.barh(range(len(vals)), vals, color=cols, height=0.62, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(v - 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="right", fontsize=8,
                color="white" if b.get_facecolor()[0] < 0.7 else "#191919")
    ax.scatter([100 * r["noise_matched_accuracy"] for r in rows], range(1, len(rows) + 1), marker="D", s=30,
               facecolor="white", edgecolor="#191919", linewidth=1.2, zorder=3, label="noisy argmax prediction")
    ax.set(yticks=range(len(vals)), yticklabels=names, xlim=(0, 100), xlabel="Top-1 exact match (%)   ◇ noisy-argmax prediction",
           title=f"C  AJIMEE-Bench, {rows[0]['items']} items, G={gain:g} mV/nat")
    ax.invert_yaxis()
    ax = axes[3]
    names = ["zenz log-prob\nmargin"] + [labels[r["readout"]].replace(" (primary)", "").replace(" ", "\n", 1) for r in rows]
    vals = [rows[0]["argmax_auroc"]] + [r["bg_auroc"] for r in rows]
    cols = ["#666666"] + [colors[r["readout"]] for r in rows]
    ax.scatter(vals, range(len(vals)), color=cols, s=50, edgecolor="white", linewidth=1.5, zorder=3)
    for j, v in enumerate(vals):
        ax.text(v, j - 0.3, f"{v:.3f}", ha="center", fontsize=8)
    ax.axvline(0.5, color="#9c9c9c", ls="--", lw=1)
    ax.set(yticks=range(len(vals)), yticklabels=names, xlim=(0.45, 0.85), ylim=(len(vals) - 0.5, -0.8),
           xlabel="AUROC for 'chosen candidate is correct'", title="D  Confidence")
    fig.savefig(out / "selection.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.results / "manifest.json").read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    seeds = manifest["seeds"]
    k = protocol["channels"]
    data = json.loads((HERE / protocol["ime"]["candidates_file"]).read_text(encoding="utf-8"))
    items = data["items"][:manifest["items_used"]]
    calibration, bias_rows, psych_rows, fit_rows = synthetic_analysis(
        read_csv(args.results / "synthetic_trials.csv"), k, seeds, protocol)
    sigmas = {r["readout"]: r["sigma_mv"] for r in fit_rows}
    summary, per_item, excluded = ime_analysis(read_csv(args.results / "ime_trials.csv"), items, calibration,
                                               k, seeds, protocol, sigmas)
    timing = read_csv(args.results / "timing.csv")
    seconds = np.array([float(r["seconds"]) for r in timing])
    write_csv(args.results / "bias.csv", bias_rows)
    write_csv(args.results / "psychometric.csv", psych_rows)
    write_csv(args.results / "noise_fit.csv", fit_rows)
    write_csv(args.results / "ime_summary.csv", summary)
    write_csv(args.results / "ime_items.csv", per_item)
    write_csv(args.results / "calibration.csv", [{"seed": s, **{f"ch{ch}_hz": float(v[ch]) for ch in range(k)}}
                                                 for s, v in calibration.items()])
    report = {"excluded_items_fewer_than_2_candidates": excluded,
              "seconds_per_trial_median": float(np.median(seconds)), "trials_timed": len(seconds),
              "candidate_rank_of_first_correct": np.bincount(
                  [next((j for j, c in enumerate(it["candidates"]) if c["correct"]), len(it["candidates"]))
                   for it in items], minlength=k + 1).tolist()}
    (args.results / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    figure(args.results, psych_rows, bias_rows, summary, protocol)
    for r in summary:
        print({key: (round(v, 4) if isinstance(v, float) else v) for key, v in r.items()})


if __name__ == "__main__":
    main()
