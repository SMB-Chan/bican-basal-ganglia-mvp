"""Shared pieces of the K-channel candidate selection experiment: inputs, readouts and baselines."""

import numpy as np

READOUTS = ("absolute", "baseline_relative", "calibrated")


def channel_cue(pop, sim, deltas):
    """Common striatal and STN cue plus a per-channel extra drive on D1/D2 cells."""
    spn = np.isin(pop.cell_type, [pop.names.index("D1"), pop.names.index("D2")])
    stn = pop.cell_type == pop.names.index("STN")
    deltas = np.asarray(deltas, dtype=float)
    return sim["cue_common_mv"] * spn + sim["cue_stn_common_mv"] * stn + deltas[pop.channel] * spn


def candidate_deltas(logprobs, top_mv, gain):
    """Map candidate log-probabilities (any order) to extra drive; the best candidate gets top_mv."""
    logprobs = np.asarray(logprobs, dtype=float)
    return np.maximum(0.0, top_mv + gain * (logprobs - logprobs.max()))


def readout_values(readout, base, cue, calibration=None):
    """Lower value means stronger selection of that channel."""
    base, cue = np.asarray(base, dtype=float), np.asarray(cue, dtype=float)
    if readout == "absolute":
        return cue
    if readout == "baseline_relative":
        return cue - base
    if readout == "calibrated":
        if calibration is None:
            raise ValueError("Calibrated readout needs per-channel calibration rates")
        return cue - np.asarray(calibration, dtype=float)
    raise ValueError(f"Unknown readout {readout}")


def choose(values, shown):
    """Return (tied winners among shown channels, confidence = runner-up minus best)."""
    values = np.asarray(values, dtype=float)[list(shown)]
    best = values.min()
    winners = [shown[i] for i in np.flatnonzero(np.isclose(values, best, rtol=0, atol=1e-10))]
    ordered = np.sort(values)
    confidence = float(ordered[1] - ordered[0]) if len(ordered) > 1 else np.inf
    return winners, confidence


def noisy_argmax_probabilities(deltas, sigma, draws, rng):
    """Monte Carlo choice probabilities of argmax(delta + sigma * N(0, 1))."""
    deltas = np.asarray(deltas, dtype=float)
    if sigma == 0:
        top = np.isclose(deltas, deltas.max())
        return top / top.sum()
    noisy = deltas[None] + sigma * rng.standard_normal((draws, len(deltas)))
    return np.bincount(noisy.argmax(axis=1), minlength=len(deltas)) / draws


def noisy_argmax_loglik(trials, sigma, draws, seed):
    """Log-likelihood of observed choices; trials are (deltas, winners) with ties split evenly."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for deltas, winners in trials:
        p = noisy_argmax_probabilities(deltas, sigma, draws, rng)
        total += np.log(max(np.mean([p[w] for w in winners]), 0.5 / draws))
    return total


def auroc(scores, labels):
    """P(score of a positive > score of a negative), ties one half.

    Labels may be fractional (a tied choice that is correct with probability 0.5 counts half
    positive, half negative), so each observation carries positive weight y and negative weight 1 − y.
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=float)
    unique, inverse = np.unique(scores, return_inverse=True)
    pos = np.bincount(inverse, weights=labels, minlength=len(unique))
    neg = np.bincount(inverse, weights=1 - labels, minlength=len(unique))
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan
    below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def selective_accuracy(confidence, correct, coverage):
    """Accuracy over the most confident fraction of items (stable sort, ties kept in input order)."""
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    keep = max(1, int(round(coverage * len(confidence))))
    order = np.argsort(-confidence, kind="mergesort")[:keep]
    return float(correct[order].mean())
