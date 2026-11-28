"""Time-varying channel drive for the delayed LIF network, recording GPi spike counts per channel and ms.

`simulate_channels` performs exactly the arithmetic of `model.simulate`; only the drive may change every
time step, and D1 and D2 cells of a channel may receive different extra drive. With a drive that is zero
for the baseline and constant afterwards it reproduces `model.simulate` spike for spike (see the tests).
"""

import numpy as np

from model import ticks


def cell_masks(pop):
    d1 = pop.cell_type == pop.names.index("D1")
    d2 = pop.cell_type == pop.names.index("D2")
    stn = pop.cell_type == pop.names.index("STN")
    gpi = pop.cell_type == pop.names.index("GPi")
    return d1, d2, stn, gpi


def simulate_channels(pop, graph, sim, rng, initial, common_on, d1_drive, d2_drive, channels, noise=None):
    """common_on: (T,) bool, whether the common striatal/STN cue is on at step t.
    d1_drive, d2_drive: (T, channels) extra mV for D1 or D2 cells of each channel.
    Returns GPi spike counts per channel and step, shape (T, channels), uint8.
    Noise is drawn per step from `rng` unless a (T, N) array is passed (used to compare with model.simulate).
    """
    steps = len(common_on)
    dt = sim["dt_ms"]
    n = len(pop.cell_type)
    d1, d2, stn, gpi = cell_masks(pop)
    common = sim["cue_common_mv"] * (d1 | d2) + sim["cue_stn_common_mv"] * stn
    decay = np.exp(-dt / pop.tau)
    v = initial.copy()
    equilibrium = sim["rest_mv"] + pop.bias
    thresholds = sim["threshold_mv"] if pop.threshold_mv is None else pop.threshold_mv
    reset = sim["reset_mv"]
    refractory_steps = ticks(sim["refractory_ms"], dt)
    refractory = np.zeros(n, dtype=np.int32)
    slots = int(graph.delay.max()) + 1
    pending = np.zeros((slots, n))
    active_source = np.zeros(n, dtype=bool)
    active_source[graph.sources] = True
    edge_weights = np.broadcast_to(graph.weights[:, None], graph.targets.shape)
    scale = sim["noise_mv_sqrt_ms"] * np.sqrt(dt)
    gpi_channel = pop.channel[gpi]
    counts = np.zeros((steps, channels), dtype=np.uint8)
    channel = pop.channel
    for t in range(steps):
        slot = t % slots
        ready = refractory == 0
        if common_on[t]:
            cue = common + d1 * d1_drive[t][channel] + d2 * d2_drive[t][channel]
            drive = equilibrium + cue
        else:
            drive = equilibrium
        step_noise = noise[t] if noise is not None else rng.standard_normal(n) * scale
        v[:] = np.where(ready, drive + (v - drive) * decay + step_noise + pending[slot], reset)
        pending[slot].fill(0)
        fired = ready & (v >= thresholds)
        v[fired] = reset
        refractory[~ready] -= 1
        refractory[fired] = refractory_steps
        counts[t] = np.bincount(gpi_channel[fired[gpi]], minlength=channels)
        sources = np.flatnonzero(fired & active_source)
        np.add.at(pending, ((t + graph.delay[sources]) % slots, graph.targets[sources]), edge_weights[sources])
    return counts


def window_rates(counts, end, width, cells_per_channel):
    """Mean GPi rate (Hz) per channel over the `width` ms ending just before step `end`."""
    return counts[end - width:end].sum(axis=0) * (1000.0 / width) / cells_per_channel
