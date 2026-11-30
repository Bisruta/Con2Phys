"""Question 8: In which brain area are spikes most strongly phase-locked
to its own LFP in the 4-10 Hz range?

Steps:
0. One mouse      -> find when LFP sample 0 happened on the spike clock (offset)
1. One area's LFP -> one reference signal, band-pass 4-10 Hz, phase (Hilbert)
2. One neuron     -> LFP phase at each of its spikes -> phase locking (PPC)
3. One area       -> mean PPC across its neurons
4. All mice       -> table of (mouse, area, mean PPC)
5. Table          -> mean per area with 95% CI + paired comparisons

The offset between the spike clock and the LFP is estimated per mouse by
cross-correlating the population spike rate with LFP features that track
spiking (60-200 Hz envelope, <20 Hz LFP).

PPC = pairwise phase consistency (Vinck et al., 2010), which does not depend
on the number of spikes per neuron.
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import next_fast_len

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
NUMBER_OF_MICE = 18
FS = 500.0                   # LFP sampling rate in Hz
SECONDS_PER_TIMESTAMP = 1.0  # spike times are in seconds
LOW, HIGH = 4.0, 10.0        # frequency band in Hz
MIN_SPIKES = 50              # neurons with fewer spikes are left out
EDGE_SECONDS = 2.0           # ignore spikes this close to the LFP's start/end (filter edges)

# LFP reference signal per area:
#   "mean"      = average of all channels
#   "max_power" = channel with the most 4-10 Hz power
LFP_REFERENCE = "mean"

# Offset (LFP start on the spike clock, in seconds)
MAX_OFFSET = 15.0            # search lags between -15 s and +15 s
OFFSET_BIN = 0.01            # 10 ms resolution, plenty for 4-10 Hz
MIN_PEAK_Z = 8.0             # alignment peak must stand out this much, otherwise use 0
SNAP_TO_ZERO = 0.05          # estimates this close to 0 s are treated as exactly 0
MANUAL_OFFSET = {}         # e.g. {2: -6.44} to force a value for a mouse


def find_in_zip(zip_file, name):
    """Return the full path of a file in the ZIP, even if it sits inside a folder."""
    for path in zip_file.namelist():
        if path.endswith(name) and "__MACOSX" not in path:
            return path
    raise FileNotFoundError(name)


def load_from_zip(zip_file, name, allow_pickle=False):
    with zip_file.open(find_in_zip(zip_file, name)) as f:
        return np.load(f, allow_pickle=allow_pickle)


def load_area_map(zip_file):
    """brain_area.npy holds two arrays: area labels (1/2/3) and neuron IDs."""
    raw = load_from_zip(zip_file, "brain_area.npy", allow_pickle=True)
    if raw.shape == ():
        raw = raw.item()
    if isinstance(raw, dict):
        raw = list(raw.values())
    if isinstance(raw, np.ndarray) and raw.ndim == 2 and raw.shape[1] == 2:
        raw = raw.T
    a, b = [np.asarray(part).ravel() for part in raw]
    if np.isin(a, [1, 2, 3]).all():
        return a.astype(int), b
    return b.astype(int), a


def hilbert_fast(x):
    """Hilbert transform zero-padded to a fast FFT length (much faster for odd lengths)."""
    return signal.hilbert(x, N=next_fast_len(len(x)))[: len(x)]


def bandpass(x, low, high, order=3):
    sos = signal.butter(order, [low, high], btype="bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)          # zero-phase: no time shift


def reference_signal(lfp):
    """Step 1a: one LFP trace per area."""
    if LFP_REFERENCE == "max_power":
        power = [np.var(bandpass(ch, LOW, HIGH)) for ch in lfp]
        return np.asarray(lfp[int(np.argmax(power))], dtype=float)
    return np.mean(lfp, axis=0)


def lfp_phase(x):
    """Step 1b: 4-10 Hz band-pass -> instantaneous phase in radians (-pi to pi)."""
    return np.angle(hilbert_fast(bandpass(x, LOW, HIGH)))


def downsample(x, step):
    n = len(x) // step * step
    return x[:n].reshape(-1, step).mean(axis=1)


def estimate_offset(x, area_spike_times):
    """Step 0: when, on the spike clock, was LFP sample 0 recorded?

    Bins the population spike count in 10 ms bins and slides it against two
    LFP features that follow spiking: the 60-200 Hz power envelope and the
    slow (<20 Hz) LFP itself. Returns (offset_s, peak_z, feature_name).
    peak_z = how far the best match stands out from the other lags (robust z).
    """
    step = int(round(OFFSET_BIN * FS))
    sos_lp = signal.butter(3, 20, btype="lowpass", fs=FS, output="sos")
    features = {
        "gamma_envelope": downsample(np.abs(hilbert_fast(bandpass(x, 60, 200))), step),
        "slow_lfp": downsample(signal.sosfiltfilt(sos_lp, x), step),
    }

    grid_start = np.floor(min(area_spike_times.min(), 0) / OFFSET_BIN) * OFFSET_BIN
    n_bins = len(features["slow_lfp"]) + int(2 * MAX_OFFSET / OFFSET_BIN) + 1
    edges = grid_start + OFFSET_BIN * np.arange(n_bins + 1)
    rate = np.histogram(area_spike_times, edges)[0].astype(float)
    rate = (rate - rate.mean()) / (rate.std() + 1e-12)

    best = (0.0, 0.0, "none")
    for name, feat in features.items():
        feat = (feat - feat.mean()) / (feat.std() + 1e-12)
        corr = signal.correlate(rate, feat, mode="full", method="fft")
        lags = signal.correlation_lags(len(rate), len(feat), mode="full")
        offsets = grid_start + lags * OFFSET_BIN     # LFP sample 0 on the spike clock
        window = np.abs(offsets) <= MAX_OFFSET
        c, o = np.abs(corr[window]), offsets[window]  # sign of the slow LFP can go either way
        mad = np.median(np.abs(c - np.median(c))) * 1.4826 + 1e-12
        k = int(np.argmax(c))
        z = (c[k] - np.median(c)) / mad
        if z > best[1]:
            best = (float(o[k]), float(z), name)
    return best


def ppc(phases):
    """Pairwise phase consistency: ~0 = no locking, 1 = every spike at the same phase."""
    n = len(phases)
    resultant = np.abs(np.sum(np.exp(1j * phases))) ** 2
    return (resultant - n) / (n * (n - 1))


def mean_ci(values, conf=0.95):
    """Mean and t-based confidence interval. Mice are the observations."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    m = values.mean()
    if len(values) < 2:
        return m, np.nan, np.nan
    se = stats.sem(values)
    t_crit = stats.t.ppf((1 + conf) / 2, len(values) - 1)
    return m, m - t_crit * se, m + t_crit * se


# Steps 0-4: loop over mice and areas
rows, offset_rows = [], []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print(f"Mouse {mouse}")
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        areas, neuron_ids = load_area_map(z)
        spike_times = load_from_zip(z, "spikes.npy").ravel() * SECONDS_PER_TIMESTAMP
        spike_clusters = load_from_zip(z, "clusters.npy").ravel()

        phases, area_offsets = {}, {}
        for area in [1, 2, 3]:
            x = reference_signal(load_from_zip(z, f"lfp_{area}.npy"))
            phases[area] = lfp_phase(x)
            in_area = np.isin(spike_clusters, neuron_ids[areas == area])
            if in_area.sum() > 0:
                area_offsets[area] = estimate_offset(x, spike_times[in_area])
            del x

    # Step 0: one offset per mouse (all areas share the LFP clock).
    # Use the area with the clearest alignment peak.
    good = {a: v for a, v in area_offsets.items() if v[1] >= MIN_PEAK_Z}
    if mouse in MANUAL_OFFSET:
        offset, how = MANUAL_OFFSET[mouse], "manual"
    elif good:
        offset = max(good.values(), key=lambda v: v[1])[0]
        how = "estimated"
        if abs(offset) <= SNAP_TO_ZERO:            # within estimation noise of 0
            offset, how = 0.0, f"estimated ~0 (within {SNAP_TO_ZERO} s) -> 0"
        spread = max(v[0] for v in good.values()) - min(v[0] for v in good.values())
        if spread > 0.05:
            how += f", areas differ by {spread:.2f} s"
    else:
        offset, how = 0.0, "no clear alignment peak -> 0"
    for a, (o, zval, feat) in area_offsets.items():
        print(f"  area {a}: best offset {o:+.2f} s (peak z = {zval:.1f}, via {feat})")
    print(f"  -> using offset {offset:+.2f} s ({how})")
    offset_rows.append({"mouse": mouse, "offset_s": offset, "how": how,
                        **{f"area{a}_offset": v[0] for a, v in area_offsets.items()},
                        **{f"area{a}_z": v[1] for a, v in area_offsets.items()}})

    # Spike time (s) -> LFP sample number, using the offset.
    n_lfp = len(phases[1])
    samples = np.round((spike_times - offset) * FS).astype(int)
    edge = int(EDGE_SECONDS * FS)
    inside = (samples >= edge) & (samples < n_lfp - edge)

    for area in [1, 2, 3]:
        values = []
        for i in neuron_ids[areas == area]:
            mine = inside & (spike_clusters == i)
            if mine.sum() >= MIN_SPIKES:
                values.append(ppc(phases[area][samples[mine]]))
        rows.append({"mouse": mouse, "area": area, "offset_s": offset,
                     "neurons_used": len(values),
                     "spikes_dropped": int((~inside & np.isin(
                         spike_clusters, neuron_ids[areas == area])).sum()),
                     "mean_PPC": np.mean(values) if values else np.nan})

pd.DataFrame(offset_rows).to_csv(DATA_FOLDER / "q8_offsets.csv", index=False)
results = pd.DataFrame(rows)
results.to_csv(DATA_FOLDER / "q8_phase_locking_per_mouse.csv", index=False)

table = results.pivot(index="mouse", columns="area", values="mean_PPC")

# Step 5a: mean PPC per area across mice, with 95% CI
print("\nMean 4-10 Hz phase locking (PPC) per area: mean [95% CI]")
for area in [1, 2, 3]:
    m, low, high = mean_ci(table[area])
    print(f"Area {area}: {m:.4g}  [{low:.4g}, {high:.4g}]  (n = {table[area].notna().sum()} mice)")

# Step 5b: paired comparisons, Bonferroni-adjusted 98.3% CI on A - B
print("\nPaired differences: mean [Bonferroni-adjusted CI]")
for a, b in [(1, 2), (1, 3), (2, 3)]:
    t, p = stats.ttest_rel(table[a], table[b], nan_policy="omit")
    diff, low, high = mean_ci(table[a] - table[b], conf=1 - 0.05 / 3)
    print(f"Area {a} - {b}: {diff:.4g}  [{low:.4g}, {high:.4g}], "
          f"Bonferroni p = {min(p * 3, 1):.4f}")

strongest = table.mean().idxmax()
print("\nStrongest mean phase locking: area", strongest)
