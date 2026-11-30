"""Question 5: Which brain area pair has the strongest undirected functional connectivity?

Steps:
1. One neuron    -> spike counts in 100 ms bins
2. One area pair -> mean Pearson correlation over all cross-area neuron pairs
3. All mice      -> table of (mouse, pair, mean correlation)
4. Table         -> mean per pair with 95% CI + paired comparisons between pairs
5. Robustness    -> LFP imaginary coherence (1-100 Hz), insensitive to
                    zero-lag volume conduction / common reference
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal, stats

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
NUMBER_OF_MICE = 18
FS = 500.0                   # LFP sampling rate in Hz
SECONDS_PER_TIMESTAMP = 1.0  # spike times are in seconds
BIN_SIZE = 0.1               # 100 ms, in seconds
MIN_RATE = 0.5               # Hz; sparser neurons are left out
PAIRS = [(1, 2), (1, 3), (2, 3)]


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


def binned_counts(spike_times, spike_clusters, ids, bin_edges, duration):
    """Step 1: spike counts per 100 ms bin for every neuron above MIN_RATE."""
    counts = []
    for i in ids:
        t = spike_times[spike_clusters == i]
        if len(t) / duration >= MIN_RATE:
            counts.append(np.histogram(t, bin_edges)[0])
    return np.array(counts)


def cross_area_correlation(counts_a, counts_b):
    """Step 2: mean correlation over all (neuron in A, neuron in B) pairs."""
    if len(counts_a) == 0 or len(counts_b) == 0:
        return np.nan
    r = np.corrcoef(np.vstack([counts_a, counts_b]))
    block = r[: len(counts_a), len(counts_a):]
    return np.nanmean(block)


def imaginary_coherence(x, y):
    """Mean |imaginary coherency| over 1-100 Hz (Welch, 4 s Hann windows)."""
    kw = dict(fs=FS, window="hann", nperseg=int(4 * FS), noverlap=int(2 * FS))
    f, pxy = signal.csd(x, y, **kw)
    _, pxx = signal.welch(x, **kw)
    _, pyy = signal.welch(y, **kw)
    band = (f >= 1) & (f <= 100)
    coherency = pxy[band] / np.sqrt(pxx[band] * pyy[band])
    return np.mean(np.abs(coherency.imag))


rows = []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print("Mouse", mouse)
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        areas, neuron_ids = load_area_map(z)
        spike_times = load_from_zip(z, "spikes.npy").ravel() * SECONDS_PER_TIMESTAMP
        spike_clusters = load_from_zip(z, "clusters.npy").ravel()
        lfp_mean = {}
        for area in [1, 2, 3]:
            lfp = load_from_zip(z, f"lfp_{area}.npy")
            lfp_mean[area] = lfp.mean(axis=0)
            del lfp

    t_start, t_end = spike_times.min(), spike_times.max()
    duration = t_end - t_start
    bin_edges = np.arange(t_start, t_end + BIN_SIZE, BIN_SIZE)
    counts = {area: binned_counts(spike_times, spike_clusters, neuron_ids[areas == area],
                                  bin_edges, duration)
              for area in [1, 2, 3]}

    for a, b in PAIRS:
        rows.append({"mouse": mouse, "pair": f"{a}-{b}",
                     "neurons_a": len(counts[a]), "neurons_b": len(counts[b]),
                     "mean_r": cross_area_correlation(counts[a], counts[b]),
                     "lfp_imag_coh": imaginary_coherence(lfp_mean[a], lfp_mean[b])})

results = pd.DataFrame(rows)
results.to_csv(DATA_FOLDER / "q5_connectivity_per_mouse.csv", index=False)

for measure, label in [("mean_r", "Cross-area spike-count correlation (100 ms bins)"),
                       ("lfp_imag_coh", "Robustness: LFP imaginary coherence, 1-100 Hz")]:
    table = results.pivot(index="mouse", columns="pair", values=measure)
    print(f"\n{label}: mean [95% CI]")
    for a, b in PAIRS:
        m, low, high = mean_ci(table[f"{a}-{b}"])
        print(f"Area {a} <-> {b}: {m:.4g}  [{low:.4g}, {high:.4g}]")

    print("Paired differences between pairs: mean [Bonferroni-adjusted CI]")
    names = [f"{a}-{b}" for a, b in PAIRS]
    for i in range(3):
        for j in range(i + 1, 3):
            p_a, p_b = names[i], names[j]
            t, p = stats.ttest_rel(table[p_a], table[p_b], nan_policy="omit")
            diff, low, high = mean_ci(table[p_a] - table[p_b], conf=1 - 0.05 / 3)
            print(f"({p_a}) - ({p_b}): {diff:.4g}  [{low:.4g}, {high:.4g}], "
                  f"Bonferroni p = {min(p * 3, 1):.4f}")
    print("Strongest:", table.mean().idxmax())
