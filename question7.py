"""Question 7: Which brain area has the highest density of putative
fast-spiking (FS) interneurons?

Steps:
1. One neuron -> trough-to-peak time of its mean spike waveform (+ firing rate)
2. One neuron -> label: FS if the spike is narrow (trough-to-peak < 0.4 ms)
3. One area   -> FS density = FS neurons / all neurons in that area
4. All mice   -> table of (mouse, area, FS fraction)
5. Table      -> mean per area with 95% CI + paired comparisons
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
NUMBER_OF_MICE = 18
FS = 500.0              # LFP sampling rate in Hz (for the recording duration)
WAVEFORM_FS = 30000.0   # waveform sampling rate in Hz
TTP_THRESHOLD = 0.4     # ms; narrower spikes count as putative FS


def find_in_zip(zip_file, name):
    """Return the full path of a file in the ZIP, even if it sits inside a folder."""
    for path in zip_file.namelist():
        if path.endswith(name) and "__MACOSX" not in path:
            return path
    raise FileNotFoundError(name)


def load_from_zip(zip_file, name, allow_pickle=False):
    with zip_file.open(find_in_zip(zip_file, name)) as f:
        return np.load(f, allow_pickle=allow_pickle)


def lfp_number_of_samples(zip_file, name):
    """Read only the .npy header to get the LFP shape, without loading the signal."""
    with zip_file.open(find_in_zip(zip_file, name)) as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        else:
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
    return shape[1]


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


def trough_to_peak_ms(waveform):
    """Time from the spike's trough to the following peak, in ms.

    waveform: 1D (samples) or 2D (channels x samples). For 2D, the channel
    with the largest spike is used.
    """
    w = np.asarray(waveform, dtype=float)
    if w.ndim == 2:
        amplitudes = w.max(axis=1) - w.min(axis=1)
        w = w[np.argmax(amplitudes)]
    if abs(w.max()) > abs(w.min()):     # spike stored upside down -> flip it
        w = -w
    trough = np.argmin(w)
    peak = trough + np.argmax(w[trough:])
    return (peak - trough) / WAVEFORM_FS * 1000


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


# Steps 1-4: loop over mice, classify every neuron
neuron_rows = []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print("Mouse", mouse)
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        areas, neuron_ids = load_area_map(z)
        clusters = load_from_zip(z, "clusters.npy").ravel()
        waveforms = load_from_zip(z, "waveforms.npy")
        duration = lfp_number_of_samples(z, "lfp_1.npy") / FS

    if mouse == 1:
        print("  waveforms shape:", waveforms.shape, "| neurons in map:", len(neuron_ids))

    # Waveform row k belongs to neuron_ids[k] (same order as brain_area.npy).
    if waveforms.shape[0] != len(neuron_ids):
        raise ValueError(f"Mouse {mouse}: {waveforms.shape[0]} waveforms but "
                         f"{len(neuron_ids)} neurons.")

    for k, neuron_id in enumerate(neuron_ids):
        ttp = trough_to_peak_ms(waveforms[k])
        neuron_rows.append({
            "mouse": mouse,
            "area": areas[k],
            "neuron_id": neuron_id,
            "trough_to_peak_ms": ttp,
            "rate_Hz": np.sum(clusters == neuron_id) / duration,
            "is_FS": ttp < TTP_THRESHOLD,
        })

neurons = pd.DataFrame(neuron_rows)
neurons.to_csv(DATA_FOLDER / "q7_neurons.csv", index=False)

# Putative FS cells are expected to fire faster on average.
print("\nMedian firing rate (Hz), FS vs other:")
print(neurons.groupby("is_FS")["rate_Hz"].median())

# FS density per mouse and area
results = (neurons.groupby(["mouse", "area"])["is_FS"]
           .agg(n_neurons="size", n_FS="sum").reset_index())
results["FS_fraction"] = results["n_FS"] / results["n_neurons"]
results.to_csv(DATA_FOLDER / "q7_fs_fraction_per_mouse.csv", index=False)

table = results.pivot(index="mouse", columns="area", values="FS_fraction")

# Step 5a: mean FS fraction per area across mice, with 95% CI
print("\nFS fraction per area: mean [95% CI]")
for area in [1, 2, 3]:
    m, low, high = mean_ci(table[area])
    print(f"Area {area}: {m:.3f}  [{low:.3f}, {high:.3f}]")

# Step 5b: paired comparisons, Bonferroni-adjusted 98.3% CI on A - B
print("\nPaired differences: mean [Bonferroni-adjusted CI]")
for a, b in [(1, 2), (1, 3), (2, 3)]:
    t, p = stats.ttest_rel(table[a], table[b], nan_policy="omit")
    diff, low, high = mean_ci(table[a] - table[b], conf=1 - 0.05 / 3)
    print(f"Area {a} - {b}: {diff:.3f}  [{low:.3f}, {high:.3f}], "
          f"Bonferroni p = {min(p * 3, 1):.4f}")

highest = table.mean().idxmax()
print("\nHighest mean FS fraction: area", highest)
