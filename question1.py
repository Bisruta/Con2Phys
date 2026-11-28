"""Question 1: Which brain area has the lowest firing rate over the full recording? """

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
NUMBER_OF_MICE = 18
FS = 500.0  # LFP sampling rate in Hz


def mean_ci(values, conf=0.95):
    """Mean and t-based confidence interval. Mice are the observations."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    m = values.mean()
    if len(values) < 2:
        return m, np.nan, np.nan
    se = stats.sem(values)                                 # SD / sqrt(n)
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


def lfp_number_of_samples(zip_file, name):
    """Read only the .npy header to get the LFP shape, without loading the signal."""
    with zip_file.open(find_in_zip(zip_file, name)) as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        else:
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
    return shape[1]  # shape is (channels, samples)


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
    # The array that contains only 1, 2 and 3 is the area labels.
    if np.isin(a, [1, 2, 3]).all():
        return a.astype(int), b
    return b.astype(int), a


# Steps 1-3: loop over mice and areas
rows = []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print("Mouse", mouse)
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        areas, neuron_ids = load_area_map(z)
        clusters = load_from_zip(z, "clusters.npy").ravel()  # which neuron fired each spike
        duration = lfp_number_of_samples(z, "lfp_1.npy") / FS  # recording length in seconds

    for area in [1, 2, 3]:
        ids = neuron_ids[areas == area]
        # Neurons with zero spikes still count (rate = 0).
        rates = [np.sum(clusters == i) / duration for i in ids]
        rows.append({"mouse": mouse, "area": area, "rate_Hz": np.mean(rates)})

results = pd.DataFrame(rows)
results.to_csv(DATA_FOLDER / "q1_rate_per_mouse.csv", index=False)

table = results.pivot(index="mouse", columns="area", values="rate_Hz")

# Step 4a: mean per area across mice, with 95% CI
print("\nMean firing rate (Hz) per area: mean [95% CI]")
for area in [1, 2, 3]:
    m, low, high = mean_ci(table[area])
    print(f"Area {area}: {m:.4g}  [{low:.4g}, {high:.4g}]")

# Step 4b: paired comparisons. The CI is for the within-mouse difference A - B,
# widened to 98.3% (Bonferroni for 3 tests). If it excludes 0, the areas differ.
print("\nPaired differences: mean [Bonferroni-adjusted CI]")
for a, b in [(1, 2), (1, 3), (2, 3)]:
    t, p = stats.ttest_rel(table[a], table[b], nan_policy="omit")
    diff, low, high = mean_ci(table[a] - table[b], conf=1 - 0.05 / 3)
    print(f"Area {a} - {b}: {diff:.4g}  [{low:.4g}, {high:.4g}], "
          f"Bonferroni p = {min(p * 3, 1):.4f}")

lowest = table.mean().idxmin()
print("\nLowest mean firing rate: area", lowest)
