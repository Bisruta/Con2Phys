"""Question 4: In which brain area are pairwise spike train interactions
strongest at the 100 ms timescale?

Steps:
1. One neuron -> spike counts in 100 ms bins
2. One area   -> mean Pearson correlation over all neuron pairs
3. All mice   -> table of (mouse, area, mean correlation)
4. Table      -> mean per area + paired t-tests between areas
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
NUMBER_OF_MICE = 18
SECONDS_PER_TIMESTAMP = 1.0  # spike times are in seconds
BIN_SIZE = 0.1               # 100 ms, in seconds
MIN_RATE = 0.5               # Hz; sparser neurons are left out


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


def mean_pairwise_correlation(spike_times, spike_clusters, ids, bin_edges, duration):
    """Steps 1 and 2: bin each neuron's spikes, correlate all pairs, average."""
    counts = []
    for i in ids:
        neuron_spikes = spike_times[spike_clusters == i]
        if len(neuron_spikes) / duration >= MIN_RATE:
            counts.append(np.histogram(neuron_spikes, bin_edges)[0])

    if len(counts) < 2:
        return np.nan, len(counts)  # need at least one pair

    r = np.corrcoef(np.array(counts))                 # neurons x neurons
    pairs = r[np.triu_indices(len(counts), k=1)]      # each pair once
    return np.nanmean(pairs), len(counts)


# Step 3: loop over mice and areas
rows = []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print("Mouse", mouse)
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        areas, neuron_ids = load_area_map(z)
        spike_times = load_from_zip(z, "spikes.npy").ravel() * SECONDS_PER_TIMESTAMP
        spike_clusters = load_from_zip(z, "clusters.npy").ravel()

    t_start, t_end = spike_times.min(), spike_times.max()
    duration = t_end - t_start
    bin_edges = np.arange(t_start, t_end + BIN_SIZE, BIN_SIZE)

    for area in [1, 2, 3]:
        ids = neuron_ids[areas == area]
        r_mean, n_used = mean_pairwise_correlation(spike_times, spike_clusters,
                                                   ids, bin_edges, duration)
        rows.append({"mouse": mouse, "area": area,
                     "neurons_used": n_used, "mean_r": r_mean})

results = pd.DataFrame(rows)
results.to_csv(DATA_FOLDER / "q4_correlation_per_mouse.csv", index=False)

table = results.pivot(index="mouse", columns="area", values="mean_r")

# Step 4a: mean per area across mice, with 95% CI
print("\nMean pairwise correlation (100 ms bins) per area: mean [95% CI]")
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

strongest = table.mean().idxmax()
print("\nStrongest mean pairwise correlation: area", strongest)
