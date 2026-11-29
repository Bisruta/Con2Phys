"""Question 2: Which brain area has the highest LFP power from 1 to 100 Hz?

Steps:
1. One channel -> one power value (Welch PSD, integrated over 1-100 Hz)
2. One area    -> mean power across its channels
3. All mice    -> table of (mouse, area, power)
4. Table       -> mean per area + paired t-tests between areas
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.integrate import trapezoid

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


def load_from_zip(zip_file, name):
    """Load a .npy file from the ZIP, even if it sits inside a folder."""
    for path in zip_file.namelist():
        if path.endswith(name) and "__MACOSX" not in path:
            with zip_file.open(path) as f:
                return np.load(f)
    raise FileNotFoundError(name)


def channel_power(x):
    """Step 1: Welch PSD with 4 s Hann windows, 50% overlap, then 1-100 Hz area."""
    f, psd = signal.welch(x, fs=FS, window="hann",
                          nperseg=int(4 * FS), noverlap=int(2 * FS))
    band = (f >= 1) & (f <= 100)
    return trapezoid(psd[band], f[band])


# Steps 2 and 3: loop over mice and areas
rows = []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print("Mouse", mouse)
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        for area in [1, 2, 3]:
            lfp = load_from_zip(z, f"lfp_{area}.npy")   # shape: (channels, samples)
            powers = [channel_power(ch) for ch in lfp]
            rows.append({"mouse": mouse, "area": area, "power": np.mean(powers)})

results = pd.DataFrame(rows)
results.to_csv(DATA_FOLDER / "q2_power_per_mouse.csv", index=False)

table = results.pivot(index="mouse", columns="area", values="power")

# Step 4a: mean per area across mice, with 95% CI
print("\nMean 1-100 Hz power per area: mean [95% CI]")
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

highest = table.mean().idxmax()
print("\nHighest mean power: area", highest)
