"""Question 9: Which brain area has the highest excitation-inhibition (E/I) ratio?

E/I is estimated from the aperiodic (1/f) slope of the LFP power spectrum
(Gao, Peterson & Voytek, 2017): a flatter (less negative) slope indicates
relatively more excitation.

Steps:
1. One channel -> Welch PSD, straight-line fit of log10(power) vs log10(f), 30-45 Hz
2. One area    -> mean slope across its channels
3. All mice    -> table of (mouse, area, slope)
4. Table       -> mean per area with 95% CI + paired comparisons
5. Robustness  -> same with a 20-45 Hz fit range

The 30-45 Hz range avoids 50 Hz and 60 Hz line noise.
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal, stats

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
NUMBER_OF_MICE = 18
FS = 500.0                       # LFP sampling rate in Hz
FIT_RANGES = {"30-45 Hz": (30, 45), "20-45 Hz": (20, 45)}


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


def load_from_zip(zip_file, name):
    """Load a .npy file from the ZIP, even if it sits inside a folder."""
    for path in zip_file.namelist():
        if path.endswith(name) and "__MACOSX" not in path:
            with zip_file.open(path) as f:
                return np.load(f)
    raise FileNotFoundError(name)


def channel_slopes(x):
    """Step 1: Welch PSD (4 s Hann, 50% overlap), log-log slope in each fit range."""
    f, psd = signal.welch(x, fs=FS, window="hann",
                          nperseg=int(4 * FS), noverlap=int(2 * FS))
    slopes = {}
    for name, (lo, hi) in FIT_RANGES.items():
        band = (f >= lo) & (f <= hi)
        slopes[name] = np.polyfit(np.log10(f[band]), np.log10(psd[band]), 1)[0]
    return slopes


rows = []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print("Mouse", mouse)
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        for area in [1, 2, 3]:
            lfp = load_from_zip(z, f"lfp_{area}.npy")
            per_channel = pd.DataFrame([channel_slopes(ch) for ch in lfp])
            del lfp
            rows.append({"mouse": mouse, "area": area, **per_channel.mean().to_dict()})

results = pd.DataFrame(rows)
results.to_csv(DATA_FOLDER / "q9_aperiodic_slope_per_mouse.csv", index=False)

for name in FIT_RANGES:
    table = results.pivot(index="mouse", columns="area", values=name)
    print(f"\nAperiodic slope, fit {name} (less negative = higher E/I): mean [95% CI]")
    for area in [1, 2, 3]:
        m, low, high = mean_ci(table[area])
        print(f"Area {area}: {m:.4g}  [{low:.4g}, {high:.4g}]")

    print("Paired differences: mean [Bonferroni-adjusted CI]")
    for a, b in [(1, 2), (1, 3), (2, 3)]:
        t, p = stats.ttest_rel(table[a], table[b], nan_policy="omit")
        diff, low, high = mean_ci(table[a] - table[b], conf=1 - 0.05 / 3)
        print(f"Area {a} - {b}: {diff:.4g}  [{low:.4g}, {high:.4g}], "
              f"Bonferroni p = {min(p * 3, 1):.4f}")
    print("Highest E/I (flattest slope): area", table.mean().idxmax())
