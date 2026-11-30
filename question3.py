"""Question 3: Which brain area (if any) has the highest density of ripples?

Steps:
1. One channel -> 150-200 Hz band-pass, envelope (Hilbert), z-score
2. One channel -> ripple events: envelope peak > 5 SD, edges at 2 SD,
                  duration 15-200 ms, events < 15 ms apart merged,
                  large-amplitude artefacts rejected
3. One area    -> ripple density (events/min) on the channel with the highest
                  ripple-band power (bad channels excluded); median over all
                  channels kept as a robustness measure
4. All mice    -> table of (mouse, area, density)
5. Table       -> mean per area with 95% CI + paired comparisons

The LFP is sampled at 500 Hz (Nyquist 250 Hz), so the band is limited to
150-200 Hz.
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import next_fast_len

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
NUMBER_OF_MICE = 18
FS = 500.0                    # LFP sampling rate in Hz
RIPPLE_BAND = (150.0, 200.0)  # Hz
PEAK_SD = 5.0                 # envelope peak threshold (SD above mean)
EDGE_SD = 2.0                 # event start/end threshold
MIN_DUR, MAX_DUR = 0.015, 0.200   # s
MERGE_GAP = 0.015             # s
ARTEFACT_SD = 8.0             # raw-LFP |z| above this inside an event -> rejected
BAD_CHANNEL_FACTOR = 5.0      # channels with variance > 5x (or < 1/5x) the median are excluded
SMOOTH = 0.004                # s, envelope smoothing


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


SOS = signal.butter(4, RIPPLE_BAND, btype="bandpass", fs=FS, output="sos")


def ripple_envelope(x):
    """Step 1: band-pass, Hilbert envelope, light smoothing."""
    filtered = signal.sosfiltfilt(SOS, x)
    env = np.abs(signal.hilbert(filtered, N=next_fast_len(len(x)))[: len(x)])
    k = max(1, int(SMOOTH * FS))
    return np.convolve(env, np.ones(k) / k, mode="same"), np.var(filtered)


def detect_ripples(x, env):
    """Step 2: number of ripple events on one channel."""
    z_env = (env - env.mean()) / env.std()
    z_raw = np.abs((x - x.mean()) / x.std())

    above = z_env > EDGE_SD
    change = np.diff(above.astype(int), prepend=0, append=0)
    starts, ends = np.nonzero(change == 1)[0], np.nonzero(change == -1)[0]
    if len(starts) == 0:
        return 0

    # merge events separated by short gaps
    merged = [[starts[0], ends[0]]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - merged[-1][1] < MERGE_GAP * FS:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    n = 0
    for s, e in merged:
        dur = (e - s) / FS
        if (MIN_DUR <= dur <= MAX_DUR and z_env[s:e].max() > PEAK_SD
                and z_raw[s:e].max() < ARTEFACT_SD):
            n += 1
    return n


rows = []
for mouse in range(1, NUMBER_OF_MICE + 1):
    print("Mouse", mouse)
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        for area in [1, 2, 3]:
            lfp = load_from_zip(z, f"lfp_{area}.npy")
            minutes = lfp.shape[1] / FS / 60

            variances = lfp.var(axis=1)
            med = np.median(variances)
            good = np.nonzero((variances < BAD_CHANNEL_FACTOR * med)
                              & (variances > med / BAD_CHANNEL_FACTOR))[0]

            counts, band_power = [], []
            for c in good:
                env, power = ripple_envelope(lfp[c])
                counts.append(detect_ripples(lfp[c], env))
                band_power.append(power)
            del lfp

            densities = np.array(counts) / minutes
            best = int(np.argmax(band_power))
            rows.append({"mouse": mouse, "area": area,
                         "channels_used": len(good),
                         "best_channel": int(good[best]),
                         "density_per_min": densities[best],
                         "median_density_per_min": np.median(densities)})

results = pd.DataFrame(rows)
results.to_csv(DATA_FOLDER / "q3_ripple_density_per_mouse.csv", index=False)

for measure, label in [("density_per_min", "Ripple density (events/min), channel with highest ripple-band power"),
                       ("median_density_per_min", "Robustness: median density over all channels")]:
    table = results.pivot(index="mouse", columns="area", values=measure)
    print(f"\n{label}: mean [95% CI]")
    for area in [1, 2, 3]:
        m, low, high = mean_ci(table[area])
        print(f"Area {area}: {m:.4g}  [{low:.4g}, {high:.4g}]")

    print("Paired differences: mean [Bonferroni-adjusted CI]")
    for a, b in [(1, 2), (1, 3), (2, 3)]:
        t, p = stats.ttest_rel(table[a], table[b], nan_policy="omit")
        diff, low, high = mean_ci(table[a] - table[b], conf=1 - 0.05 / 3)
        print(f"Area {a} - {b}: {diff:.4g}  [{low:.4g}, {high:.4g}], "
              f"Bonferroni p = {min(p * 3, 1):.4f}")
    print("Highest ripple density: area", table.mean().idxmax())
