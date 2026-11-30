

from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import signal

DATA_FOLDER = Path(r"F:\CON2PHYs\CON2PHYS\py-files")
MICE_TO_CHECK = [1, 2, 3]
FS_ASSUMED = 500.0
WAVEFORM_FS_ASSUMED = 30000.0
LINE_FREQS = (50.0, 60.0)          # mains hum: 50 Hz in Europe, 60 Hz in the US
COMMON_LFP_RATES = [250, 500, 625, 1000, 1250, 2000, 2500, 30000]


def find_in_zip(z, name):
    for p in z.namelist():
        if p.endswith(name) and "__MACOSX" not in p:
            return p
    raise FileNotFoundError(name)


def load(z, name, allow_pickle=False):
    with z.open(find_in_zip(z, name)) as f:
        return np.load(f, allow_pickle=allow_pickle)


def npy_shape(z, name):
    with z.open(find_in_zip(z, name)) as f:
        v = np.lib.format.read_magic(f)
        reader = (np.lib.format.read_array_header_1_0 if v == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, _, dtype = reader(f)
    return shape, dtype


def nearest(value, options):
    return min(options, key=lambda o: abs(o - value))


def check_documentation(z):
    """0. Any README / info / metadata file in the ZIP? That is the best source."""
    docs = [p for p in z.namelist()
            if not p.endswith(".npy") and not p.endswith("/") and "__MACOSX" not in p]
    print("  Non-.npy files in ZIP:", docs or "none")
    for p in docs:
        if p.lower().endswith((".txt", ".md", ".json", ".csv", ".yaml", ".yml", ".ini")):
            text = z.read(p).decode(errors="replace")
            print(f"  --- {p} (first 800 chars) ---\n{text[:800]}\n  ---")


def check_spike_units(spikes, clusters):
    """1. Spike-time unit: refractory period + plausible firing rates."""
    print(f"  spikes: dtype={spikes.dtype}, min={spikes.min():.6g}, max={spikes.max():.6g}, "
          f"all integers={np.all(spikes == np.round(spikes))}")
    span = spikes.max() - min(spikes.min(), 0)
    ids = np.unique(clusters)

    for label, sec_per_unit in [("seconds", 1.0), ("milliseconds", 1e-3),
                                ("samples @30 kHz", 1 / 30000), ("samples @20 kHz", 1 / 20000)]:
        dur = span * sec_per_unit
        rates, viol = [], []
        for i in ids:
            t = np.sort(spikes[clusters == i]) * sec_per_unit
            rates.append(len(t) / dur)
            if len(t) > 1:
                viol.append(np.mean(np.diff(t) < 0.0015))   # ISIs < 1.5 ms
        print(f"    if {label:16s}: recording = {dur / 60:9.2f} min, "
              f"median rate = {np.median(rates):9.3g} Hz, "
              f"median refractory violations = {100 * np.median(viol):5.1f} %")
    print("    -> the right unit gives a recording of minutes to hours, median rates of "
          "~0.5-20 Hz, and only a few % of ISIs under 1.5 ms.")
    return span


def check_lfp_length(z, span):
    """2. LFP rate implied by: number of LFP samples / recording duration."""
    for area in [1, 2, 3]:
        shape, dtype = npy_shape(z, f"lfp_{area}.npy")
        print(f"  lfp_{area}.npy shape={shape} dtype={dtype}")
    n = npy_shape(z, "lfp_1.npy")[0][1]
    for label, sec_per_unit in [("seconds", 1.0), ("milliseconds", 1e-3),
                                ("samples @30 kHz", 1 / 30000)]:
        implied = n / (span * sec_per_unit)
        print(f"    if spikes are in {label:16s}: implied LFP rate = {implied:10.1f} Hz "
              f"(nearest standard: {nearest(implied, COMMON_LFP_RATES)})")
    print("    -> spikes may stop a bit before the LFP ends, so expect a value "
          "slightly ABOVE the true rate.")


def check_line_noise(z):
    """3. Independent of spike units: where does the mains hum show up?

    If the true rate is F but you assume FS_ASSUMED, a 50 Hz hum appears at
    50 * FS_ASSUMED / F. So: true rate = FS_ASSUMED * 50 / observed peak.
    """
    lfp = load(z, "lfp_1.npy")
    x = lfp[: min(4, lfp.shape[0])].mean(axis=0)
    f, p = signal.welch(x, fs=FS_ASSUMED, nperseg=int(8 * FS_ASSUMED))
    logp = np.log10(p + 1e-30)
    baseline = signal.medfilt(logp, 41)
    sharp = logp - baseline                       # narrow peaks stick out of the 1/f trend
    ok = f > 5
    top = np.argsort(sharp[ok])[::-1][:5]
    print("  Sharpest narrow PSD peaks (assuming FS = %g Hz):" % FS_ASSUMED)
    for k in top:
        fk, height = f[ok][k], sharp[ok][k]
        implied = {lf: FS_ASSUMED * lf / fk for lf in LINE_FREQS}
        print(f"    {fk:7.2f} Hz  (+{height:.2f} log10 above trend)  -> if this is mains: "
              f"true rate = {implied[50]:.0f} Hz (50 Hz mains) or {implied[60]:.0f} Hz (60 Hz)")
    print("    -> if FS is right, a clear peak sits exactly at 50 Hz (or 60/100/150 Hz harmonics).")
    print("       No sharp peak at all is possible too (clean recording / notch-filtered data).")


def check_waveforms(z):
    """4. Waveform rate: window length and trough-to-peak distribution."""
    w = load(z, "waveforms.npy")
    n_samples = w.shape[-1]
    print(f"  waveforms shape={w.shape}; samples per waveform = {n_samples}")
    for fs in (20000, 25000, 30000, 40000):
        print(f"    at {fs/1000:4.0f} kHz the window is {n_samples / fs * 1000:.2f} ms")
    print("    -> typical extraction windows are ~1.5-3 ms (Kilosort: 61 or 82 samples @30 kHz).")

    ttp = []
    for wf in w:
        wf = np.asarray(wf, float)
        if wf.ndim == 2:
            wf = wf[np.argmax(wf.max(1) - wf.min(1))]
        if abs(wf.max()) > abs(wf.min()):
            wf = -wf
        tr = np.argmin(wf)
        ttp.append((np.argmax(wf[tr:])) / WAVEFORM_FS_ASSUMED * 1000)
    ttp = np.array(ttp)
    hist, edges = np.histogram(ttp, bins=np.arange(0, 1.6, 0.1))
    print(f"  Trough-to-peak at {WAVEFORM_FS_ASSUMED/1000:.0f} kHz (ms):")
    for c, lo in zip(hist, edges[:-1]):
        print(f"    {lo:.1f}-{lo + 0.1:.1f}: {'#' * c} {c}")
    print("    -> with the right rate you usually see a narrow group ~0.2-0.4 ms and a "
          "broad group ~0.5-0.9 ms. Everything squeezed below 0.2 ms or spread past 1.2 ms "
          "suggests the rate is off.")


for mouse in MICE_TO_CHECK:
    print(f"\n================ Mouse {mouse} ================")
    with ZipFile(DATA_FOLDER / f"{mouse}.zip") as z:
        print("\n[0] Documentation"); check_documentation(z)
        spikes = load(z, "spikes.npy").ravel().astype(float)
        clusters = load(z, "clusters.npy").ravel()
        print("\n[1] Spike-time unit"); span = check_spike_units(spikes, clusters)
        print("\n[2] LFP rate from recording length"); check_lfp_length(z, span)
        print("\n[3] LFP rate from mains hum"); check_line_noise(z)
        print("\n[4] Waveform rate"); check_waveforms(z)
