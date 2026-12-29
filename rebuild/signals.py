"""Signal preprocessing, archive streams and window grids."""
import math
import pickle
import warnings
import shutil
import tempfile
from contextlib import contextmanager
from zipfile import ZipFile
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

DURATIONS = (30, 60, 120)


def csv_data(z, name, **kwargs):
    with z.open(name) as stream:
        return pd.read_csv(stream, **kwargs)


@contextmanager
def inner_zip(z, name):
    # The temporary stream is closed and removed even if parsing fails.
    with tempfile.SpooledTemporaryFile(max_size=32*1024**2) as tmp:
        with z.open(name) as stream:
            shutil.copyfileobj(stream, tmp, 1024**2)
        tmp.seek(0)
        with ZipFile(tmp) as sub:
            yield sub


class ArrayReader(pickle.Unpickler):
    """Accept only the NumPy array globals used by WESAD and PPG-DaLiA."""
    def find_class(self, module, name):
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return np._core.multiarray._reconstruct
        raise pickle.UnpicklingError("Unexpected object type in source recording")


def arrays(z, name):
    # Seekable input avoids repeated copies inside a compressed stream.
    with tempfile.SpooledTemporaryFile(max_size=16*1024**2) as fp:
        with z.open(name) as stream:
            shutil.copyfileobj(stream, fp, 2**20)
        fp.seek(0)
        with warnings.catch_warnings():
            # The older NumPy files encode dtype align as 0 rather than False.
            warnings.filterwarnings("ignore", message=r"dtype\(\): align should be passed.*",
                                    category=np.exceptions.VisibleDeprecationWarning)
            return ArrayReader(fp, encoding="latin1").load()


def rate(x, fs, target):
    x = np.asarray(x, float)
    finite = np.isfinite(x)
    if not finite.any():
        return np.full(round(len(x)*target/fs), np.nan)
    f = Fraction(target/fs).limit_denominator(10000)
    if finite.all():
        return resample_poly(x, f.numerator, f.denominator)
    from scipy.ndimage import maximum_filter1d
    filled = np.interp(np.arange(len(x)), np.flatnonzero(finite), x[finite])
    y = resample_poly(filled, f.numerator, f.denominator)
    mask = maximum_filter1d((~finite).astype(np.uint8), max(3, round(fs)*2+1), mode="nearest")
    y[np.interp(np.arange(len(y))*fs/target, np.arange(len(x)), mask) > 0] = np.nan
    return y


def peaks(x, fs, kind):
    x = np.asarray(x, float)
    if len(x) < fs*3 or not np.isfinite(x).all() or np.ptp(x) == 0:
        return np.empty(0)
    low, high, distance = {"ECG": (5, 20, .3), "PPG": (.5, 8, .3),
                           "RESP": (.05, 1., 1.)}[kind]
    filt = butter(4, [low, min(high, fs*.45)], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(filt, x)
    if kind == "ECG":
        width = max(1, int(.1*fs))
        y = np.convolve(np.diff(y, prepend=y[0])**2, np.ones(width)/width, mode="same")
    idx, _ = find_peaks(y, distance=distance*fs, prominence=.3*np.std(y))
    return idx/fs


def plausible(x, kind="PPG"):
    lo, hi = (1., 10.) if kind == "RESP" else (.3, 2.)
    return bool(len(x) and np.all((x >= lo) & (x <= hi)))


def valid(x):
    return bool(len(x) and np.isfinite(x).all() and np.ptp(x) > 0)


def legacy_intervals(x, fs, kind, duration):
    t = peaks(x, fs, kind)
    return np.diff(t[(t >= 1) & (t < duration-1)])


def grid(n, fs, smoke=False, durations=DURATIONS):
    for duration in durations:
        count = n//int(fs*duration)
        for pos in range(min(count, 1) if smoke else count):
            yield duration, pos*duration, slice(int(pos*duration*fs), int((pos+1)*duration*fs))


def filtered_eda(raw):
    if len(raw) < 28:
        return np.full_like(raw, np.nan)
    keep = np.isfinite(raw)
    if not keep.any():
        return np.full_like(raw, np.nan)
    y = raw if keep.all() else np.interp(np.arange(len(raw)), np.flatnonzero(keep), raw[keep])
    tonic = sosfiltfilt(butter(4, .05, fs=4, output="sos"), y)
    tonic[~keep] = np.nan
    return tonic


def eda_gate(x):
    return bool(len(x) and np.isfinite(x).all() and (x >= 0).all() and (x <= 100).all()
                and (np.abs(np.diff(x))*4 <= 10).all())


def probe_key(key, j, duration, start, snr=None):
    return key if duration == 60 and start == 0 else None


def segments(x, fs, durations, smoke, target):
    """Process a bounded number of equally sized windows without joining edges."""
    ratio = Fraction(target/fs).limit_denominator(10000)
    for d in durations:
        size = int(d*fs)
        n = len(x)//size
        if smoke:
            n = min(n, 1)
        step = min(1024, max(1, 1200000//size))
        for start in range(0, n, step):
            stop = min(n, start+step)
            local = x[start*size:stop*size].reshape(stop-start, size)
            finite = np.isfinite(local).all(axis=1)
            short = np.full((len(local), int(d*target)), np.nan)
            if finite.any():
                inputs = local if finite.all() else local[finite]
                short[finite] = resample_poly(inputs, ratio.numerator, ratio.denominator, axis=1)
            for i in np.flatnonzero(~finite):
                short[i] = rate(local[i], fs, target)
            yield d, start, local, finite, short[:, target:-target].copy()


def waveform(out, subject, key, x, fs, j, interval_j=None, kind="PPG", *,
             variant="baseline", snr=None, durations=DURATIONS):
    x = np.asarray(x, dtype=float).reshape(-1)
    if interval_j is not None:
        low, high, distance = {"ECG": (5, 20, .3), "PPG": (.5, 8, .3),
                               "RESP": (.05, 1., 1.)}[kind]
        filt = butter(4, [low, min(high, fs*.45)], btype="bandpass", fs=fs, output="sos")
        if kind == "ECG":
            width = max(1, int(.1*fs))
            kernel = np.ones(width)/width
    for d, start, local, finite, waves in segments(x, fs, durations, out.smoke, 25):
        if interval_j is not None:
            keep = finite & (np.ptp(local, axis=1) > 0)
            filtered = iter(sosfiltfilt(filt, local[keep], axis=1)) if keep.any() else iter(())
        for idx, w in enumerate(waves):
            anchor = key if d == 60 and start+idx == 0 else None
            out.add(subject, j, d, w, np.isfinite(w).all(), variant, snr=snr, probe=anchor)
            if interval_j is not None:
                v = np.empty(0)
                if keep[idx]:
                    y = next(filtered)
                    if kind == "ECG":
                        energy = np.diff(y, prepend=y[0])**2
                        y = np.convolve(energy, kernel, mode="same")
                    t = find_peaks(y, distance=distance*fs, prominence=.3*np.std(y))[0]/fs
                    v = np.diff(t[(t >= 1) & (t < d-1)])
                out.add(subject, interval_j, d, v, plausible(v, kind), variant,
                        snr=snr, probe=anchor)


def eda(out, subject, key, values, fs, first, variant="baseline"):
    x = np.asarray(values, dtype=float).reshape(-1)
    filt = butter(4, .05, fs=4, output="sos")
    for d, start, _, _, raw in segments(x, fs, DURATIONS, out.smoke, 4):
        keep = np.isfinite(raw).all(axis=1)
        tonic = np.full_like(raw, np.nan)
        if keep.any():
            tonic[keep] = sosfiltfilt(filt, raw[keep], axis=1)
        for offset, series in enumerate((raw, raw-tonic, tonic)):
            gates = np.isfinite(series).all(axis=1)
            if offset == 0 and first != 39:
                gates &= (series >= 0).all(axis=1) & (series <= 100).all(axis=1)
                gates &= (np.abs(np.diff(series, axis=1))*4 <= 10).all(axis=1)
            for idx, (wave, gate) in enumerate(zip(series, gates)):
                anchor = key if d == 60 and start+idx == 0 else None
                out.add(subject, first+offset, d, wave, gate, variant, probe=anchor)


def event_window(times, values, left, right, lo=None, hi=None, blocked=None):
    """An interval is inside only when both beats fall in the trimmed window."""
    if lo is None:
        keep = (times >= left) & (times < right)
        t, v = times[keep], values[keep]
    else:
        t, v = times[lo:hi], values[lo:hi]
    invalid = ~np.isfinite(v) | (v <= 0)
    use = invalid | (t-v >= left)
    t, v = t[use], v[use]
    v[invalid[use]] = np.nan
    delta = np.diff(t)
    gaps = np.flatnonzero((delta > 1.5*np.maximum(v[1:], .3)) | (delta <= 0)) + 1
    if len(gaps):
        v = np.insert(v, gaps, np.nan)
    gate = plausible(v) and (blocked is None or not blocked[lo:hi][use].any())
    return v, gate


def exported(out, subject, key, j, times, values, duration=None):
    times, values = np.asarray(times, float), np.asarray(values, float)
    if not len(times):
        return
    extent = max(0., float(times.max())) if duration is None else duration
    ordered = np.all(np.diff(times) >= 0)
    for d in DURATIONS:
        lefts = np.arange(int((extent+1e-7)//d))*d
        if out.smoke:
            lefts = lefts[:1]
        starts = np.searchsorted(times, lefts+1) if ordered else [None]*len(lefts)
        ends = np.searchsorted(times, lefts+d-1) if ordered else [None]*len(lefts)
        for left, a, b in zip(lefts, starts, ends):
            v, gate = event_window(times, values, left+1, left+d-1, a, b)
            out.add(subject, j, d, v, gate, probe=probe_key(key, j, d, left))
