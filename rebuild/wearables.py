"""Device exports, session archives and fixed-length segments."""
from io import BytesIO
from pathlib import Path
import pickletools
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from numba import njit

from .signals import (csv_data, eda, exported, grid, inner_zip, legacy_intervals, plausible, rate,
                      valid, waveform)


def time_grid(frame, step):
    times = pd.to_datetime(frame["date"].astype(str)+" "+frame["time"].astype(str))
    seconds = (times-times.min()).dt.total_seconds()
    g = pd.to_numeric(frame["value"], errors="coerce").groupby(seconds)
    series = g.first().mask(g.nunique() > 1)
    times = series.index.to_numpy(float)
    idx = np.rint(times/step).astype(int)
    keep = np.isclose(times, idx*step, atol=.01)
    y = np.full(int(np.ceil((round(times[-1])+step)/step)), np.nan)
    y[idx[keep]] = series.to_numpy(float)[keep]
    return y


def complete(x):
    return bool(len(x) and np.isfinite(x).all())


def qol(z, out):
    users = sorted(csv_data(z, "data/participants.csv").username.unique())
    ids = {name: f"P{index:02d}" for index, name in enumerate(users, 1)}
    data = csv_data(z, "data/ecg.csv")
    for idx, row in enumerate(data.itertuples()):
        y = np.fromstring(row.waveform_samples.strip("[]"), sep=" ")
        if len(y) not in (7488, 7500):
            raise ValueError("Unexpected QoL ECG segment length")
        t = len(y)/250
        v = legacy_intervals(y, 250, "ECG", t)
        tag = "baseline" if t == 30 else "provided_short_segment"
        out.add(row.username, 6, t, v, plausible(v), tag)
        out.add(row.username, 9, t, rate(y, 250, 25)[25:-25], complete(y), tag)
    data = csv_data(z, "data/eda.csv")
    for (subject, _), group in data.groupby(["username", "phase"]):
        x = group.scl_avg.to_numpy(float)
        out.add(subject, 31, None, x, complete(x), "provided_export")
        y = np.where(group.valid_data.to_numpy(bool), x, np.nan)
        out.add(subject, 31, None, y, complete(y), "vendor_valid_only")
        if out.smoke:
            break
    for unit in ("second", "minute"):
        data = csv_data(z, "data/fitbit_heart_rate_per_"+unit+".csv")
        for sid, group in data.groupby("username"):
            if unit == "minute":
                y = time_grid(group, 60)
                out.add(sid, 52, len(y)*60, y, complete(y), "whole_session_native_grid")
            else:
                y = time_grid(group, 1)
                for d, t, sl in grid(len(y), 1, out.smoke):
                    x = y[sl]
                    out.add(sid, 51, d, x, complete(x), probe=ids[sid]+":HR:1s" if t == 0 and d == 60 else None)
            if out.smoke and unit == "second":
                break


def ibi_export(raw, universe):
    """Keep offsets on the native clock, including explicit restart headers."""
    header, _, body = raw.partition(b"\n")
    epoch = float(header.split(b",")[0])
    repeated = b"IBI" in body.upper()
    if not body.strip():
        return epoch, np.empty(0), np.empty(0)
    if not repeated:
        rows = np.loadtxt(BytesIO(body), delimiter=",", ndmin=2)
        t, v = rows[:, 0], rows[:, 1]
        if not universe:
            return epoch, t, v
    else:
        starts, values = [], []
        shift = 0.
        for line in body.splitlines():
            if not line.strip():
                continue
            a, b = line.split(b",")
            if b.strip().upper() == b"IBI":
                shift = float(a)-epoch
            else:
                starts.append(float(a)+shift)
                values.append(float(b))
        t, v = np.asarray(starts), np.asarray(values)
    unique, first, count = np.unique(t, return_index=True, return_counts=True)
    keep = v[first].copy()
    for n in np.flatnonzero(count > 1):
        if len(np.unique(v[t == unique[n]])) > 1:
            keep[n] = np.nan
    return epoch, unique, keep


class PhysicalWindows:
    """One Nurse Stress baseline per subject, channel, start and duration."""
    def __init__(self, out):
        self.out = out
        self.smoke = out.smoke
        self.entries = {}

    def session(self, epoch, key):
        self.epoch, self.key = epoch, key
        self.position = {}

    def add(self, subject, j, d, x, gate, variant="baseline", *, probe=None, snr=None):
        p = (j, d)
        offset = self.position.get(p, 0)
        self.position[p] = offset + d
        physical = (j, d, self.epoch+offset)
        existing = self.entries.get(physical)
        if existing is None:
            canonical = self.key + f":chunk{offset//1800:03d}"
            self.entries[physical] = (canonical, probe is not None)
            self.out.add(subject, j, d, x, gate, variant, probe=probe)
        elif probe is not None and not existing[1]:
            self.entries[physical] = (existing[0], True)
            self.out.controls(subject, j, d, x, gate, existing[0])


def e4_session(z, out, subject, files, key, physical=None):
    for signal in ("BVP", "EDA", "IBI"):
        f = files.get(signal+".CSV")
        if not f or z.getinfo(f).file_size == 0:
            continue
        channel = "vendorIBI" if signal == "IBI" else signal
        record = key + ":" + channel
        target = physical or out
        if signal == "IBI":
            epoch, t, x = ibi_export(z.read(f), out.i == 12)
            if physical:
                physical.session(epoch, record)
            exported(target, subject, record+":chunk000", 61, t, x)
            continue
        with z.open(f) as stream:
            epoch = float(stream.readline().split(b",")[0])
            fs = float(stream.readline().split(b",")[0])
            if fs != (64 if signal == "BVP" else 4):
                raise ValueError("Unexpected E4 sample clock")
            take = int(fs*120) if out.smoke else None
            # Empty quoted cells are gaps. Retain each row on the export grid.
            try:
                y = pd.read_csv(stream, header=None, usecols=[0], nrows=take,
                                skip_blank_lines=False, float_precision="round_trip").iloc[:, 0].to_numpy(float)
            except pd.errors.EmptyDataError:
                continue
        if physical:
            physical.session(epoch, record)
        if signal == "BVP":
            waveform(target, subject, record+":chunk000", y, 64, 58, 57)
        else:
            eda(target, subject, record+":chunk000", y, 4, 27)


def lab_series(buf, step):
    """Read numeric buffers in the distributed pandas Series without executing pickle."""
    buffers = []
    for op, value, _ in pickletools.genops(buf):
        if op.name in ("BYTEARRAY8", "BINBYTES", "BINBYTES8") and len(value) >= 8:
            buffers.append(value)
    # The publisher's Series stores the same task index before and after
    # the numeric block. The final buffer contains index bytes, not samples.
    if (len(buffers) != 3 or buffers[0] != buffers[2]
            or len(buffers[1]) % 8 or len(buffers[0]) != len(buffers[1])):
        raise ValueError("Unsupported lab Series storage")
    data = np.frombuffer(buffers[1], dtype="<f8")
    pos = np.frombuffer(buffers[0], dtype="<i8")
    if len(data) != len(pos) or not len(data):
        raise ValueError("Unexpected lab series index")
    if not np.all(np.diff(pos) > 0) or np.any((pos-pos[0])%step):
        raise ValueError("Check lab index encoding")
    index = (pos-pos[0])//step
    if int(index[-1]) >= 64*3600*24 or index[-1] < 0:
        raise ValueError("Invalid task clock extent")
    y = np.full(index[-1]+1, np.nan)
    y[index] = data
    return y


LAB_TASKS = {"eye_closing", "relaxation_video", "arithmetix_easy", "arithmetix_hard",
             "n_back_easy", "n_back_hard", "stroop_easy", "stroop_hard",
             "sudoku_easy", "sudoku_hard"}


def standard(z, out):
    folders = {}
    for path in z.namelist():
        parts = path.split("/")
        if "__MACOSX" in path or len(parts) < 3:
            continue
        if out.i == 12 and ("Raw" not in parts or parts[-2].lower() != "empatica"):
            continue
        if parts[-1].upper() in ("BVP.CSV", "EDA.CSV", "IBI.CSV"):
            folders.setdefault("/".join(parts[:-1]), {})[parts[-1].upper()] = path
    for folder, files in sorted(folders.items()):
        parts = folder.split("/")
        if "BVP.CSV" not in files:
            continue
        if out.i == 13:
            subject = "S"+parts[-2][1:].zfill(2)
            key = subject+":"+parts[-1]
        else:
            subject, domain = parts[1:3]
            key = f"{subject}:{domain}:"+(parts[4] if domain == "Wild" else domain)
        e4_session(z, out, subject, files, key)
        if out.smoke and hasattr(out, "flush"):
            out.flush()
        if out.smoke and any(k[1] == 61 for k in out.stats):
            break
    if out.i == 12:
        seen = set()
        for f in sorted(z.namelist()):
            parts = f.split("/")
            if (len(parts) < 5 or parts[-4] not in ("Lab1", "Lab2")
                    or parts[-2] not in LAB_TASKS or "Labeled" not in parts):
                continue
            if parts[-1] not in ("e4_BVP.pickle", "e4_EDA.pickle"):
                continue
            if out.smoke and parts[-1] in seen:
                continue
            mode = "PPG" if "BVP" in parts[-1] else "EDA"
            key = f"{parts[1]}:{parts[2]}:task_view:{parts[-2]}:{mode}"
            y = lab_series(z.read(f), 1 if mode == "PPG" else 16)
            if parts[-1] == "e4_BVP.pickle":
                waveform(out, parts[1], key, y, 64, 68, 67, variant="provided_lab_task_view")
            else:
                eda(out, parts[1], key, y, 4, 35, "provided_lab_task_view")
            if len(y) >= (64 if "BVP" in f else 4)*60:
                seen.add(parts[-1])


def exams(z, out):
    with inner_zip(z, next(k for k in z.namelist() if k.endswith("/Data.zip"))) as data:
        standard(data, out)


def nurse(z, out):
    subject = None
    for f in sorted(k for k in z.namelist() if k.endswith(".zip") and "/" in k):
        with inner_zip(z, f) as data:
            files = {Path(k).name.upper(): k for k in data.namelist() if "__MACOSX" not in k}
            if subject != f.split("/")[0]:
                subject = f.split("/")[0]
                windows = PhysicalWindows(out)
            e4_session(data, out, subject, files, Path(f).stem, windows)
        if out.smoke and hasattr(out, "flush"):
            out.flush()
        if out.smoke and {27, 57, 61}.issubset(k[1] for k in out.stats):
            break


def regular_clock(frame, device, col, fs):
    t = (frame.phoneTimestamp.to_numpy(float)/1000 - 9*3600 if device == "PolarH10"
         else frame.timestamp.to_numpy(float)/(1e6 if device == "E4" else 1000))
    x = pd.to_numeric(frame[col], errors="coerce").to_numpy(float, copy=True)
    if "status" in frame:
        x[frame.status.to_numpy() == -999] = np.nan
    finite = np.isfinite(t)
    t, x = t[finite], x[finite]
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    times, idx, count = np.unique(t, return_index=True, return_counts=True)
    y = x[idx].copy()
    for j in np.flatnonzero(count > 1):
        if not np.all(x[idx[j]:idx[j]+count[j]] == y[j]):
            y[j] = np.nan
    times -= times[0]
    grid = np.arange(int(np.floor(times[-1]*fs+1e-7))+1)/fs
    v = np.interp(grid, times, y)
    if len(times) > 1:
        i = np.clip(np.searchsorted(times, grid, side="right")-1, 0, len(times)-2)
        gaps = np.diff(times) > 1.8/fs
        v[gaps[i] & (grid > times[i]+.5/fs) & (grid < times[i+1]-.5/fs)] = np.nan
    return v


def galaxy(z, out):
    seen = set()
    for f in sorted(z.namelist()):
        if not f.endswith(("/E4/BVP.csv", "/E4/IBI.csv", "/PolarH10/ECG.csv",
                           "/PolarH10/IBI.csv", "/GalaxyWatch/PPG.csv")):
            continue
        sid, device, signal = f.split("/")[-3:]
        role = (device, signal)
        if out.smoke and role in seen:
            continue
        frame = csv_data(z, f)
        if not len(frame):
            continue
        seen.add(role)
        if signal == "IBI.csv":
            polar = device == "PolarH10"
            divisor = 1000. if polar else 1e6
            times = frame["phoneTimestamp" if polar else "timestamp"].to_numpy(float)/divisor
            if polar:
                times -= 9*3600
            times -= times.min()
            key = f"{sid}:{device}:vendorIBI:chunk000"
            exported(out, sid, key, 14 if polar else 61, times,
                     frame.duration.to_numpy(float)/divisor, times.max()+1)
        else:
            col, fs, j, kind = {"PolarH10": ("ecg", 130, 13, "ECG"),
                                "GalaxyWatch": ("ppg", 25, 63, "PPG"),
                                "E4": ("value", 64, 60, "PPG")}[device]
            y = regular_clock(frame, device, col, fs)
            waveform(out, sid, f"{sid}:{device}:chunk000", y, fs, j, j-1, kind)


def wild(z, out):
    keys = {"ankle": 72, "chest": 73, "head": 74, "wrist": 106}
    names = ["data_ppg_"+kind for kind in keys]
    data = loadmat(BytesIO(z.read("WildPPG.mat")), variable_names=names)
    for kind, j in keys.items():
        for sid, subject in enumerate(data["data_ppg_"+kind].reshape(-1)):
            y = np.asarray(subject, float).squeeze()
            if y.ndim == 2 and y.shape[0] == 200 and y.shape[1] != 200:
                y = y.T
            if y.ndim != 2 or y.shape[1] != 200:
                raise ValueError(f"Expected rows of 200 PPG samples, got {y.shape}")
            for n, seg in enumerate(y):
                source = f"P{sid+1:02d}"
                out.add(source, j, None, seg, complete(seg), "provided_segment",
                        probe=source+kind if n == 0 else None)
                if out.smoke:
                    break
            if out.smoke:
                break


@njit(cache=True)
def ppi_segment(t, ppi, blocked, low, left, right):
    values = np.empty(2*(right-left), dtype=np.float64)
    first, last, n, gate = True, 0., 0, True
    for k in range(left, right):
        value = ppi[k]
        if not np.isfinite(value) or value <= 0:
            value = np.nan
        elif t[k]-value < low:
            continue
        if not first:
            delta = t[k]-last
            if delta <= 0 or (np.isfinite(value) and delta > 1.5*max(value, .3)):
                values[n] = np.nan
                n += 1
                gate = False
        first, last = False, t[k]
        if blocked[k] or not (.3 <= value <= 2.):
            gate = False
        values[n] = value
        n += 1
    return values[:n], gate and n > 0


def relax(z, out):
    """Scheduled days in the study time zone, with no windows between phases."""
    phases = [("2024-02-25T23:00:00Z", 7), ("2024-03-03T23:00:00Z", 14),
              ("2024-04-07T22:00:00Z", 14), ("2024-04-21T22:00:00Z", 7)]
    for f in sorted(k for k in z.namelist() if k.endswith("/ibi_data.parquet")):
        subject = f.split("/")[-2]
        data = pd.read_parquet(BytesIO(z.read(f)), engine="pyarrow",
                               columns=["timestamp", "ibi_ppi", "ibi_blocker"])
        data = data.sort_values("timestamp", kind="stable")
        times = data.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)/1e9
        ppi = data.ibi_ppi.to_numpy(float, na_value=np.nan)/1000
        blocked = data.ibi_blocker.fillna(True).to_numpy(bool)
        for phase, (origin, days) in enumerate(phases):
            base = pd.Timestamp(origin).timestamp()
            lo, hi = np.searchsorted(times, [base, base+86400*days])
            for d in (30, 60, 120):
                indices = np.unique(np.floor((times[lo:hi]-base)/d).astype(int))
                if out.smoke:
                    indices = indices[:2]
                else:
                    out.empty(subject, 91, d, 86400*days//d-len(indices))
                starts = base+indices*d
                edges = np.searchsorted(times, starts+1)
                ends = np.searchsorted(times, starts+d-1)
                day_seen = -1
                for w, start, a, b in zip(indices, starts, edges, ends):
                    x, gate = ppi_segment(times, ppi, blocked, start+1, a, b)
                    day = w*d//86400
                    probe = None
                    if d == 60 and day != day_seen:
                        probe = f"{subject}:phase{phase}:day{day:02d}"
                        day_seen = day
                    out.add(subject, 91, d, x, gate, probe=probe)
        if out.smoke:
            break


def run(files, out):
    for path in files:
        with ZipFile(path) as z:
            {11: qol, 12: standard, 13: exams, 15: galaxy, 16: wild,
             17: relax, 18: nurse}[out.i](z, out)
