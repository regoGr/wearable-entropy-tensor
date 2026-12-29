"""Readers for waveform archives, native annotations and supplied segments."""
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile
import numpy as np
from scipy.io import loadmat

from .signals import (arrays, eda, grid, inner_zip, legacy_intervals, plausible,
                      rate, valid, waveform)


def unpack212(buf, count):
    """Decode two signed 12-bit samples from three bytes."""
    triplets = np.frombuffer(buf, dtype=np.uint8, count=(count+1)//2*3).reshape(-1, 3)
    values = np.empty((len(triplets), 2), dtype=np.int16)
    hi = triplets[:, 1].astype(np.int16)
    values[:, 0] = triplets[:, 0] | ((hi & 15) << 8)
    values[:, 1] = triplets[:, 2] | ((hi & 240) << 4)
    values[values >= 2048] -= 4096
    return values.reshape(-1)[:count]


class PendingWindows:
    """Store the output of one chunk until the consumer reaches it in source order."""
    smoke = False

    def __init__(self):
        self.rows = []

    def add(self, *args, **kwargs):
        self.rows.append((args, kwargs))


def bounded_map(fn, stream, workers):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for item in stream:
            pending.append(pool.submit(fn, item))
            if len(pending) >= workers+1:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def butqdb(z, member, out, subject, stem, fs, n, fields):
    """Stream one recording at a time in chunks aligned to all three grids."""
    import os
    workers = int(os.environ.get("ENTROPY_FILTER_THREADS", "4"))
    if not 1 <= workers <= 24:
        raise ValueError("Use 1 to 24 filtering threads")
    calib = fields[2].split("/")[0]
    gain = float(calib.split("(")[0]) or 1
    offset = float(calib.split("(")[1].rstrip(")")) if "(" in calib else float(fields[4])

    def blocks(stream):
        for left in range(0, n, 1800*fs):
            count = min(1800*fs, n-left)
            raw = stream.read(count*2)
            if len(raw) != count*2:
                raise ValueError("Truncated ECG")
            yield left, raw

    def filter_block(item):
        left, raw = item
        key = stem.removesuffix("_ECG")+":chunk000" if left == 0 else None
        x = (np.frombuffer(raw, "<i2").astype(float)-offset)/gain
        block = PendingWindows()
        block.smoke = out.smoke
        waveform(block, subject, key, x, fs, 9, 6, "ECG")
        return block.rows

    with z.open(member) as stream:
        for rows in bounded_map(filter_block, blocks(stream), workers):
            for args, kwargs in rows:
                out.add(*args, **kwargs)


def wfdb(z, out):
    """Read interleaved WFDB 16 and 212 records from their member streams."""
    seen = set()
    for path in sorted(n for n in z.namelist() if n.endswith(".hea")):
        stem = Path(path).stem
        snr = None
        if out.i == 5:
            if not stem.endswith("_ECG"):
                continue
            source = stem[:3]
            cols = [(0, 9, 6, "ECG")]
        elif out.i == 6:
            if stem in ("bw", "ma", "em"):
                source = stem
                cols = [(0, 53, None, None), (1, 54, None, None)]
            elif re.fullmatch(r"11[89]e(00|06|12|18|24|_6)", stem):
                source = stem[:3]
                snr = -6.0 if stem.endswith("_6") else float(stem[-2:])
                cols = [(0, 11, 10, "ECG"), (1, 16, 15, "ECG")]
            else:
                continue
        else:
            source = f"s{int(stem.split('_')[0][1:]):02d}"
            cols = [(0, 24, 23, "ECG")] + [(n, 74+2*n, 73+2*n, "PPG") for n in range(1, 7)]
        role = (cols[0][1], snr)
        if out.smoke and role in seen:
            continue
        seen.add(role)
        header = z.read(path).decode("latin1").splitlines()
        _, channels, hz, length = header[0].split()[:4]
        fs, n, nchan = int(hz), int(length), int(channels)
        fmt = header[1].split()[1]
        if out.smoke:
            n = min(n, fs*120)
        if out.i == 5:
            if fmt != "16" or nchan != 1:
                raise ValueError("Check BUTQDB header")
            butqdb(z, path[:-4]+".dat", out, source, stem, fs, n, header[1].split())
            continue
        count = n*nchan
        with z.open(path[:-4]+".dat") as stream:
            if fmt == "16":
                data = np.frombuffer(stream.read(2*count), "<i2")
            elif fmt == "212":
                data = unpack212(stream.read((count+1)//2*3), count)
            else:
                raise ValueError("Unexpected WFDB encoding")
        data = data.reshape(n, nchan)
        for c, j, interval, mode in cols:
            fields = header[c+1].split()
            calib = fields[2].split("/")[0]
            gain = float(calib.split("(")[0]) or 1
            offset = float(calib.split("(")[1].rstrip(")")) if "(" in calib else float(fields[4])
            x = (data[:, c].astype(float)-offset)/gain
            waveform(out, source, stem, x, fs, j, interval, mode, snr=snr)


def edf(z, out):
    seen = set()
    for name in sorted(k for k in z.namelist() if k.endswith(".edf")):
        if out.smoke and Path(name).name in seen:
            continue
        seen.add(Path(name).name)
        source = name.split("/")[-2]
        b = z.read(name)
        n = int(b[252:256])
        def values(offset, width):
            return [b[256+n*offset+j*width:256+n*offset+(j+1)*width].decode().strip()
                    for j in range(n)]
        labels = values(0, 16)
        samples = np.array(values(216, 8), int)
        pmin, pmax, dmin, dmax = (np.array(values(i, 8), float) for i in (104, 112, 120, 128))
        # The export may include bytes after the final complete data record.
        offset, count = int(b[184:192]), int(b[236:244])
        width = int(samples.sum())
        if count < 0:
            count = (len(b)-offset)//(2*width)
        a = np.frombuffer(b, dtype="<i2", offset=offset, count=count*width).reshape(count, width)
        for c, label in enumerate(labels):
            if label not in ("eda:dry", "eda:gel", "ppg:finger", "ppg:wrist", "ecg:dry", "ecg:gel"):
                continue
            first = samples[:c].sum()
            y = a[:, first:first+samples[c]].ravel().astype(float)
            gain = (pmax[c]-pmin[c])/(dmax[c]-dmin[c])
            x = (y-dmin[c])*gain+pmin[c]
            fs = int(round(samples[c]/float(b[244:252])))
            key = f"{source}:{Path(name).stem}:{label}"
            if label.startswith("eda"):
                eda(out, source, key, x, fs, 42 if label.endswith("dry") else 45)
            else:
                j = {"ecg:dry": 20, "ecg:gel": 22, "ppg:finger": 88, "ppg:wrist": 90}[label]
                waveform(out, source, key, x, fs, j, j-1, label[:3].upper())


class RarStream:
    """Read selected members to stdout using libarchive's bsdtar."""
    def __init__(self, path):
        self.path = path
        self.exe = shutil.which("bsdtar") or shutil.which("tar.exe")
        if not self.exe:
            raise FileNotFoundError("Install bsdtar (libarchive) for RAR archives")
        self.names = self.call("-tf").decode("utf-8", "replace").splitlines()

    def call(self, opts, *names):
        return subprocess.check_output([self.exe, opts, str(self.path), *names])

    def read(self, name):
        if name not in self.names or name.startswith(("-", "@")):
            raise ValueError("Unexpected RAR member")
        return BytesIO(self.call("-xOf", name))


def marsh(archive, out):
    for key in sorted(n[:-8] for n in archive.names if n.endswith("/Data.txt")):
        subject = key.split("/")[-2]
        anchor = loadmat(archive.read(key+"IP.mat"))["IP"].size / 250.
        for label, fs, j, ij, mode, ann in [("ECG", 250, 9, 6, "ECG", 7),
                                            ("PPG", 500, 68, 67, "PPG", None),
                                            ("IP", 250, 109, 107, "RESP", 108),
                                            ("NASAL", 250, 112, 110, "RESP", 111)]:
            x = loadmat(archive.read(key+label+".mat"))[label].ravel()
            fs = min((125, 200, 250, 500, 1000, 2000), key=lambda h:abs(len(x)/h-anchor))
            if abs(len(x)/fs-anchor) > max(1., .002*anchor):
                raise ValueError("MARSH grid inconsistent with IP duration")
            waveform(out, subject, subject+":"+label, x, fs, j, ij, mode,
                     variant="conditional_IP250_clock")
            if ann:
                tag = label+"_annot"
                v = loadmat(archive.read(key+tag+".mat"))[tag].ravel()
                intervals = np.diff(v.astype(float))
                intervals[intervals <= 0] = np.nan
                out.add(subject, ann, None, intervals, bool(len(intervals) and np.isfinite(intervals).all()),
                        "provided_annotation_index")
        if out.smoke:
            break


def bluegreen(archive, out):
    from openpyxl import load_workbook

    def rows(name):
        book = load_workbook(archive.read(name), read_only=True, data_only=True)
        try:
            # In a smoke run retain one long raw experiment to exercise the
            # 120-second branch. The vendor exports use a 500 Hz sample grid.
            if (out.smoke and name.startswith("Raw signals/") and "Raw signals" in used
                    and (book.active.max_row or 0) < 120*500+1):
                return
            yield from book.active.values
        finally:
            book.close()

    used = set()
    refs = {}
    subject = None
    for row in rows("Subjects.xlsx"):
        if row[1] is not None and str(row[1]).strip().isdigit():
            # The numeric participant column sorts as integers in the source table.
            subject = f"{int(row[1]):02d}"
        match = re.search(r"(\d+)\s*$", str(row[4]))
        if match and subject is not None:
            refs[int(match[1])] = subject
    for name in sorted(archive.names):
        if not name.endswith(".xlsx") or not name.startswith(("Raw signals/", "Intervals/")):
            continue
        mode = name.split("/")[0]
        if out.smoke and mode == "Raw signals" and "long" in used:
            continue
        no = int(re.search(r"Experiment_(\d+)", name)[1])
        subject = refs[no]
        data = rows(name)
        header = next(data, None)
        if header is None:
            continue
        used.add(mode)
        values = np.array([[float(v) if isinstance(v, (float, int)) else np.nan for v in row]
                           for row in data], dtype=float)
        if mode == "Raw signals":
            values = values[np.isfinite(values).any(axis=1)]
            fs = round(1/np.nanmedian(np.diff(values[:, 0])))
            if len(values) >= 120*fs:
                used.add("long")
            for idx, j in [(1, 9), (2, 71), (3, 65), (4, 56)]:
                waveform(out, subject, f"experiment{no}:raw", values[:, idx], fs, j, j-1 if idx != 1 else 6,
                         "ECG" if idx == 1 else "PPG")
        else:
            headings = {"ECG", "Max vpg", "Max", "Min apg", "Int.tang", "Max apg", "Min"}
            columns = [i for i, h in enumerate(header) if str(h).strip() in headings]
            present = np.flatnonzero(np.isfinite(values[:, columns]).any(axis=1))
            for col in columns:
                series = values[:present[-1]+1, col] if len(present) else np.empty(0)
                out.add(subject, 25 if not col else 91+col, None, series, plausible(series),
                        "provided_cleaned_segment")


def dalia(z, out):
    with inner_zip(z, next(k for k in z.namelist() if k.lower() == "data.zip")) as data:
        for f in sorted(k for k in data.namelist() if k.endswith(".pkl") and "__MACOSX" not in k):
            item = arrays(data, f)
            subject = Path(f).stem
            chest, wrist = item["signal"]["chest"], item["signal"]["wrist"]
            for key, field, fs, j, mode in [(chest, "ECG", 700, 18, "ECG"),
                                            (chest, "Resp", 700, 114, "RESP"),
                                            (wrist, "BVP", 64, 105, "PPG")]:
                channel = {18:"chest_ECG", 114:"chest_RESP", 105:"wrist_BVP"}[j]
                waveform(out, subject, f"{subject}:{channel}:chunk000", key[field], fs, j, j-1, mode)
            eda(out, subject, f"{subject}:wrist_EDA:chunk000", np.asarray(wrist["EDA"]).ravel(), 4, 48)
            times = np.unique(np.asarray(item["rpeaks"]).ravel())/700
            for d, t, _ in grid(len(chest["ECG"]), 700, out.smoke):
                left, right = np.searchsorted(times, [t+1, t+d-1])
                v = np.diff(times[left:right])
                out.add(subject, 26, d, v, plausible(v), "published_reference",
                        probe=f"{subject}:chest_ECG:chunk000" if t == 0 and d == 60 else None)
            del item, chest, wrist
            if out.smoke:
                break


def yaad(z, out):
    seen = set()
    for f in sorted(k for k in z.namelist() if k.endswith(".dat") and k.startswith("Raw Data/")):
        group, kind = f.split("/")[1:3]
        if out.smoke and kind in seen:
            continue
        seen.add(kind)
        study = "multi" if "multimodal" in re.sub("[^a-z]", "", f.lower()) else "single"
        subject = study + ":P" + re.search(r"p(\d+)v", f)[1].zfill(2)
        x = np.fromstring(z.read(f).decode("utf-8-sig").replace(",", " "), sep=" ")
        if x.size != 5000:
            raise ValueError("Expected YAAD segments with 5000 samples")
        if kind == "ECG":
            out.add(subject, 8, None, x, bool(len(x) and np.isfinite(x).all()), "provided_segment")
            for fs, ij in [(128, 2), (256, 4)]:
                tag = f"clock_sensitivity_{fs}"
                y = rate(x, fs, 25)[25:-25]
                v = legacy_intervals(x, fs, "ECG", len(x)/fs)
                out.add(subject, ij+1, len(x)/fs, y, valid(y), tag)
                out.add(subject, ij, len(x)/fs, v, plausible(v), tag)
        elif kind == "GSR":
            out.add(subject, 33, None, x, bool(len(x) and np.isfinite(x).all()), "provided_segment")
            eda(out, subject, f, x[5*128:], 128, 39)


def run(files, out):
    if out.i in (10, 19):
        return (marsh if out.i == 10 else bluegreen)(RarStream(files[0]), out)
    with ZipFile(files[0]) as z:
        {5: wfdb, 6: wfdb, 7: wfdb, 8: edf, 14: dalia, 20: yaad}[out.i](z, out)
