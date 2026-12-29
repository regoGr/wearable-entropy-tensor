"""BIDMC, WF-PPG, Wearable Device, WESAD and EDABE analysis strata."""
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .signals import (arrays, csv_data, eda_gate, filtered_eda, grid, legacy_intervals,
                      plausible)


def probe(record, series, t, start, allowed=True):
    return f"{record}:{series}:{t}:{start:.8f}" if t == 60 and allowed else None


def bidmc(z, out):
    for f in sorted(k for k in z.namelist() if k.endswith("_Signals.csv")):
        record = Path(f).stem.split("_")[1]
        data = csv_data(z, f)
        data.columns = data.columns.str.strip()
        header = z.read(next(k for k in z.namelist() if k.endswith("/bidmc"+record+".hea"))).decode()
        source = re.search(r"/(s[0-9]+)/", header)[1]
        if header.split()[2] != "125" or int(header.split()[3]) != len(data):
            raise ValueError("Inconsistent BIDMC sample clock")
        for col, mode, j, k in [("II", "ECG", 6, 9), ("PLETH", "PPG", 67, 68)]:
            y = data[col].to_numpy(float)
            for t, start, sl in grid(len(y), 125, out.smoke):
                x = y[sl]
                v = legacy_intervals(x, 125, mode, t)
                out.add(source, j, t, v, None, probe=probe("BIDMC:"+record, mode+"_interval",
                                                           t, start, start == 0))
                out.add(source, k, t, resample_poly(x, 1, 5)[25:-25], None)
        if out.smoke:
            break


def wfppg(z, out):
    for f in sorted(k for k in z.namelist() if "_preprocessed_" in k and k.endswith(".csv")
                    and "__MACOSX" not in k):
        source = f.split("/")[-2]
        key = "WF-PPG:"+source+":"+Path(f).stem
        data = csv_data(z, f)
        data.columns = data.columns.str.strip()
        data = data.rename(columns={"PPG_Finger_G_AC": "PPG_Finger_G"})
        ts = data.Time.to_numpy(float)
        ts = ts-ts[0]
        dt = np.diff(ts)
        if dt.min() <= 0 or dt.max() > .1:
            continue
        for t, start, _ in grid(int(np.floor((ts[-1]+.01+1e-7)*100)), 100, out.smoke):
            keep = (ts >= start) & (ts < start+t)
            for col, mode, site, j in [("ECG", "ECG", "chest", 1),
                                      ("PPG_Wrist_G", "PPG", "wrist", 69),
                                      ("PPG_Finger_G", "PPG", "finger", 66)]:
                y = np.interp(np.arange(0, t, .01), ts[keep]-start, data.loc[keep, col].to_numpy(float))
                v = legacy_intervals(y, 100, mode, t)
                out.add(source, j, t, v, None, probe=probe(key, mode+"_"+site+"_interval",
                                                          t, start, start == 0))
        if out.smoke and out.window_count:
            break


def task_eda(out, subject, key, segment, left, baseline, bvp=None):
    tonic = filtered_eda(segment)
    for t, start, sl in grid(len(segment), 4, out.smoke):
        stamp = left + start
        raw = segment[sl]
        gate = eda_gate(raw)
        out.add(subject, 34, t, raw, gate, probe=probe(key, "EDA_raw", t, stamp,
                                                       baseline and start == 0))
        out.add(subject, 38, t, tonic[sl], gate)
        out.add(subject, 32, t, raw-tonic[sl], gate)
        if bvp is not None:
            wave = bvp[round(stamp*64):round((stamp+t)*64)]
            ibi = legacy_intervals(wave, 64, "PPG", t)
            out.add(subject, 69, t, ibi, plausible(ibi))


def wearable(z, out):
    folders = sorted({f.rsplit("/", 1)[0] for f in z.namelist() if f.endswith("/EDA.csv")})
    for path in folders:
        if out.smoke and "/STRESS/" not in path:
            continue
        group, record = path.split("/")[-2:]
        subject = record.split("_")[0]
        if group == "STRESS" and subject == "S02":
            continue  # Duplicate recording documented by the data provider.
        key = "Wearable:"+group+":"+record
        with z.open(path+"/EDA.csv") as b:
            origin = pd.Timestamp(b.readline().decode().strip())
            if float(b.readline().decode().split(",")[0]) != 4:
                raise ValueError("Unexpected EDA sampling rate")
            eda = pd.read_csv(b, header=None).iloc[:, 0].to_numpy(float)
        try:
            tags = csv_data(z, path+"/tags.csv", header=None).iloc[:, 0].map(pd.Timestamp)
        except pd.errors.EmptyDataError:
            continue
        times = [(t-origin).total_seconds() for t in tags]
        stress = group == "STRESS" and record.startswith("S") and len(times) >= 6
        parts = [0, 4] if stress else range(len(times)-1)
        for n in parts:
            a, b = times[n:n+2]
            if 0 <= a < b <= (len(eda)+1)/4:
                task_eda(out, subject, key, eda[round(a*4):round(b*4)], a, stress and n == 0)
        if out.smoke and out.window_count and stress:
            break


def wesad(z, out):
    for f in sorted(p for p in z.namelist() if p.endswith(".pkl") and "__MACOSX" not in p):
        subject = Path(f).stem
        data = arrays(z, f)
        labels = np.asarray(data["label"]).ravel()
        wrist = data["signal"]["wrist"]
        eda, bvp = (np.asarray(wrist[n]).ravel() for n in ("EDA", "BVP"))
        limits = np.r_[0, np.flatnonzero(np.diff(labels) != 0)+1, len(labels)]
        for a, b in zip(limits, limits[1:]):
            code = int(labels[a])
            if code in (1, 2):
                first, last = int(np.ceil(a/700*4)), int(np.floor(b/700*4))
                task_eda(out, subject, "WESAD:"+subject, eda[first:last], first/4, code == 1, bvp)
        del data, wrist, labels, eda, bvp
        if out.smoke:
            break


def edabe(z, out):
    for folder in ("Train", "Test"):
        for f in sorted(p for p in z.namelist() if p.startswith(folder+"/") and p.endswith(".csv")):
            subject = Path(f).stem.split("_")[0]
            external = folder == "Test"
            data = csv_data(z, f, sep=";", usecols=["time", "rawdata", "cleandata"])
            if not np.allclose(np.diff(data.time), 1/128, atol=1e-7):
                raise ValueError("Unexpected EDABE clock")
            for t, start, sl in grid(len(data), 128, out.smoke, (60,) if external else (30, 60, 120)):
                for j, col, label in [(35, "rawdata", "EDA_raw_4Hz"),
                                      (30, "cleandata", "EDA_expert_reconstruction_4Hz")]:
                    if external and j != 35:
                        continue
                    x = resample_poly(data[col].to_numpy(float)[sl], 1, 32)[4:-4]
                    out.add(subject, j, t, x, None, cohort="external_EDABE_Test" if external else None,
                            probe=probe("EDABE:"+subject, label, t, start, not external and start == 0))
            if out.smoke:
                break


def run(files, out):
    with ZipFile(files[0]) as z:
        {1: bidmc, 2: wfppg, 3: wearable, 4: wesad, 9: edabe}[out.i](z, out)
