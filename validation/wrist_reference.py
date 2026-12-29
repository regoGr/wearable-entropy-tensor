"""Comparison of wrist photoplethysmography with the manually annotated ECG in PhysioNet WRIST 1.0.0."""
from pathlib import Path
import argparse
import hashlib
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paired_check" / "analysis"))
from analysis_utils import pe3

FOLDER = "wrist-ppg-during-exercise-1.0.0"
ARCHIVE = "cb854ddfceb7504845b36aab1bd09453d1172f748cb55f81879f166775322dc5"
FS = 256
BOOT = 10000
SEED = 20261212


def unpack(path, work):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE:
            raise ValueError("WRIST archive checksum mismatch")
    with ZipFile(path) as z:
        sums = z.read(FOLDER + "/SHA256SUMS.txt").decode("ascii").splitlines()
        for line in sums:
            digest, name = line.split()
            if Path(name).name != name:
                raise ValueError("Non-flat WRIST archive")
            payload = z.read(FOLDER + "/" + name)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(name)
            (work / name).write_bytes(payload)
    return (work / "RECORDS").read_text().split()


def moving_peak_detector(y, refractory):
    """Elgendi-type positive-area detector, with explicitly fixed window rounding."""
    power = np.maximum(y, 0)**2
    short = np.convolve(power, np.ones(29)/29, mode="same")
    long = np.convolve(power, np.ones(171)/171, mode="same")
    interest = short > long + 0.02*power.mean()
    bounds = np.flatnonzero(np.diff(np.r_[False,interest,False]))
    candidates = np.array([a+np.argmax(y[a:b]) for a,b in zip(bounds[::2],bounds[1::2])
                           if b-a>=29], dtype=int)
    if not refractory:
        return candidates
    accepted = []
    for j in candidates:
        if not accepted or j-accepted[-1]>=0.30*FS:
            accepted.append(j)
        elif y[j]>y[accepted[-1]]:
            accepted[-1] = j
    return np.array(accepted, dtype=int)


def pulse_events(x, t, duration, polarity, prominence, clock):
    """Return contiguous runs of detected pulse peak times in integer samples."""
    if clock == "recorded":
        uniform = np.arange(duration*FS)/FS
        y = np.interp(uniform, t, x, left=np.nan, right=np.nan)
        for gap in np.flatnonzero(np.diff(t) > 0.05):
            y[(uniform > t[gap]) & (uniform < t[gap+1])] = np.nan
    else:
        y = x
    bounds = np.flatnonzero(np.diff(np.r_[False, np.isfinite(y), False]))
    sos = butter(2 if prominence in ("blocks","refractory") else 4, (0.5, 8.0), btype="bandpass", fs=FS, output="sos")
    runs = []
    for a,b in zip(bounds[::2],bounds[1::2]):
        if b-a < 3*FS or np.ptp(y[a:b]) == 0:
            continue
        filtered = sosfiltfilt(sos, polarity*y[a:b])
        if prominence in ("blocks","refractory"):
            peaks = moving_peak_detector(filtered,prominence=="refractory")
        else:
            peaks,_ = find_peaks(filtered, distance=0.30*FS, prominence=prominence*np.std(filtered))
        runs.append(peaks+a)
    return runs


def score(runs, left, seconds, coverage, omit_ties=False, relax_bounds=False):
    stop = left + seconds*FS
    selected = [peaks[(peaks>=left)&(peaks<stop)] for peaks in runs]
    events = sum(map(len,selected))
    selected = [v for v in selected if len(v)>1]
    if not selected:
        return np.nan, 0, events, 0.0, False
    intervals = np.concatenate([np.diff(v) for v in selected])
    labels = np.repeat(np.arange(len(selected)), [len(v)-1 for v in selected])
    h,n = pe3(intervals, np.diff(labels)==0)
    if omit_ties:
        triples = np.lib.stride_tricks.sliding_window_view(intervals,3) if len(intervals)>=3 else np.empty((0,3))
        unique = (np.diff(np.sort(triples,axis=1),axis=1)!=0).all(axis=1)
        kept = triples[unique & (labels[:-2]==labels[2:])]
        h,n = pe3(kept.ravel(), np.tile([True,True,False],len(kept))[:-1])
    cover = float(intervals.sum()/(seconds*FS))
    valid = (h is not None and n>=30 and cover>=coverage and
             np.all((intervals >= (0.25 if relax_bounds else 0.30)*FS) & (intervals <= 2.0*FS)))
    return h if h is not None else np.nan, n, events, cover, bool(valid)


def read_record(path):
    record = wfdb.rdrecord(str(path), channels=[1,14])
    ann = wfdb.rdann(str(path), "atr")
    if record.fs!=FS or ann.fs!=FS or record.sig_name!=["wrist_ppg","sample_times_for_all_signals_apart_from_ecg"]:
        raise ValueError(f"Unexpected metadata in {path.name}")
    x,t = record.p_signal.T
    keep = np.isfinite(t) & np.isfinite(x)
    if not np.array_equal(keep, np.arange(len(t)) < keep.sum()):
        raise ValueError("Unexpected non-terminal padding")
    x,t = x[keep], t[keep]
    t = t - t[0] + 60*np.cumsum(np.r_[0,np.diff(t)<-30])
    duration = (record.sig_len-1)//FS
    if not np.all(np.diff(t)>0) or abs(t[-1]-duration)>.005:
        raise ValueError("Ambiguous recording clock")
    if set(ann.symbol)-{"N", '"'}:
        raise ValueError("Unknown annotation type")
    r = ann.sample[np.asarray(ann.symbol)=="N"]
    return x,t,r,duration


def windows(work, names):
    scenarios = [
        ("main",60,0.8,1,0.30,"recorded"), ("omit_ties",60,0.8,1,0.30,"recorded"),
        ("lower025",60,0.8,1,0.30,"recorded"), ("reference_all",60,0.8,1,0.30,"recorded"), ("30s",30,0.8,1,0.30,"recorded"),
        ("120s",120,0.8,1,0.30,"recorded"), ("coverage60",60,0.6,1,0.30,"recorded"),
        ("coverage90",60,0.9,1,0.30,"recorded"), ("inverted",60,0.8,-1,0.30,"recorded"),
        ("moving",60,0.8,1,"blocks","recorded"), ("moving_sep",60,0.8,1,"refractory","recorded"), ("prominence60",60,0.8,1,0.60,"recorded"), ("nominal",60,0.8,1,0.30,"nominal")]
    entries = []
    for name in names:
        person, activity = name.split("_",1)
        x,t,r,duration = read_record(work/name)
        for scenario,seconds,cover,polarity,prom,clock in scenarios:
            ppg = pulse_events(x,t,duration,polarity,prom,clock)
            for window in range(duration//seconds):
                left = window*seconds*FS
                hp,npats,npulse,cp,ep = score(ppg,left,seconds,cover,scenario=="omit_ties",scenario=="lower025")
                he,nref,nbeat,ce,ee = score([r],left,seconds,cover,scenario=="omit_ties",scenario=="lower025")
                if scenario=="reference_all":
                    ee = bool(np.isfinite(he) and nref>=30 and ce>=cover)
                entries.append(dict(scenario=scenario,person=person,activity=activity,window=window,
                                    ppg=hp,ecg=he,pulse_patterns=npats,ecg_patterns=nref,
                                    pulse_coverage=cp,ecg_coverage=ce,eligible_ppg=ep,
                                    eligible_ecg=ee,paired=ep and ee,
                                    count_error_bpm=abs(npulse-nbeat)*60/seconds))
    return pd.DataFrame(entries)


def contrasts(frame):
    data = frame[frame.paired].copy()
    data["signed"] = data.ppg-data.ecg
    data["absolute"] = data.signed.abs()
    # Training folds use ECG only. The held-out participant contributes no windows.
    data["naive"] = np.nan
    for person in data.person.unique():
        test = data.person==person
        other = frame[frame.eligible_ecg & (frame.person!=person)]
        constant = other.groupby("person").ecg.median().median()
        data.loc[test,"naive"] = abs(data.loc[test,"ecg"]-constant)
    data["excess"] = data.absolute-data.naive
    data["within_005"] = (data.absolute<=.05).astype(float)
    data["within_010"] = (data.absolute<=.10).astype(float)
    data["within_002"] = (data.absolute<=.02).astype(float)
    keys = ["signed","absolute","naive","excess","within_002","within_005","within_010","count_error_bpm"]
    person = data.groupby("person")[keys].mean()
    base = frame.groupby("person")[["eligible_ppg","eligible_ecg","paired"]].mean()
    stats = dict(n_all=len(frame), n_ppg=int(frame.eligible_ppg.sum()), n_ecg=int(frame.eligible_ecg.sum()),
                 n_joint=len(data), n_participants=len(base), n_contributors=len(person),
                 n_better=int((person.excess<0).sum()), n_equal=int((person.excess==0).sum()),
                 n_worse=int((person.excess>0).sum()), pooled_mae=data.absolute.mean())
    rng = np.random.default_rng(SEED)
    for group in [base,person]:
        if group.empty:
            continue
        indexes = rng.integers(0,len(group),size=(BOOT,len(group)))
        for col in group:
            values = group[col].to_numpy()
            lo,hi = np.quantile(values[indexes].mean(axis=1), [.025,.975])
            stats[col] = values.mean()
            stats[col+"_low"] = lo
            stats[col+"_high"] = hi
    # A held-out constant has overlapping training sets. Use deletion and refit for
    # sensitivity of that contrast, not a confidence interval based on fixed folds.
    for col in ["naive","excess"]:
        for suffix in ["_low","_high"]:
            stats.pop(col+suffix,None)
    if len(person)<3:
        return stats, data
    for col in ["absolute"]:
        values = person[col].to_numpy()
        reduced = (values.sum()-values)/(len(values)-1)
        stats[col+"_loo_min"] = min(reduced)
        stats[col+"_loo_max"] = max(reduced)
    refits = []
    for omitted in person.index:
        train = frame[frame.eligible_ecg & (frame.person!=omitted)].groupby("person").ecg.median()
        errors = []
        for test, sub in data[data.person!=omitted].groupby("person"):
            constant = train.drop(test).median()
            errors.append((sub.absolute-abs(sub.ecg-constant)).mean())
        refits.append(np.mean(errors))
    stats["refit_min"] = min(refits)
    stats["refit_max"] = max(refits)
    # A direct cross-tabulation of apparent entropy agreement and event-count discrepancy.
    stats["near_005"] = int((data.absolute <= .05).sum())
    stats["near_but_10bpm"] = int(((data.absolute <= .05) & (data.count_error_bpm >= 10)).sum())
    # Reweight the conditional event-count discrepancy by participant and vary both cutoffs.
    if frame.scenario.iloc[0] == "main":
        rows = []
        for threshold in (0.02, 0.05, 0.10):
            near = data[data.absolute <= threshold]
            for events in (5, 10, 20):
                event_flag = (near.count_error_bpm >= events)
                person_counts = event_flag.groupby(near.person).mean()
                omitted = (person_counts.sum()-person_counts)/(len(person_counts)-1)
                rows.append(dict(entropy_cutoff=threshold,events_per_minute=events,
                                 minutes=len(near),minutes_above=int(event_flag.sum()),
                                 pooled=event_flag.mean(),contributors=len(person_counts),
                                 with_at_least_one=int((person_counts>0).sum()),
                                 balanced=person_counts.mean(),drop_one_min=omitted.min(),
                                 drop_one_max=omitted.max()))
        data.attrs["count_sensitivity"] = rows
    stats["ecg_median"] = data.ecg.median()
    stats["ppg_median"] = data.ppg.median()
    return stats, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"validation"/"results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as workdir:
        path = Path(workdir)
        names = unpack(args.archive,path)
        frame = windows(path,names)
    if len(names)!=19 or frame.person.nunique()!=8:
        raise ValueError("WRIST is incomplete")
    rows = []
    for scenario,group in frame.groupby("scenario",sort=False):
        values, paired = contrasts(group)
        rows.append(dict(scenario=scenario,**values))
        if scenario=="main":
            pd.DataFrame(paired.attrs["count_sensitivity"]).to_csv(args.out/"wrist_count_sensitivity.csv",index=False)
            pairs = paired.copy()
            pairs["abs_bucket"] = pd.cut(pairs.absolute,[-1,.02,.05,.10,1.0],labels=["0-0.02","0.02-0.05","0.05-0.10","0.10-1"])
            activity = group.groupby("activity").agg(records=("person","nunique"),all_windows=("paired","size"),
                       ppg=("eligible_ppg","sum"),ecg=("eligible_ecg","sum"),joint=("paired","sum"))
            per_person = pairs.groupby(["activity","person"])[["absolute","signed","naive","count_error_bpm"]].mean()
            activity["contributors"] = per_person.groupby(level=0).size()
            activity.join(per_person.groupby(level=0).mean()).to_csv(args.out/"wrist_activity.csv")
            # No identifiers, time stamps or individual traces in the released summary.
            print("Paired windows",values["n_joint"])
            pairs["event_gap"] = pd.cut(pairs.count_error_bpm,[-1,4.999,9.999,19.999,np.inf],
                                        labels=["<5","5-9","10-19","20+"])
            cross = pd.crosstab(pairs.abs_bucket,pairs.event_gap,dropna=False)
            cross.to_csv(args.out/"wrist_joint_counts.csv")
            print(cross)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out/"wrist_summary.csv",index=False)
    print(summary[["scenario","n_all","n_joint","n_contributors","paired","absolute","naive","excess","n_better"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
