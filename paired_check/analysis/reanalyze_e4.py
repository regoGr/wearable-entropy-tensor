"""Compare three E4 outputs within the same participant and minute."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from analysis_utils import ROOT, require, sha, write_csv, pe3, source_archive

PROTOCOL=ROOT/"supplement/e4_raw_protocol.json"
OUTPUTS=("PPG waveform","Investigator-derived pulse intervals","Device-reported interbeat intervals")
KEYS=("accounted","observed","finite","supported","technical","eligible","conditional_eligible")


def normalize_name(name):
    return name.replace("\\","/").strip("/")


def files_(archive):
    index={}
    for item in archive.infolist():
        if item.is_dir():
            continue
        name=normalize_name(item.filename)
        if any(x.startswith(".") or x=="__MACOSX" for x in name.split("/")):
            continue
        # E4 export filenames differ by letter case. Session paths retain their case.
        parent,_,filename=name.rpartition("/")
        key=parent+"/"+filename.upper() if parent else filename.upper()
        if key in index:
            raise ValueError(f"Duplicate export key in archive: {key}")
        index[key]=item.filename
    return index


def array(archive,path,**kw):
    with archive.open(path) as f:
        return pd.read_csv(f,**kw).to_numpy()


def standard_clock(archive,path):
    with archive.open(path) as f:
        origin=float(f.readline().decode("utf-8-sig").strip().split(",")[0])
        rate=float(f.readline().decode("utf-8").strip().split(",")[0])
    require(rate==64 and np.isfinite(origin),"Unexpected native BVP clock")
    return origin


def standard_wave(archive,path):
    return array(archive,path,header=None,skiprows=2,usecols=[0],dtype=np.float64)[:,0]


def standard_intervals(archive,path,origin):
    if not path:
        return None
    values=[]
    epoch=None
    with archive.open(path) as f:
        for row in csv.reader(io.TextIOWrapper(f,encoding="utf-8-sig")):
            if not row or not row[0].strip():
                continue
            if len(row)>=2 and row[1].strip().casefold()=="ibi":
                epoch=float(row[0])
                continue
            require(epoch is not None and len(row)>=2,"Interval export is missing its E4 clock header")
            values.append((float(row[0])+epoch-origin,float(row[1]) if row[1].strip() else np.nan))
    return np.asarray(values,float).reshape(-1,2)


@dataclass
class Session:
    participant: str
    start: float
    waveform: np.ndarray
    intervals: np.ndarray | None
    gaps: np.ndarray


def index_standard(archive,kind):
    filemap=files_(archive)
    refs=[]
    for name,path in filemap.items():
        parts=name.split("/")
        if parts[-1]!="BVP.CSV":
            continue
        if kind=="UNIVERSE" and not ("Raw" in parts and parts[-2].casefold()=="empatica"):
            continue
        pid=parts[1]
        ibi=filemap.get(name[:-7]+"IBI.CSV")
        refs.append((pid,standard_clock(archive,path),-archive.getinfo(path).file_size,path,ibi))
    return sorted(refs)


def named_standard(archive,kind):
    for pid,origin,_,path,ibi in index_standard(archive,kind):
        yield Session(pid,origin,standard_wave(archive,path),
                      standard_intervals(archive,ibi,origin),np.empty(0,dtype=int))


def galaxy(archive):
    filemap=files_(archive)
    for name,path in sorted(filemap.items()):
        if not name.endswith("/E4/BVP.CSV"):
            continue
        ibi=filemap.get(name[:-7]+"IBI.CSV")
        with archive.open(path) as stream:
            d=pd.read_csv(stream,usecols=["value","timestamp"],dtype={"timestamp":"int64","value":"float64"})
        times=d.timestamp.to_numpy()
        steps=np.diff(times)
        require(np.all(steps>0),"Non-monotone Galaxy waveform clock")
        gaps=np.flatnonzero(steps!=15625)+1
        require(np.all(steps[gaps-1]%15625==0),"Galaxy waveform gap off native clock")
        # This check prevents interpolation across a missing 64 Hz sample.
        require(not len(gaps),"Galaxy E4 release contains unexpected waveform discontinuity")
        if ibi is None:
            values=None
        else:
            with archive.open(ibi) as f:
                x=pd.read_csv(f,usecols=["timestamp","duration"],dtype={"timestamp":"int64","duration":"float64"})
            values=np.column_stack(((x.timestamp.to_numpy()-times[0])/1e6,x.duration.to_numpy()/1e6))
        yield Session(name.split("/")[1],times[0]/1e6,d.value.to_numpy(),values,gaps)


def nurse(archive):
    names=sorted(p for p in archive.namelist() if p.lower().endswith(".zip") and "/" in p)
    # The hierarchy contains participant / participant_unix-session-start.zip.
    # Source order is checked against the BVP headers, which set the time grid.
    by_key=[]
    for n in names:
        path=Path(n)
        try: by_key.append((path.parts[0],int(path.stem.rsplit("_",1)[1]),n))
        except (ValueError,IndexError) as exc: raise ValueError("Unidentified Nurse Stress session") from exc
    for pid,_,name in sorted(by_key):
        with ZipFile(io.BytesIO(archive.read(name))) as member:
            f=files_(member)
            w=f["BVP.CSV"]
            origin=standard_clock(member,w)
            yield Session(pid,origin,standard_wave(member,w),
                          standard_intervals(member,f.get("IBI.CSV"),origin),np.empty(0,dtype=int))


def sessions(archive,name):
    if name=="GalaxyPPG":
        yield from galaxy(archive)
    elif name=="Nurse Stress":
        yield from nurse(archive)
    elif name=="Wearable Exam Stress":
        container=next(n for n in archive.namelist() if n.endswith("/Data.zip"))
        with ZipFile(io.BytesIO(archive.read(container))) as inner:
            yield from named_standard(inner,name)
    else:
        yield from named_standard(archive,name)


def candidate_events(x, fs, config):
    finite=np.isfinite(x)
    breaks=np.flatnonzero(np.diff(np.r_[False,finite,False]))
    filt=butter(config["butterworth_order"],[config["low_hz"],config["high_hz"]],
                btype="bandpass",fs=fs,output="sos")
    blocks=[]
    for a,b in zip(breaks[::2],breaks[1::2]):
        raw=x[a:b]
        if len(raw)<fs*config["minimum_run_s"] or np.ptp(raw)==0:
            continue
        y=sosfiltfilt(filt,raw)
        peaks,_=find_peaks(y,distance=config["separation_s"]*fs,
                          prominence=config["prominence_sd"]*np.std(y))
        times=(peaks+a)/fs
        if len(times)>1:
            blocks.append(np.column_stack((times[1:],np.diff(times))))
    return np.concatenate(blocks) if blocks else np.empty((0,2))


def clean_export(export,extent,warnings):
    if export is None:
        warnings["sessions_without_ibi_file"]+=1
        return None
    if not len(export):
        warnings["sessions_with_empty_export"]+=1
        return export
    finite_t=np.isfinite(export[:,0])
    warnings["interval_rows_without_timestamp"]+=int((~finite_t).sum())
    if not finite_t.any():
        warnings["sessions_with_unverified_export_clock"]+=1
        return None
    export=export[finite_t]
    end=export[:,0]
    if np.max(end)<0 or np.min(end)>extent:
        warnings["sessions_with_unverified_export_clock"]+=1
        return None
    order=np.argsort(end,kind="stable")
    data=export[order].copy()
    diff=np.diff(data[:,0])
    starts=np.r_[0,np.flatnonzero(diff!=0)+1]
    warnings["repeated_export_timestamp_rows"]+=len(data)-len(starts)
    for a,b in zip(starts,np.r_[starts[1:],len(data)]):
        if b-a>1 and not np.all(data[a:b,1]==data[a,1]):
            data[a,1]=np.nan
            warnings["conflicting_export_timestamp_groups"]+=1
    chosen=data[starts]
    diff=np.diff(chosen[:,0])
    warnings["orientation_pairs"]+=len(diff)
    warnings["orientation_previous_matches"]+=int(np.sum(np.isclose(diff,chosen[:-1,1],rtol=0,atol=.001)))
    warnings["orientation_ending_matches"]+=int(np.sum(np.isclose(diff,chosen[1:,1],rtol=0,atol=.001)))
    return chosen


def interval_status(block,left,seconds,tol,bounds):
    if not len(block):
        return False,None,0,False,0.
    endpoints,values=block.T
    starts=endpoints-values
    # A positive-duration crossing is outside this minute by design.
    inside=(starts>=left)|(~np.isfinite(values))|(values<=0)
    endpoints,values,starts=endpoints[inside],values[inside],starts[inside]
    if not len(values):
        return False,None,0,False,0.
    links=np.abs(starts[1:]-endpoints[:-1])<=tol
    h,n=pe3(values,links)
    durations=np.isfinite(values)&(values>=bounds[0])&(values<=bounds[1])
    if not durations.all() or np.any(starts[1:]<endpoints[:-1]-tol):
        return True,h,n,False,0.
    a=np.argsort(starts,kind="stable")
    start=starts[a]
    end=endpoints[a]
    previous=np.r_[start[0],np.maximum.accumulate(end)[:-1]]
    coverage=float(np.maximum(0,end-np.maximum(start,previous)).sum()/seconds)
    require(0<=coverage<=1+1e-10,"Interval coverage outside range")
    return True,h,n,True,coverage


def bounds_for_grid(data,seconds,total):
    return np.searchsorted(data[:,0],np.arange(total+1)*seconds,side="left")


def gather(stats,observed,h,n,tech,minimum):
    stats["accounted"]+=1
    stats["observed"]+=observed
    stats["finite"]+=h is not None
    supported=n>=minimum and h is not None
    stats["supported"]+=supported
    stats["technical"]+=tech
    eligible=supported and tech
    stats["eligible"]+=eligible
    stats["conditional_eligible"]+=eligible and observed
    if eligible:
        stats["h_sum"]+=h
    return eligible


def evaluate(session,source,warnings,config):
    fs=config["waveform"]["native_hz"]
    seconds=config["grid"]["seconds"]
    width=seconds*fs
    total=len(session.waveform)//width
    if not total:
        warnings["short_sessions"]+=1
        return
    if abs(session.start-source["last_start"])<1e-6:
        warnings["sessions_with_same_start"]+=1
    require(session.start>=source["last_start"]-1e-6,"Nonchronological source session ordering")
    prior=source["last_end"]
    first=max(0,int(np.ceil((prior-session.start)/seconds-1e-8))) if np.isfinite(prior) else 0
    source["last_start"]=session.start
    source["last_end"]=max(prior,session.start+len(session.waveform)/fs)
    warnings["full_windows_excluded_due_to_overlapping_sessions"]+=min(first,total)
    if first>=total:
        warnings["entire_sessions_excluded_due_to_overlap"]+=1
        return
    warnings["analyzed_sessions"]+=1
    detector=candidate_events(session.waveform,fs,config["detector"])
    export=clean_export(session.intervals,len(session.waveform)/fs,warnings)
    det_indices=bounds_for_grid(detector,seconds,total)
    exp_indices=bounds_for_grid(export,seconds,total) if export is not None else None
    minimum=config["entropy"]["min_patterns"]
    tol=config["entropy"]["interval_tolerance_s"]
    bounds=config["interval_gate"]["bounds_s"]
    cmain=config["interval_gate"]["coverage_main"]
    others=config["interval_gate"]["sensitivity_coverages"]
    for offset in range(first,total):
        left=offset*seconds
        wave=session.waveform[offset*width:(offset+1)*width]
        wf=np.isfinite(wave).all()
        h,n=pe3(resample_poly(wave,25,64,window=("kaiser",5.),padtype="constant")) if wf else (None,0)
        gather(source["rows"][0],np.isfinite(wave).any(),h,n,bool(wf and np.ptp(wave)>0),minimum)
        statuses=[]
        for i,(out,ix) in enumerate(((detector,det_indices),(export,exp_indices)),1):
            if ix is None:
                source["rows"][i]["unknown"]+=1
                statuses.append(None)
                continue
            block=out[ix[offset]:ix[offset+1]]
            observed,entropy,npat,physically_valid,cov=interval_status(block,left,seconds,tol,bounds)
            elig=gather(source["rows"][i],observed,entropy,npat,bool(physically_valid and cov>=cmain),minimum)
            statuses.append((elig,observed))
            for threshold in others:
                source["sensitivity"][i,threshold]+=bool(npat>=minimum and entropy is not None and physically_valid and cov>=threshold)
        a,b=statuses
        if a is None or b is None:
            source["paired"]["unknown"]+=1
        else:
            pair="both" if a[0] and b[0] else "detector_only" if a[0] else "export_only" if b[0] else "neither"
            source["paired"][pair]+=1
            if a[1] and b[1]:
                source["paired"]["both_observed"]+=1
                source["paired"]["both_observed_detector_eligible"]+=a[0]
                source["paired"]["both_observed_export_eligible"]+=b[0]


def bootstrap(x,config,seed_offset):
    if not len(x):
        return (None,None)
    rng=np.random.default_rng(config["resampling"]["seed"]+seed_offset)
    a=rng.choice(np.asarray(x,float),(config["resampling"]["replicates"],len(x)),replace=True).mean(axis=1)
    return tuple(float(v) for v in np.quantile(a,[.025,.975]))


def div(n,d):
    return float(n/d) if d else None


def summarize(name,sources,config):
    selected=[x for x in sources.values() if x["rows"][0]["accounted"]>0]
    require(len(selected)==config["sources_expected"][name],"Wrong number of included waveform participants")
    out=[]
    for i,rep in enumerate(OUTPUTS):
        st=[x["rows"][i] for x in selected]
        sums={f"n_{k}":int(sum(x[k] for x in st)) for k in (*KEYS,"unknown")}
        fractions=[x["eligible"]/x["accounted"] for x in st if x["accounted"]]
        conditional=[x["eligible"]/x["observed"] for x in st if x["observed"]]
        clo,chi=bootstrap(fractions,config,i)
        ev=[x["h_sum"]/x["eligible"] for x in st if x["eligible"]]
        out.append(dict(dataset=name,output=rep,n_participants=len(selected),n_participants_known=len(fractions),
              n_participants_observed=len(conditional),**sums,
              source_mean_fraction=float(np.mean(fractions)) if fractions else None,ci_low=clo,ci_high=chi,
              pooled_fraction=div(sums["n_eligible"],sums["n_accounted"]),
              source_mean_observed_fraction=float(np.mean(conditional)) if conditional else None,
              pooled_observed_fraction=div(sums["n_eligible"],sums["n_observed"]),
              mean_entropy_in_eligible=float(np.mean(ev)) if ev else None,
              sources_with_eligible_entropy=len(ev)))
        require(sums["n_eligible"]<=min(sums[f"n_{v}"] for v in ("finite","supported","technical","observed"))<=sums["n_accounted"],
                "Gate intersection invariant")
        require(sums["n_accounted"]+sums["n_unknown"]==sum(x["rows"][0]["accounted"] for x in selected),
                "Known plus unknown does not match waveform grid")
    pair_keys=("both","detector_only","export_only","neither")
    pairs=[x["paired"] for x in selected]
    pn={k:int(sum(x[k] for x in pairs)) for k in (*pair_keys,"unknown","both_observed",
          "both_observed_detector_eligible","both_observed_export_eligible")}
    diffs=[(x["detector_only"]-x["export_only"])/sum(x[k] for k in pair_keys) for x in pairs if sum(x[k] for k in pair_keys)]
    low,high=bootstrap(diffs,config,10)
    pair=dict(dataset=name,**pn,n_participants=len(diffs),n_known=sum(pn[k] for k in pair_keys),
              source_mean_detector_minus_export=float(np.mean(diffs)) if diffs else None,ci_low=low,ci_high=high)
    require(sum(pn[k] for k in pair_keys)+pn["unknown"]==out[0]["n_accounted"],"Pairing does not reconcile")
    sensitivities=[]
    for i in (1,2):
        for threshold in sorted([config["interval_gate"]["coverage_main"],*config["interval_gate"]["sensitivity_coverages"]]):
            vals=[(s["rows"][i]["eligible"] if threshold==config["interval_gate"]["coverage_main"] else s["sensitivity"][i,threshold],
                   s["rows"][i]["accounted"]) for s in selected if s["rows"][i]["accounted"]]
            sensitivities.append(dict(dataset=name,output=OUTPUTS[i],coverage_threshold=threshold,
               n_eligible=int(sum(a for a,b in vals)),n_accounted=int(sum(b for a,b in vals)),
               source_mean_fraction=float(np.mean([a/b for a,b in vals])) if vals else None))
    return out,pair,sensitivities


def study(name,archives,config):
    sources=defaultdict(lambda:dict(rows=[Counter(),Counter(),Counter()],paired=Counter(),sensitivity=Counter(),
                                   last_start=-np.inf,last_end=-np.inf))
    warnings=Counter()
    hashes={}
    for filename in config["datasets"][name]:
        path,hashes[filename]=source_archive(archives,filename)
        with ZipFile(path) as archive:
            for record in sessions(archive,name):
                warnings["raw_waveform_sessions"]+=1
                evaluate(record,sources[record.participant],warnings,config)
                if warnings["raw_waveform_sessions"]%50==0:
                    print(f"{name}: {warnings['raw_waveform_sessions']} sessions",flush=True)
    require(warnings["orientation_ending_matches"]>warnings["orientation_previous_matches"],
            "Device timestamp end-anchor convention not supported")
    out,pair,sensitivity=summarize(name,sources,config)
    return dict(main=out,paired=pair,sensitivity=sensitivity,
                integrity=dict(dataset=name,sources=len(sources),archives=hashes,quality_checks=dict(warnings)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",required=True,type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"computed")
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--dataset",help="Optionally rerun one named cohort into a separate output directory.")
    args=parser.parse_args()
    config=json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    args.out.mkdir(parents=True,exist_ok=True)
    all_=[]
    chosen=tuple(config["datasets"])
    if args.dataset:
        require(args.dataset in chosen and args.out.resolve()!=(ROOT/"figure_data").resolve(),
                "A single-dataset check requires a valid name and separate output directory")
        chosen=(args.dataset,)
    for name in chosen:
        print("Recomputing",name,flush=True)
        result=study(name,args.archives,config)
        all_.append(result)
        print(name,[(r["n_accounted"],r["n_eligible"],round(100*r["source_mean_fraction"],2)) for r in result["main"]],flush=True)
    write_csv(args.out,"e4_raw_60s.csv",[r for item in all_ for r in item["main"]])
    write_csv(args.out,"e4_raw_paired.csv",[item["paired"] for item in all_])
    write_csv(args.out,"e4_raw_sensitivity.csv",[r for item in all_ for r in item["sensitivity"]])
    if args.audit:
        args.audit.write_text(json.dumps(dict(protocol_sha256=sha(PROTOCOL),studies=[v["integrity"] for v in all_]),indent=2)+"\n",encoding="utf-8")
    print("Selected raw baselines and paired grids reconciled.",flush=True)


if __name__=="__main__":
    main()
