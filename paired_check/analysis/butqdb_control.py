"""Assess waveform entropy eligibility within BUT QDB consensus quality segments."""
import argparse
from collections import defaultdict,Counter
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly

from analysis_utils import ROOT, require, write_csv, pe3, source_archive

DESCRIPTION=("All BUT QDB v1.0.0 ECG records and adjudicated consensus segments. "
    "Record-start-aligned complete 60-s windows wholly enclosed in one contiguous consensus run. "
    "Native 1000 Hz samples read as little-endian signed format 16. Missing sentinel -32768. "
    "25 Hz polyphase wave, Kaiser beta 5 and zero extension independently per window. "
    "Waveform eligibility requires native finite/nonconstant data and at least 30 valid ordinal templates. "
    "This deliberately does not test beat identification.")


def full_runs(segments,total):
    last=None
    for a,b,quality in segments:
        require(1<=a<=b<=total and quality in (0,1,2,3),"Invalid BUT QDB consensus annotation")
        if last:
            require(a>last[1],"Overlapping consensus annotations")
            if a==last[1]+1 and quality==last[2]:
                last=(last[0],b,quality)
                continue
            yield last
        last=(a,b,quality)
    if last:
        yield last


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",required=True,type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"computed")
    p.add_argument("--audit",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    archive_path,digest=source_archive(a.archives,"butqdb_1.0.0.zip")
    counts={k:Counter() for k in (1,2,3)}
    subjects=defaultdict(set)
    records=defaultdict(set)
    with ZipFile(archive_path) as z:
        headers=sorted(n for n in z.namelist() if n.endswith("_ECG.hea"))
        require(len(headers)==18,"Unexpected count of published ECG records")
        for n in headers:
            top,lead,*_=z.read(n).decode("utf-8").splitlines()
            record,channels,hz,size=top.split()[:4]
            require((channels,hz,lead.split()[1])==("1","1000","16"),"Unexpected WFDB layout")
            size=int(size)
            annotation=n.replace("_ECG.hea","_ANN.csv")
            with z.open(annotation) as stream:
                raw=[]
                for row in csv.reader(io.TextIOWrapper(stream,encoding="utf-8-sig")):
                    cells=row[9:12]
                    if not any(v.strip() for v in cells):
                        continue
                    require(len(cells)==3 and all(v.strip() for v in cells),"Partial consensus row")
                    raw.append(tuple(int(v) for v in cells))
            runs=list(full_runs(raw,size))
            with z.open(n.removesuffix(".hea")+".dat") as stream:
                for start,end,k in runs:
                    if k==0:
                        continue
                    begin=((start-1+59999)//60000)*60000
                    for i in range(begin,end-60000+1,60000):
                        stream.seek(2*i)
                        signal=np.frombuffer(stream.read(120000),dtype="<i2")
                        require(len(signal)==60000,"Truncated ECG window")
                        counts[k]["windows"]+=1
                        records[k].add(record)
                        subjects[k].add(record[:3])
                        if (signal==-32768).any() or np.ptp(signal.astype(np.int32))==0:
                            continue
                        h,m=pe3(resample_poly(signal.astype(float),1,40,padtype="constant"))
                        counts[k]["eligible"]+=h is not None and m>=30
    rows=[dict(consensus_quality_class=k,n_source_participants=len(subjects[k]),n_ecg_records=len(records[k]),
               n_windows=counts[k]["windows"],n_eligible=counts[k]["eligible"],
               pooled_fraction=counts[k]["eligible"]/counts[k]["windows"] if counts[k]["windows"] else None)
          for k in (1,2,3)]
    write_csv(a.out,"butqdb_raw_control.csv",rows)
    if a.audit:
        a.audit.write_text(json.dumps(dict(method=DESCRIPTION,archive_sha256=digest,records_scanned=18),
                                     indent=2)+"\n",encoding="utf-8")
    print(rows,flush=True)


if __name__=="__main__":
    main()
