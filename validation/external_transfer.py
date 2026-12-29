"""Replication using locked optical settings. No individual records are written."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse, hashlib, io, json, re
import numpy as np
import pandas as pd
import h5py
import scipy.io
from scipy.signal import butter, sosfiltfilt, find_peaks
from wfdb.processing import xqrs_detect, gqrs_detect
import wrist_reference as wr

HERE = Path(__file__).resolve().parent
INPUTS = json.loads((HERE/'transfer_inputs.json').read_bytes())
SEED, B = 20261212, 10000
COHORTS = list(INPUTS)


def read_data(cohort, path):
    info = INPUTS[cohort]
    if cohort != 'CapnoBase' and hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
        raise ValueError(f'Unexpected {cohort} archive')
    if cohort == 'WRIST':
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            names = wr.unpack(path,tmp)
            for name in names:
                x,t,r,duration = wr.read_record(tmp/name)
                yield dict(person=name.split('_')[0], fs=256, nmin=duration//60, r=r,
                           runs=wr.pulse_events(x,t,duration,1,0.30,'recorded'))
        return
    with ZipFile(path) as z:
        if cohort == 'CapnoBase':
            # Borealis dynamically generates bundle zip headers. Check every original file.
            files = {Path(f).name:f for f in z.namelist() if f.endswith('_8min.mat')}
            if len(files)!=42 or set(files)!=set(info['members']):raise ValueError('Incomplete CapnoBase')
            for name in sorted(files):
                buf=z.read(files[name])
                if hashlib.md5(buf).hexdigest()!=info['members'][name]['md5']:
                    raise ValueError('Unexpected CapnoBase member')
                with h5py.File(io.BytesIO(buf),'r') as h:
                    fs=300
                    for channel in ['ecg','pleth']:
                        assert h['param/samplingrate/'+channel][()].item()==fs
                        assert h['signal/'+channel+'/y'].size==144001
                    def labels(c):
                        x=h['labels/'+c+'/peak/x'][()].ravel()-1
                        assert np.all(x==np.rint(x)) and np.all(np.diff(x)>0)
                        assert x[0]>=0 and x[-1]<=144000
                        return x.astype('int64')
                    yield dict(person=name,fs=fs,nmin=8,r=labels('ecg'),pulse=labels('pleth'),
                         ppg=h['signal/pleth/y'][()].ravel(),ecg=h['signal/ecg/y'][()].ravel(),
                         adult=h['meta/subject/age'][()].item()>=18)
        elif cohort == 'IEEE':
            names=sorted(n for n in z.namelist() if re.search(r'/DATA_\d\d_TYPE0[12]\.mat$',n))
            assert len(names)==12
            for name in names:
                sig=scipy.io.loadmat(io.BytesIO(z.read(name)),variable_names=['sig'])['sig']
                assert sig.shape[0]==6
                yield dict(person=name,fs=125,nmin=sig.shape[1]//7500,ecg=sig[0].astype(float),
                           ppg=sig[1].astype(float),second=sig[2].astype(float),
                           trace=scipy.io.loadmat(io.BytesIO(z.read(name[:-4]+'_BPMtrace.mat')))['BPM0'].ravel())
        elif cohort=='MIMIC':
            folder='mimic_perform_test_a_wfdb/'
            names=z.read(folder+'RECORDS').decode().split()
            assert len(names)==len(set(names))==100
            for name in names:
                hdr=z.read(folder+name+'.hea').decode().splitlines()
                assert hdr[0].split()[1:]==['3','125','75001']
                raw=np.frombuffer(z.read(folder+name+'.dat'),dtype='<i2').reshape(-1,3)
                assert len(raw)==75001
                def physical(index,signal):
                    line=hdr[index+1].split()
                    assert line[1]=='16' and line[8].strip(',')==signal
                    gain,zero=line[2].split('/')[0].split('(')
                    y=(raw[:,index].astype(float)-float(zero[:-1]))/float(gain)
                    y[raw[:,index]==-32768]=np.nan
                    return y
                yield dict(person=name,fs=125,nmin=10,ecg=physical(1,'ECG'),ppg=physical(0,'PPG'))
        else:
            raise ValueError(cohort)


def segments(x,fs):
    valid=np.isfinite(x)
    borders=np.flatnonzero(np.diff(np.r_[False,valid,False]))
    for a,b in zip(borders[::2],borders[1::2]):
        if b-a>=3*fs and np.ptp(x[a:b])>0:
            yield a,x[a:b]


def optical(x,fs):
    filt=butter(4,(.5,8.),btype='bandpass',output='sos',fs=fs)
    events=[]
    for start,segment in segments(x,fs):
        y=sosfiltfilt(filt,segment)
        p=find_peaks(y,distance=.3*fs,prominence=.3*np.std(y))[0]
        events.append(p+start)
    return events


def electrical(x,fs,kind='XQRS'):
    out=[]
    for start,segment in segments(x,fs):
        if len(segment)<10*fs:continue
        # Common affine scaling removes the arbitrary ADC scale in the treadmill data.
        center=np.median(segment)
        amplitude=np.percentile(np.abs(segment-center),99)
        if amplitude<=0:continue
        v=(segment-center)/amplitude
        q=xqrs_detect(v,fs,verbose=False) if kind=='XQRS' else gqrs_detect(sig=v,fs=fs)
        out.append(q+start)
    return out


def eval_minute(runs,fs,j,variant):
    start=60*j*fs
    parts=[q[(q>=start)&(q<start+fs*60)]-start for q in runs]
    if variant=='grid_10ms':
        parts=[np.rint(q*100./fs).astype(int) for q in parts]
        fs=100
    count=sum(len(q) for q in parts)
    seq=[np.diff(q) for q in parts if len(q)>1]
    if not seq:return count,np.nan,False
    d=np.concatenate(seq)
    cover=d.sum()/(60*fs)
    within=(min(d)>=.30*fs and max(d)<=2*fs)
    triples=[np.lib.stride_tricks.sliding_window_view(g,3) for g in seq if len(g)>=3]
    if not triples:return count,np.nan,False
    patterns=np.vstack(triples)
    if variant=='omit_ties':
        patterns=patterns[(np.diff(np.sort(patterns,axis=1),axis=1)>0).all(axis=1)]
    if len(patterns)<30 or cover<.8:return count,np.nan,False
    order=np.argsort(patterns,axis=1,kind='stable')
    freq=np.bincount(3*order[:,0]+order[:,1])
    f=freq[freq>0]/len(order)
    return count,float(-np.sum(f*np.log(f))/np.log(6)),bool(within)


def evaluate(cohort,record,trace):
    fs=record['fs']
    ecg=[record['r']] if 'r' in record else electrical(record['ecg'],fs)
    ppg=record['runs'] if 'runs' in record else optical(record['ppg'],fs)
    variants={name:(ppg,ecg) for name in ['main','grid_10ms','omit_ties','allow_rr']}
    if cohort=='IEEE':variants['channel_2']=(optical(record['second'],fs),ecg)
    if cohort in ('IEEE','MIMIC'):variants['gqrs']=(ppg,electrical(record['ecg'],fs,'GQRS'))
    if cohort=='CapnoBase':
        variants['marked_ppg']=([record['pulse']],ecg)
        variants['auto_ecg']=(ppg,electrical(record['ecg'],fs))
        variants['adults' if record['adult'] else 'under_18']=(ppg,ecg)
    if cohort=='IEEE':
        for kind in ('main','gqrs'):
            peaks=np.concatenate(variants[kind][1])
            errors=[]
            for j,bpm in enumerate(record['trace']):
                idx=peaks[(peaks>=2*j*fs)&(peaks<(2*j+8)*fs)]
                if len(idx)>1 and np.isfinite(bpm):
                    errors.append(abs(60*fs/np.diff(idx).mean()-float(bpm)))
            trace.append(dict(scenario=kind,total=len(record['trace']),observed=len(errors),
                              hr_mae=np.mean(errors),hr_median=np.median(errors)))
    for variant,(p,r) in variants.items():
        for j in range(record['nmin']):
            npk,hp,ap=eval_minute(p,fs,j,variant)
            nr,hr,ar=eval_minute(r,fs,j,variant)
            if variant=='allow_rr':ar=np.isfinite(hr)
            yield dict(person=record['person'],scenario=variant,minute=j,ppg=hp,ecg=hr,
                       accept_p=ap,accept_r=ar,paired=ap and ar,event_diff=abs(npk-nr))


def mean_ci(s):
    a=np.asarray(s,dtype=float)
    if not len(a):return np.nan,np.nan,np.nan
    idx=np.random.default_rng(SEED).integers(len(a),size=(B,len(a)))
    lo,hi=np.quantile(a[idx].mean(axis=1),[.025,.975])
    return a.mean(),lo,hi


def summaries(cohort,df,constant):
    res=[];cut=[]
    for variant,g in df.groupby('scenario',sort=False):
        eligible=g[g.accept_r].groupby('person').ecg.median()
        p=g[g.paired].copy()
        p['absolute']=(p.ppg-p.ecg).abs()
        p['signed']=p.ppg-p.ecg
        if cohort=='WRIST':
            pred={x:eligible.drop(x).median() for x in eligible.index}
            p['baseline']=(p.ecg-p.person.map(pred)).abs()
        else:p['baseline']=(p.ecg-constant).abs()
        preds={x:eligible.drop(x).median() for x in eligible.index}
        p['local']=(p.ecg-p.person.map(preds)).abs()
        p['excess']=p.absolute-p.baseline
        p['count10']=p.event_diff>=10
        person=p.groupby('person')[['absolute','signed','baseline','excess','count10','event_diff']].mean()
        item=dict(dataset=cohort,scenario=variant,people=g.person.nunique(),contributors=len(person),
                  minutes=len(g),ppg=int(g.accept_p.sum()),ecg=int(g.accept_r.sum()),pairs=len(p),
                  large=int(p.count10.sum()),better=int((person.excess<0).sum()))
        item['local']=p.groupby('person').local.mean().mean()
        item['beat_local']=int(((p.absolute-p.local).groupby(p.person).mean()<0).sum())
        def add(key,v):
            item[key],item[key+'_lo'],item[key+'_hi']=mean_ci(v)
        add('availability',g.groupby('person').paired.mean())
        for col in person:
            if cohort=='WRIST' and col in ('excess','baseline'):
                item[col]=person[col].mean()
            else:add(col,person[col])
        near=p[p.absolute<=.05]
        rates=near.groupby('person').count10.mean()
        item.update(near=len(near),discrepant=int(near.count10.sum()),near_people=len(rates),
                    affected=int((rates>0).sum()))
        add('conditional',rates)
        res.append(item)
        if variant=='main':
            for bound in (.02,.05,.1):
                group=p[p.absolute<=bound]
                for n in (5,10,20):
                    flag=group.event_diff>=n
                    freq=flag.groupby(group.person).mean()
                    avg,lo,hi=mean_ci(freq)
                    cut.append(dict(dataset=cohort,bound=bound,events=n,minutes=len(group),
                        hits=int(flag.sum()),contributors=len(freq),affected=int((freq>0).sum()),
                        balanced=avg,lo=lo,hi=hi))
    return res,cut


def common_minutes(df,cohort,alternate):
    a=df[(df.scenario=='main') & df.paired]
    b=df[(df.scenario==alternate) & df.paired]
    both=a.merge(b,on=['person','minute'],validate='1:1',suffixes=('_a','_b'))
    item=dict(dataset=cohort,variant=alternate,minutes=len(both),people=both.person.nunique())
    for tag in ('a','b'):
        both['err_'+tag]=(both['ppg_'+tag]-both['ecg_'+tag]).abs()
    for col in ('err','event_diff'):
        d=both.groupby('person')[[col+'_a',col+'_b']].mean()
        item[col+'_main'],item[col+'_alternate']=d.mean()
        item[col+'_delta'],item[col+'_lo'],item[col+'_hi']=mean_ci(d[col+'_a']-d[col+'_b'])
    return item


def run(archives,out,wrist=None):
    out.mkdir(parents=True,exist_ok=True)
    results=[]; sensitivity=[]; constant=None; trace=[]; common=[]
    for cohort in COHORTS:
        print('Processing',cohort,flush=True)
        rows=[]
        for record in read_data(cohort, wrist if cohort=='WRIST' and wrist else archives/INPUTS[cohort]['file']):
            rows.extend(evaluate(cohort,record,trace))
            del record
        df=pd.DataFrame(rows)
        base=df[df.scenario=='main']
        if cohort=='WRIST':
            constant=base[base.accept_r].groupby('person').ecg.median().median()
            print('Fixed WRIST prediction',constant,flush=True)
        summary,cuts=summaries(cohort,df,constant)
        if cohort=='WRIST':
            a=summary[0]
            assert (a['minutes'],a['pairs'],a['near'],a['discrepant'])==(101,92,88,58)
            assert abs(a['absolute']-.015495202955871116)<1e-12
        if cohort!='WRIST':
            for alt in {'IEEE':['gqrs','channel_2'],'MIMIC':['gqrs'],'CapnoBase':['marked_ppg','auto_ecg']}[cohort]:
                common.append(common_minutes(df,cohort,alt))
        results+=summary
        sensitivity+=cuts
        print(pd.DataFrame(summary)[['scenario','people','contributors','minutes','pairs','near','discrepant',
               'absolute','baseline','excess','conditional']].round(4).to_string(index=False),flush=True)
        # No signal, participant key or individual timestamp is retained in the summaries.
        del rows, df, base
    pd.DataFrame(common).to_csv(out/'external_common.csv',index=False)
    pd.DataFrame(trace).groupby('scenario').agg(records=('observed','size'),
          total=('total','sum'),observed=('observed','sum'),mae=('hr_mae','mean'),
          mean_median_error=('hr_median','mean')).to_csv(out/'external_rate_check.csv')
    table=pd.DataFrame(results)
    table['fixed_prediction']=np.where(table.dataset.eq('WRIST'),np.nan,constant)
    table.to_csv(out/'external_groups.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'external_thresholds.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--wrist',type=Path)
    args=parser.parse_args()
    run(args.archives,args.out,args.wrist)
