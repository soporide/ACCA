"""Fit the sensor-only timing readout and evaluate template-held-out, equal-budget timing."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

ENVS=('AV0','AV1','AV2','AV3')
CONDS=('precursor','independent_cue','abrupt')
CLOCKS=('fixed','irregular','adaptive')
POLICIES=('scheduled','reactive','telemetry','raw_acca','acca_head')
DT=.01; RHO=.5; HORIZON=150; LEASE=25
BINS=np.arange(HORIZON)
DISCOUNT=(np.exp(-RHO*DT*BINS)-np.exp(-RHO*DT*(BINS+1)))/RHO
QGRID=np.unique(np.r_[np.linspace(0,1,41),.85,.91,.93,.96,.97,.98,.99])
DIMS=('c1','c2','c3','weight_iqr')

def save(file,obj):
    file.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(root,allowed):
    views={}
    for group in ENVS:
        with gzip.open(root.parent/'data'/(group+'.csv.gz'), 'rt', newline='') as f:
            for row in csv.DictReader(f):
                if row['split'] not in allowed:continue
                k=(row['group'],row['template'],int(row['rep']),row['condition'])
                if k not in views:views[k]={'split':row['split'],'onset':int(row['onset_tick']),'duration':int(row['duration_ticks']),'records':[]}
                views[k]['records'].append(row)
    for w in views.values():
        rec=w.pop('records')
        x=np.asarray([[float(r[m] if m in r else r['delta_'+m]) for m in DIMS] for r in rec])
        w['x']=x-x[0];w['raw_acca']=np.abs(w['x'][:,:3]).mean(axis=1)
        n=np.array([int(r['link_count']) for r in rec]);db=np.array([float(r['mean_rssi']) for r in rec])
        w['telemetry']=(np.clip(1.-n/n[0],0,1)+np.clip((db[0]-db)/20.,0,1))/2
        w['counts']=n;w['db']=db;w['ticks']=np.array([int(r['tick']) for r in rec])
        w['idx']={c:np.flatnonzero([r[c]=='1' for r in rec]) for c in CLOCKS}
    return views

def true_labels(w,times):
    t=times+1
    d=np.maximum(0,np.minimum(t+LEASE,w['onset']+w['duration'])-np.maximum(t,w['onset']))
    return d/LEASE

def prepare_score(w,model):
    x=(w['x']-model['mean'])/model['sd']
    w['acca_head']=x@np.asarray(model['beta'])+model['intercept']

def select_tick(w,c,method,cut):
    ix=w['idx'][c];times=w['ticks'][ix]
    if method=='scheduled':take=times>=cut
    elif method=='reactive':take=w['counts'][ix]==0
    else:take=w[method][ix]>=cut
    js=np.flatnonzero(take)
    return int(times[js[0]]) if len(js) else int(times[-1])

def outcome(w,decision):
    grant=(BINS>=decision+1)&(BINS<decision+1+LEASE)
    down=(BINS>=w['onset'])&(BINS<w['onset']+w['duration']) if w['onset']>=0 else np.zeros(HORIZON,bool)
    assert int(grant.sum())==LEASE
    empty=down&~grant
    return int(10*empty.sum()),float(DISCOUNT[~empty].sum()),int((decision+1)<=w['onset']<(decision+1+LEASE))

def fit(root):
    train=load(root,{'train'});val=load(root,{'validation'})
    x=np.concatenate([w['x'] for w in train.values()])
    y=np.concatenate([true_labels(w,w['ticks']) for w in train.values()])
    mean=x.mean(axis=0);sd=x.std(axis=0);sd=np.where(sd<1e-9,1,sd)
    z=(x-mean)/sd; reg=.01
    beta=np.linalg.solve(z.T@z+reg*len(y)*np.eye(z.shape[1]),z.T@(y-y.mean()))
    model={'mean':mean.tolist(),'sd':sd.tolist(),'beta':beta.tolist(),'intercept':float(y.mean()),'ridge_penalty':reg}
    for w in [*train.values(),*val.values()]:prepare_score(w,model)
    cutoffs={}
    for m in ('scheduled','telemetry','raw_acca','acca_head'):
        if m=='scheduled':grid=np.arange(0,121,5)
        else:
            scores=np.concatenate([w[m] for w in train.values()])
            grid=np.unique(np.r_[np.quantile(scores,QGRID),np.nextafter(scores.max(),np.inf)])
        best=None
        for cutoff in grid:
            # Only validation data choose time/threshold. Maximize correctly timed operating
            # milliseconds; resource cost is identical at every legal decision.
            total=0
            for key,w in val.items():
                for c in CLOCKS:
                    d=select_tick(w,c,m,cutoff)
                    total+=max(0,min(d+26,w['onset']+w['duration'])-max(d+1,w['onset']))
            candidate=(-total,float(cutoff))
            if best is None or candidate<best:best=candidate
        cutoffs[m]=best[1]
    model.update(cutoffs=cutoffs,training_templates=sorted({k[1] for k in train}),validation_templates=sorted({k[1] for k in val}),
        features=list(DIMS),target='Fraction of next 25 physical time bins with no primary links, starting one 10 ms tick after the issue time.',
        analysis_sha256=hashfile(root.parent/'analysis'/'score_timing.py'),feature_rows=len(y))
    save(root/'frozen_fit.json',model)

def bootstrap(values):
    # Paired window differences, stratified by AV; templates, not repeated windows, resampled.
    rng=np.random.default_rng(79366)
    groups=defaultdict(lambda:defaultdict(list))
    for group,template,v in values:groups[group][template].append(v)
    draws=[]
    for g in sorted(groups):
        a=np.array([np.mean(v) for k,v in sorted(groups[g].items())])
        draws.append(rng.choice(a,(10000,len(a)),replace=True).mean(1))
    dd=np.mean(draws,axis=0)
    return {'ms_saved':float(np.mean([v for _,_,v in values])),'ci95':np.quantile(dd,[.025,.975]).tolist()}

def cell(choices,cond,clock,group=None):
    xs=[(k,a) for k,a in choices.items() if k[3]==cond and k[4]==clock and (group is None or k[0]==group)]
    p={}
    for m in POLICIES:
        y=np.array([a[m][1:] for _,a in xs],float)
        p[m]={'down_ms':float(y[:,0].mean()),'discounted_return':float(y[:,1].mean()),'onset_covered':int(y[:,2].sum()),'grants':len(xs)}
    diffs={m:bootstrap([(k[0],k[1],a[m][1]-a['acca_head'][1]) for k,a in xs]) for m in POLICIES if m!='acca_head'}
    return {'condition':cond,'clock':clock,'n':len(xs),'events':sum(a['has_event'] for _,a in xs),'policies':p,'differences':diffs,
            'no_standby_ms':float(np.mean([a['duration']*10 for _,a in xs]))}

def score(root):
    model=json.loads((root/'frozen_fit.json').read_bytes());assert model['analysis_sha256']==hashfile(root.parent/'analysis'/'score_timing.py')
    all_views=load(root,{'train','validation','test'})
    test={k:w for k,w in all_views.items() if w['split']=='test'}
    test_ids={k[1] for k in test}
    assert len(test_ids)==24 and not test_ids.intersection(model['training_templates']+model['validation_templates'])
    with (root/'windows.csv').open('w',newline='') as fw,(root/'schedule.csv').open('w',newline='') as fs:
        wa,sa=csv.writer(fw),csv.writer(fs)
        wa.writerow(['group','template','rep','split','condition','onset_tick','duration_ticks'])
        sa.writerow(['group','template','rep','condition','clock','tick'])
        for k,w in all_views.items():
            wa.writerow([*k[:3],w['split'],k[3],w['onset'],w['duration']])
            for c,idx in w['idx'].items():
                for t in w['ticks'][idx]:sa.writerow([*k,c,t])
    choices={};example=None
    with (root/'choices.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['group','template','rep','split','condition','clock','policy','decision','grant_start','grant_end','down_ms','discounted_return','onset_covered'])
        for k,w in sorted(test.items()):
            prepare_score(w,model)
            for c in CLOCKS:
                rec={'has_event':int(w['onset']>=0),'duration':w['duration']}
                for m in POLICIES:
                    d=select_tick(w,c,m,model['cutoffs'].get(m))
                    vals=outcome(w,d)
                    wr.writerow([*k[:3],'test',k[3],c,m,d,d+1,d+26,*vals])
                    rec[m]=(d,*vals)
                choices[(*k,c)]=rec
                if example is None and k[3]=='precursor' and c=='irregular' and w['onset']>=0:
                    idx=w['idx'][c]
                    example={'group':k[0],'template':k[1],'rep':k[2],'onset_tick':w['onset'],'duration_ticks':w['duration'],
                        'clock_ticks':w['ticks'][idx].tolist(),'decisions':{m:rec[m][0] for m in POLICIES},
                        'telemetry_relative':[[int(w['ticks'][i]),float(w['counts'][i]/w['counts'][0]),float(w['db'][i])] for i in idx]}
    cells=[cell(choices,cond,c) for cond in CONDS for c in CLOCKS]
    by=[dict(env=g,**cell(choices,'precursor','irregular',g)) for g in ENVS]
    res={'analysis_sha256':hashfile(root.parent/'analysis'/'score_timing.py'),'fit_sha256':hashfile(root/'frozen_fit.json'),
        'checkpoint_sha256':'af315da7290bcb1b76e53181e4d17a9059455a079fd58f2dd763a8da00a23c3e','encoder_sha256':'808b4a87424a344bb387c6068fe2e2db1475e156d0c1bc9a2edb4029bec89a00',
        'cells':cells,'by_group':by,'example':example,'test_templates':sorted(test_ids),'cutoffs':model['cutoffs'],'validation':{}}
    save(root/'results.json',res)
    for a in cells:print(a['condition'],a['clock'],{m:round(v['down_ms'],2) for m,v in a['policies'].items()},a['differences']['telemetry'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('fit','score'));p.add_argument('root',type=Path);opts=p.parse_args()
    (fit if opts.mode=='fit' else score)(opts.root)
