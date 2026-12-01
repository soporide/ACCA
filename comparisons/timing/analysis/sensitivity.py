"""Additional timing contrasts and a post-hoc condition-informed validation calibration."""
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from score_timing import CLOCKS,CONDS,POLICIES,ENVS,QGRID,load,prepare_score,select_tick,outcome,bootstrap,save

def compare(xs,target):
    p={m:[(k[0],k[1],rec[m][1]-rec[target][1]) for k,rec in xs] for m in POLICIES if m!=target}
    return {m:bootstrap(v) for m,v in p.items()}

def run(root):
    results=json.loads((root/'results.json').read_bytes())
    model=json.loads((root/'frozen_fit.json').read_bytes())
    # The main experiment is frozen. This secondary calibration uses known condition labels
    # only to choose among validation policies; no held-out outcome is used to set a cutoff.
    train=load(root,{'train'});val=load(root,{'validation'});test=load(root,{'test'})
    for w in [*train.values(),*val.values(),*test.values()]:prepare_score(w,model)
    bycond={}
    for cond in CONDS:
        settings={}
        for m in POLICIES:
            if m=='reactive':continue
            if m=='scheduled':grid=np.arange(0,121,5)
            else:
                z=np.concatenate([w[m] for k,w in train.items() if k[3]==cond])
                grid=np.unique(np.r_[np.quantile(z,QGRID),np.nextafter(z.max(),np.inf)])
            best=None
            for cut in grid:
                covered=0
                for k,w in val.items():
                    if k[3]!=cond:continue
                    for c in CLOCKS:
                        d=select_tick(w,c,m,cut)
                        covered+=max(0,min(d+26,w['onset']+w['duration'])-max(d+1,w['onset']))
                choice=(-covered,float(cut))
                if best is None or choice<best:best=choice
            settings[m]=best[1]
        bycond[cond]=settings
    save(root/'condition_cutoffs.json',bycond)
    normal={};specific={};status=[];keylist=[];examples={}
    with (root/'condition_choices.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['group','template','rep','condition','clock','policy','decision','grant_start','grant_end','down_ms','discounted_return','onset_covered'])
        for k,w in sorted(test.items()):
            for clock in CLOCKS:
                shared={};local={}
                for m in POLICIES:
                    d=select_tick(w,clock,m,model['cutoffs'].get(m))
                    shared[m]=(d,*outcome(w,d))
                    q=select_tick(w,clock,m,bycond[k[3]].get(m));o=outcome(w,q)
                    local[m]=(q,*o);wr.writerow([*k,clock,m,q,q+1,q+26,*o])
                    t=np.arange(150)
                    primary=~((t>=w['onset'])&(t<w['onset']+w['duration'])) if w['onset']>=0 else np.ones(150,bool)
                    issued=(t>=d+1)&(t<d+26);service=primary|issued
                    assert (150-int(service.sum()))*10==shared[m][1]
                    status.append(np.packbits(np.stack([primary,issued,service]),axis=-1,bitorder='little'))
                    keylist.append([*k,clock,m])
                normal[(*k,clock)]=shared;specific[(*k,clock)]=local
    np.savez_compressed(root/'heldout_service_timelines.npz',bits=np.stack(status))
    with (root/'timeline_keys.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['group','template','rep','condition','clock','policy']);w.writerows(keylist)
    def tab(cond,c,group=None):
        xs=[(k,v) for k,v in normal.items() if k[3]==cond and k[4]==c and (group is None or group==k[0])]
        return compare(xs,'raw_acca')
    for cell in results['cells']:cell['raw_differences']=tab(cell['condition'],cell['clock'])
    for cell in results['by_group']:cell['raw_differences']=tab('precursor','irregular',cell['env'])
    extra=[]
    for cond in CONDS:
        xs=[(k,v) for k,v in specific.items() if k[3]==cond and k[4]=='irregular']
        extra.append({'condition':cond,'clock':'irregular','n':len(xs),'policies':{m:{'down_ms':float(np.mean([v[m][1] for k,v in xs])),'onset_covered':int(sum(v[m][3] for k,v in xs))} for m in POLICIES},
                      'raw_differences':compare(xs,'raw_acca'),'differences':compare(xs,'acca_head')})
    # Additional illustration only, explicitly selected from held-out data rather than
    # estimating performance. It pairs two cues on one physical outage and one clock.
    for k,w in sorted(test.items()):
        if k[3]!='precursor' or w['onset']<0:continue
        key=(*k[:3],'independent_cue')
        a=normal[(*k,'irregular')];b=normal[(*key,'irregular')]
        if a['raw_acca'][3] and b['raw_acca'][1]>b['telemetry'][1]:
            examples={'selection':'First held-out window in group/template/replicate order where the frozen-change trigger covered onset in the precursor condition and lost more service time than telemetry with an independent cue. This example is selected to illustrate both outcomes. All windows enter the aggregate estimates.','group':k[0],'template':k[1],'rep':k[2],'onset_tick':w['onset'],'duration_ticks':w['duration'],'clock_ticks':w['ticks'][w['idx']['irregular']].tolist(),
                'decisions':{cond:{m:rows[m][0] for m in POLICIES} for cond,rows in [('precursor',a),('independent_cue',b)]}}
            break
    results['condition_calibration']={'scope':'Post-hoc sensitivity. On validation templates only, choose separate timing thresholds per known cue condition, granting all five policies the same information about deployment conditions. The fitted head and holdout templates are unchanged. The pooled primary results remain the main analysis.','cells':extra}
    results['paired_illustration']=examples
    clock_effects = {
        'condition': 'precursor',
        'comparison': 'milliseconds saved per window vs the same timing rule on the fixed 50 ms schedule',
    }
    for method in ('raw_acca', 'acca_head'):
        clock_effects[method] = {}
        for clock in ('irregular', 'adaptive'):
            differences = [
                (group, template, normal[group, template, rep, condition, 'fixed'][method][1] - record[method][1])
                for (group, template, rep, condition, view), record in normal.items()
                if condition == 'precursor' and view == clock
            ]
            clock_effects[method][clock] = bootstrap(differences)
    results['clock_effects'] = clock_effects
    save(root/'results.json',results)
    print('primary',[(c['condition'],c['raw_differences']['telemetry']) for c in results['cells'] if c['clock']=='irregular'])
    print('posthoc',[(a['condition'],{k:round(v['down_ms'],2) for k,v in a['policies'].items()},a['raw_differences']['telemetry']) for a in extra])
    print(examples)
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
