"""Fit standby timing heads on active ACCA nodes and evaluate the historical controls."""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

GROUPS = ('AV0', 'AV1', 'AV2', 'AV3')
CONDITIONS = ('linked', 'independent')
EMBEDDING_METHODS = ('full_embedding', 'self_embedding')
BASELINE_NAMES = {'full':'actor_summary', 'sensor':'sensor', 'edge_turnover':'edge_turnover'}
BASELINES = ('self_embedding', 'sensor', 'edge_turnover', 'actor_summary', 'any_turnover')
METHODS = ('full_embedding', *BASELINES)
BOOTSTRAPS = 10000


def window_scores(x, mask, weights, bias):
    node_scores = torch.matmul(x, weights)
    ordered = torch.sort(node_scores.masked_fill(~mask, -torch.inf), dim=1, descending=True, stable=True).values[:,:4]
    n = mask.sum(dim=1).clamp(max=4)
    if torch.any(n == 0):
        raise ValueError('Standby windows must contain at least one active sensor.')
    return torch.where(torch.isfinite(ordered), ordered, 0.0).sum(dim=1) / n + bias


def train_reader(raw, active, early):
    x = torch.from_numpy(raw)
    mask = torch.from_numpy(active)
    rms = torch.sqrt(torch.mean(x[mask].square(), dim=0))
    scale = torch.where(rms < 1e-8, 1., rms)
    x = x / scale
    w = torch.full((x.shape[-1],), 0.01, dtype=x.dtype, requires_grad=True)
    b = torch.zeros((), dtype=x.dtype, requires_grad=True)
    y = torch.tensor(early, dtype=x.dtype)
    opt = torch.optim.Adam([w,b], lr=0.02)
    for _ in range(400):
        opt.zero_grad()
        score = window_scores(x, mask, w, b)
        loss = F.binary_cross_entropy_with_logits(score,y) + 0.01 * w.square().mean()
        loss.backward()
        opt.step()
    return {'rms_scale':scale.tolist(), 'weight':w.detach().tolist(), 'bias':b.item(), 'steps':400}


def evaluate(raw, active, fit):
    # Use the same arithmetic to set validation cutoffs and to replay decisions.
    with torch.no_grad():
        x = torch.from_numpy(raw) / torch.tensor(fit['rms_scale'],dtype=torch.float64)
        w = torch.tensor(fit['weight'],dtype=torch.float64)
        scores = window_scores(x, torch.from_numpy(active), w, fit['bias'])
    return scores.numpy()


def make_row(d, condition, method, p, t, assigned_slot, score, threshold, decision):
    issue = int(d['issue_slots_ms'][p,int(decision)])
    onset = int(d['onset_slots_ms'][p,int(assigned_slot)])
    length = int(d['duration_ms'][p])
    covered = max(0,min(issue+260,onset+length)-max(issue+10,onset))
    return dict(condition=condition,av=str(d['av'][p]),pair=int(p),twin=int(t),template=str(d['template'][p]),
                rep=int(d['rep'][p]),onset_slot=int(assigned_slot),onset_ms=onset,duration_ms=length,method=method,
                score=float(score),decision_threshold=float(threshold),issue_ms=issue,grant_start_ms=issue+10,
                grant_end_ms=issue+260,down_ms=length-covered,correct=int(int(decision)==int(assigned_slot)))


def copy_baselines(previous):
    rows = []
    with (previous/'results/choices.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if row['method'] not in BASELINE_NAMES:
                continue
            row['method'] = BASELINE_NAMES[row['method']]
            for key in ('pair','twin','rep','onset_slot','onset_ms','duration_ms','issue_ms','grant_start_ms','grant_end_ms','down_ms','correct'):
                row[key] = int(row[key])
            for key in ('score','decision_threshold'):
                row[key] = float(row[key])
            rows.append(row)
    return rows


def fit_and_score(d, e, graph, previous, prior):
    rows = copy_baselines(previous)
    fits = {}
    diff = {m:np.abs(e[s][:,:,1].astype(np.float64)-e[s][:,:,0]) for m,s in zip(EMBEDDING_METHODS,('full','no_neighbor'))}
    for condition in CONDITIONS:
        pp, kk, onset, assigned = prior.scenario_rows(d,condition)
        for av in GROUPS:
            in_av = d['av'][pp] == av
            tr,va,te = [np.flatnonzero(in_av & (d['split'][pp] == z)) for z in ('train','validation','test')]
            for name in EMBEDDING_METHODS:
                active = e['alive'][pp]
                x = diff[name][pp,kk]
                fit = train_reader(x[tr],active[tr],assigned[tr]==0)
                # Explicitly calibrate before evaluating any test decision.
                vs = evaluate(x[va],active[va],fit)
                costs = [prior.downtime(d['issue_slots_ms'][pp[va],j],onset[va],d['duration_ms'][pp[va]]) for j in (0,1)]
                cutoff = prior.choose_cutoff(vs,*costs,0.0)
                fit['cutoff'] = cutoff
                fits[f'{condition}/{av}/{name}'] = fit
                for j,value in zip(te,evaluate(x[te],active[te],fit)):
                    rows.append(make_row(d,condition,name,pp[j],kk[j],assigned[j],value,cutoff,value<cutoff))
            for j in te:
                p,k = pp[j],kk[j]
                churn = graph[p,k,e['decision_tick'][p,k]]
                rows.append(make_row(d,condition,'any_turnover',p,k,assigned[j],churn,1.,churn<1))
    return rows,fits,diff


def summarize(rows):
    groups={g:sorted({r['template'] for r in rows if r['av']==g}) for g in GROUPS}
    rng=np.random.default_rng(293171)
    bootstrap={g:rng.integers(0,len(ids),(BOOTSTRAPS,len(ids))) for g,ids in groups.items()}
    cells=[]
    for condition in CONDITIONS:
        for av in ('all',*GROUPS):
            selected=[r for r in rows if r['condition']==condition and (av=='all' or r['av']==av)]
            metrics,samples={},{}
            for m in METHODS:
                method=[r for r in selected if r['method']==m]
                n=len(method); correct=sum(r['correct'] for r in method)
                metrics[m]=dict(down_ms=float(np.mean([r['down_ms'] for r in method])),correct=correct,total=n,accuracy=correct/n)
                clusters=[]
                for g,templates in groups.items():
                    if av!='all' and av!=g: continue
                    vals=np.array([np.mean([r['down_ms'] for r in method if r['av']==g and r['template']==t]) for t in templates])
                    clusters.append(vals[bootstrap[g]])
                samples[m]=np.concatenate(clusters,axis=1).mean(axis=1)
            savings={}
            for m in BASELINES:
                low,high=np.percentile(samples[m]-samples['full_embedding'],[2.5,97.5])
                savings[m]=dict(estimate=metrics[m]['down_ms']-metrics['full_embedding']['down_ms'],lo=float(low),hi=float(high))
            cells.append(dict(condition=condition,av=av,n_pairs=len({r['pair'] for r in selected}),
                              n_cases=metrics['full_embedding']['total'],methods=metrics,savings=savings))
    return cells


def example(d,e,delta,rows,fits):
    p=int(np.flatnonzero(d['split']=='test')[0]); av=str(d['av'][p]); mask=e['alive'][p]
    active=np.flatnonzero(mask)
    model=fits[f'linked/{av}/full_embedding']
    twins=[]
    for k in (0,1):
        by_method={r['method']:r for r in rows if r['condition']=='linked' and r['pair']==p and r['twin']==k}
        full=delta['full_embedding'][p,k,mask]
        node_score=full/np.array(model['rms_scale']) @ np.array(model['weight'])
        order=np.argsort(-node_score,kind='stable')[:4]
        twins.append(dict(twin=k,onset_ms=by_method['sensor']['onset_ms'],duration_ms=int(d['duration_ms'][p]),
               issue_ms={m:r['issue_ms'] for m,r in by_method.items()},full_delta_l2=np.linalg.norm(full,axis=1).tolist(),
               self_delta_l2=np.linalg.norm(delta['self_embedding'][p,k,mask],axis=1).tolist(),node_scores=node_score.tolist(),
               top_slots=active[order].tolist(),score=by_method['full_embedding']['score'],threshold=model['cutoff']))
    return dict(pair=p,av=av,rep=int(d['rep'][p]),template=str(d['template'][p]),active_slots=active.tolist(),
                issue_slots_ms=d['issue_slots_ms'][p].tolist(),twins=twins)


def run(previous, embed_file, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0,str(previous/'analysis'))
    import score_standby as prior
    with np.load(previous/'data/obs.npz',allow_pickle=False) as z:
        d=dict(z)
    with np.load(embed_file,allow_pickle=False) as z:
        e=dict(z)
    assert np.array_equal(e['times_ms'],np.repeat(d['issue_slots_ms'][:,0,None],2,axis=1))
    graph=np.load(previous/'data/observed_edge_turnover.npy',allow_pickle=False)
    rows,fits,delta=fit_and_score(d,e,graph,previous,prior)
    assert len(rows)==3456
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'choices.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (out/'fits.json').write_text(json.dumps(fits,indent=2,allow_nan=False)+'\n')
    summary={'cells':summarize(rows),'example':example(d,e,delta,rows,fits)}
    (out/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('Evaluated',len(rows),'timing decisions in 10 cells.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--previous',type=Path,required=True)
    cli.add_argument('--embeddings',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    a=cli.parse_args();run(a.previous,a.embeddings,a.out)
