"""Fit protective standby reservations with paired, blinded sensor histories."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

METHODS = ('sensor', 'full', 'ablated', 'raw_change', 'edge_turnover')
GROUPS = ('AV0', 'AV1', 'AV2', 'AV3')
CONDITIONS = ('linked', 'independent')
BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 293171


def paired_features(sensor, actor, times, first_issue):
    """Only the history known by the decision at the first pulse is available."""
    rows = []
    for p, t in enumerate(first_issue):
        end = int(np.flatnonzero(times[p] == t).item())
        pair = []
        for twin in range(2):
            history = sensor[p, twin, :end+1]
            parts = [np.array([t]), history[-1], history[-2], history[0],
                     history.mean(axis=0), history.min(axis=0), history.max(axis=0)]
            if actor is not None:
                readouts = actor[p, twin, :end+1]
                for reference in (readouts[0], readouts[-2]):
                    delta = readouts[-1] - reference
                    parts.extend((delta, np.abs(delta)))
            pair.append(np.concatenate(parts))
        rows.append(pair)
    return np.asarray(rows)


def first_change(tape, times, first_issue):
    values = []
    for pair, t in enumerate(first_issue):
        tick = int(np.flatnonzero(times[pair] == t).item())
        values.append(np.abs(tape[pair, :, tick, :3] - tape[pair, :, 0, :3]).mean(axis=1))
    return np.array(values)


def scenario_rows(d, condition):
    """Read pair, twin, onset time and assigned slot from the stored outcomes."""
    return d[condition + '_outcomes'].T


def downtime(issue_time, onset, duration):
    overlap = np.maximum(0, np.minimum(issue_time + 260, onset + duration) -
                         np.maximum(issue_time + 10, onset))
    return duration - overlap


def train_ridge(x, target):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    norm = (x - mean) / scale
    center = target.mean()
    coefs = np.linalg.solve(norm.T @ norm + np.eye(x.shape[1]), norm.T @ (target - center))
    return dict(mean=mean.tolist(), scale=scale.tolist(), coefficients=coefs.tolist(), intercept=float(center))


def predict(x, fit):
    return (x - fit['mean']) / fit['scale'] @ fit['coefficients'] + fit['intercept']


def choose_cutoff(score, early_cost, late_cost, anchor):
    unique = np.unique(score)
    candidates = np.unique(np.r_[np.nextafter(unique[0], -np.inf), (unique[:-1] + unique[1:]) / 2,
                                 np.nextafter(unique[-1], np.inf), anchor, unique])
    return float(min(candidates, key=lambda b:(np.where(score >= b, early_cost, late_cost).sum(),abs(b-anchor),b)))


def encode(d, graph):
    slots = d['issue_slots_ms'][:,0]
    times = d['times_ms']
    values = {key: paired_features(d['sensor'], arr, times, slots) for key, arr in
              [('sensor', None), ('full', d['full']), ('ablated', d['no_neighbor'])]}
    values['raw_change'] = first_change(d['full'], times, slots)
    values['edge_turnover'] = np.vstack([graph[p,:,np.flatnonzero(times[p] == t).item()] for p,t in enumerate(slots)])
    return values


def score(d, graph):
    features = encode(d, graph)
    decisions, fits = [], {}
    for condition in CONDITIONS:
        p, twin, onset, assignment = scenario_rows(d, condition)
        duration = d['duration_ms'][p]
        early_cost = downtime(d['issue_slots_ms'][p,0], onset, duration)
        late_cost = downtime(d['issue_slots_ms'][p,1], onset, duration)
        target = (early_cost < late_cost).astype(float)
        for av in GROUPS:
            folds = {s:(d['av'][p] == av) & (d['split'][p] == s) for s in ('train','validation','test')}
            for method in METHODS:
                x = features[method][p, twin]
                if method in METHODS[:3]:
                    fit = train_ridge(x[folds['train']], target[folds['train']])
                    val_score = predict(x, fit)
                    anchor = 0.5
                else:
                    fit = {}
                    val_score = x
                    anchor = 0.0
                v = folds['validation']
                cut = choose_cutoff(val_score[v], early_cost[v], late_cost[v], anchor)
                fits[f'{condition}/{av}/{method}'] = {**fit,'validation_cutoff':cut}
                chosen_early = val_score >= cut
                for j in np.flatnonzero(folds['test']):
                    pair, which = p[j], twin[j]
                    issue = d['issue_slots_ms'][pair, int(not chosen_early[j])]
                    decisions.append(dict(condition=condition,av=av,pair=int(pair),twin=int(which),
                         template=str(d['template'][pair]),rep=int(d['rep'][pair]),onset_slot=int(assignment[j]),
                         onset_ms=int(onset[j]),duration_ms=int(duration[j]),method=method,score=float(val_score[j]),
                         decision_threshold=cut,issue_ms=int(issue),grant_start_ms=int(issue+10),
                         grant_end_ms=int(issue+260),down_ms=int(early_cost[j] if chosen_early[j] else late_cost[j]),
                         correct=int(chosen_early[j] == target[j])))
    return decisions, fits


def summarize(rows):
    cells = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = {av:sorted({r['template'] for r in rows if r['av']==av}) for av in GROUPS}
    draws = {av:rng.integers(0,len(ts),(BOOTSTRAPS,len(ts))) for av,ts in groups.items()}
    for condition in CONDITIONS:
        for av in ('all', *GROUPS):
            part = [r for r in rows if r['condition']==condition and (av=='all' or r['av']==av)]
            metrics, bootstrap = {}, {}
            for method in METHODS:
                arm = [r for r in part if r['method']==method]
                loss = np.array([r['down_ms'] for r in arm])
                hits = sum(r['correct'] for r in arm)
                metrics[method] = dict(down_ms=float(loss.mean()),correct=hits,total=len(arm),accuracy=hits/len(arm))
                draws_by_group = []
                for g,templates in groups.items():
                    if av not in ('all',g):continue
                    means = np.array([np.mean([r['down_ms'] for r in arm if r['av']==g and r['template']==t]) for t in templates])
                    draws_by_group.append(means[draws[g]])
                bootstrap[method] = np.concatenate(draws_by_group,axis=1).mean(axis=1)
            savings={}
            for comp in ('sensor','ablated','raw_change','edge_turnover'):
                delta=bootstrap[comp]-bootstrap['full']
                lo,hi=np.percentile(delta,[2.5,97.5])
                savings[comp]=dict(estimate=metrics[comp]['down_ms']-metrics['full']['down_ms'],lo=float(lo),hi=float(hi))
            cells.append(dict(condition=condition,av=av,n_pairs=len({r['pair'] for r in part}),
                              n_cases=metrics['full']['total'],methods=metrics,savings=savings))
    return cells


def make_example(d, graph, rows):
    p=int(np.flatnonzero(d['split']=='test')[0])
    twins=[]
    for k in (0,1):
        selected={r['method']:r for r in rows if r['pair']==p and r['twin']==k and r['condition']=='linked'}
        twins.append(dict(twin=k,onset_ms=selected['full']['onset_ms'],duration_ms=int(d['duration_ms'][p]),
                          issue_ms={m:selected[m]['issue_ms'] for m in METHODS},
                          down_ms={m:selected[m]['down_ms'] for m in METHODS},
                          turnover=graph[p,k].tolist(),mean_rssi=d['sensor'][p,k,:,2].tolist(),
                          actor_change=np.abs(d['full'][p,k,:,:3]-d['full'][p,k,0,:3]).mean(axis=1).tolist()))
    return dict(pair=p,av=str(d['av'][p]),template=str(d['template'][p]),rep=int(d['rep'][p]),
                times_ms=d['times_ms'][p].tolist(),issue_slots_ms=d['issue_slots_ms'][p].tolist(),twins=twins)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.data/'obs.npz',allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    graph=np.load(args.data/'observed_edge_turnover.npy',allow_pickle=False)
    rows,fits=score(d,graph)
    with (args.out/'choices.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (args.out/'calibration.json').write_text(json.dumps(fits,indent=2,allow_nan=False))
    result=dict(cells=summarize(rows),example=make_example(d,graph,rows),)
    (args.out/'neighbor_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('Scored',len(rows),'held-out decisions.')

if __name__=='__main__': main()
