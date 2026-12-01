"""Build a single-file results report with embedded figures and downloads."""
import base64
import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = {'full': 'ACCA embeddings', 'self': 'Self-only embeddings', 'sensor': 'Sensor rule', 'count': 'Link count'}
FORECASTS = {'persistence':'Last value','summary':'Summary regression','gcn':'ACCA observation GCN',
             'gcn_no_neighbors':'GCN without neighbors'}


def esc(value):
    return html.escape(str(value), quote=True)


def data_rows(path):
    with (ROOT/path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def embedded_file(location):
    path = ROOT / location
    media_types = {
        '.png': 'image/png', '.gif': 'image/gif', '.gz': 'application/gzip',
        '.csv': 'text/csv', '.json': 'application/json', '.md': 'text/markdown',
    }
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{media_types[path.suffix]};base64,{encoded}'


def link(location, label):
    filename = location.replace('/results/', '/').replace('/', '-')
    return f'<a download="{esc(filename)}" href="{embedded_file(location)}">{esc(label)}</a>'


def figure(path, caption):
    return f'<figure><img loading="lazy" src="{embedded_file(path)}" alt="{esc(caption)}"><figcaption>{esc(caption)}</figcaption></figure>'


def table(title, columns, rows):
    headings = ''.join(f'<th scope="col">{esc(v)}</th>' for v in columns)
    lines = []
    for row in rows:
        if len(row) != len(columns):
            raise ValueError('Unexpected column count in '+title)
        cells = ''.join(f'<td>{esc(v)}</td>' for v in row[1:])
        lines.append(f'<tr><th scope="row">{esc(row[0])}</th>{cells}</tr>')
    return (f'<div class="scroll" tabindex="0"><table><caption>{esc(title)}</caption>'
            f'<thead><tr>{headings}</tr></thead><tbody>{"".join(lines)}</tbody></table></div>')


def details(label, body):
    return f'<details><summary>{esc(label)}</summary><div class="inside">{body}</div></details>'


def links(items):
    return '<p class="links">'+' '.join(link(p, label) for p,label in items)+'</p>'


def interval(datum):
    return f"{datum['saved_ms']:+.2f} [{datum['lo']:+.2f}, {datum['hi']:+.2f}]"


def standby(metrics):
    base = 'standby/results/'
    figs = base+'figures/fresh_graph_'
    cells = metrics['cells']
    by_group = [c for c in cells if c['mode']=='refit']
    pool = next(c for c in by_group if c['av']=='all')
    def group_table(title, subset):
        return table(title, ['Group','Graphs','Pauses / windows',*METHODS.values()],
            [['All groups' if c['av']=='all' else c['av'],c['graphs'],f"{c['pauses']} / {c['windows']}",
              *[f"{c['methods'][m]['down_ms']:.2f}" for m in METHODS]] for c in subset])
    charts = figure(figs+'effects.png','Paired time savings of full ACCA embeddings. Intervals span the 2.5th and 97.5th bootstrap percentiles.')
    contrasts = table('Mean time saved by ACCA embeddings (ms/window, 95% CI)',
        ['Group','vs. link count','vs. sensor rule','vs. self-only embeddings'],
        [['All groups' if c['av']=='all' else c['av'],*[interval(c['savings'][m]) for m in ('count','sensor','self')]] for c in by_group])
    timing = table('Decisions on the test set', ['Rule','Correct reservations / pauses','Early reservations / windows'],
        [[label,f"{pool['methods'][k]['hits']} / {pool['pauses']}",f"{pool['methods'][k]['early_grants']} / {pool['windows']}"] for k,label in METHODS.items()])
    extra_rules = {'geographic_mix':'Cross-zone link change', 'full_initial':'ACCA embeddings relative to the initial scan',
                   'any_change':'Any link change'}
    diagnostics = table('Additional timing diagnostics', ['Rule', 'Mean uncovered ms/window', 'Correct reservations / pauses'],
        [[label, f"{pool['methods'][k]['down_ms']:.2f}", f"{pool['methods'][k]['hits']} / {pool['pauses']}"] for k,label in extra_rules.items()])
    return ('<h2>Standby timing on unseen graphs</h2><p>At the first reservation opportunity, each rule chooses an early or a late '
            '250 ms grant. The primary outcome is mean uncovered pause time per window, including windows with uninterrupted service. '
            'Lower values indicate better timing.</p>'
            +group_table('Refitted readers · mean uncovered time (ms/window)',by_group)
            +f"<p>Across {pool['windows']} test windows, ACCA embeddings saved {pool['savings']['count']['saved_ms']:.2f} ms per window "
            "against the link count. The pooled 95% intervals for all three contrasts include zero.</p>"
            +charts+contrasts+f"<p>The cross-zone link-change rule left {pool['methods']['geographic_mix']['down_ms']:.2f} ms per window uncovered. "
            "It was the strongest of the additional diagnostics.</p>"
            +details('Timing decisions, diagnostics and prior-reader transfer',timing+diagnostics+group_table('Prior readers · mean uncovered time (ms/window)',[c for c in cells if c['mode']=='transfer']))
            +details('Link changes and one held-out reservation',figure(figs+'cues.png','Link changes at the two types of appointment in the test set.')
            +figure(figs+'example.png','An AV0 window. Its first reservation opportunity was at 350 ms, its second at 900 ms, and its service pause lasted from 950 to 1,100 ms.'))
            +links([(base+'choices.csv','Test choices'),(base+'metrics.json','Metrics and intervals')]))


def forecast():
    parts = ['<h2>Link-loss forecasts</h2><p>The target is the fraction of currently present links missing at the next observation. '
             'Delays of zero, one and two observation steps share the same target. Each environment has equal weight in the overall MAE.</p>']
    for profile in ('pilot','smoke'):
        base = f'link_loss/results/{profile}/'
        rows = [r for r in data_rows(base+'metrics.csv') if r['condition']=='overall']
        def result_table(protocol, title):
            rows_by_key = {(r['model'],r['delay_steps']):r for r in rows if r['protocol']==protocol}
            lines = []
            for name,label in FORECASTS.items():
                values = [rows_by_key[name,str(d)] for d in range(3)]
                lines.append([label,*[f"{float(v['mae_pp']):.2f} [{float(v['mae_lo_pp']):.2f}, {float(v['mae_hi_pp']):.2f}]" for v in values]])
            return table(title,['Model','Delay 0','Delay 1','Delay 2'],lines)
        content = (result_table('held_out','Environment held out · MAE (percentage points, episode-level 95% CI)')
                   +details('Five-fold episode evaluation',result_table('cv','Cross-validation · MAE (percentage points, 95% CI)'))
                   +figure(base+'delay-mae.png','Forecast error by observation delay and evaluation protocol.')
                   +details('View a link-loss forecast replay',figure(base+'network.gif','Graph connectivity, the observed link-loss fraction and the GCN forecast.'))
                   +links([(base+'metrics.csv','All conditions and gains'),(base+'predictions.csv.gz','Predictions (CSV.GZ)'),(base+'verification.json','Verification')]))
        parts.append(('<h3>Pilot profile</h3>'+content) if profile=='pilot' else details('Smoke profile',content))
    return ''.join(parts)


GROUPS = [
    ('embeddings','Timing from node embeddings',
     'On 192 paired windows, full node embeddings covered every pause. The calibrated edge-count rule left 2.45 ms per window uncovered; the paired 95% interval for that difference reaches zero.',
     'results.json',[('embedding-intervals.png','Time saved by full embeddings on the paired windows.'),('embedding-pair.png','Node-level scores and embedding changes in a held-out pair.')]),
    ('neighbors','Timing from control and weight summaries',
     'On the same 96 held-out pairs, mean uncovered time was 80.9 ms with the ACCA readout summary and 80.2 ms with the sensor rule. The second condition tests timing-independent outcomes.',
     'neighbor_results.json',[('neighbor-intervals.png','Paired differences by environment.'),('neighbor-pair.png','Sensor readings, neighbor changes and reservation times in one pair.')]),
    ('timing','Timing across decision schedules',
     'On the irregular clock with a leading signal, the frozen readout-change trigger left 13.6 ms per window uncovered and the direct telemetry rule left 24.6 ms. Results vary with the signal and decision schedule.',
     'results.json',[('timing-coverage.png','Downtime and coverage at pause onset.'),('timing-conditions.png','Paired contrasts across decision schedules.'),('timing-example.png','Issue times in two signal conditions.')]),
    ('availability','Standby availability',
     'The endpoint is the presence of any service link. Both the fixed rule and the ACCA adapter can issue standby grants. The equal-budget comparison accounts for the differing request totals.',
     'summary.csv',[('availability.png','Fraction of endpoint observations with zero service links.'),('standby-coverage.gif','Available links with primary service, the fixed rule and ACCA standby, around one reference time in each environment.'),('availability-readouts.png','The three controls and active-node weight percentiles.')]),
    ('matched','AV1 and AV3 at matched times',
     'Across 160 episodes per group, the physical graph retained at least one link throughout. At matched times, 35 AV1 episodes and 21 AV3 episodes had a qualifying last-link loss at the radio-service layer.',
     'summary.csv',[('av1-service.gif','AV1 service links and awake nodes in loss and retention cases on the same clock.'),('av1-readouts.png','AV1 controls and node weights at matched service endpoints.'),('av3-service.gif','AV3 service links and awake nodes in loss and retention cases on the same clock.'),('av3-readouts.png','AV3 controls and node weights at matched service endpoints.')]),
    ('recorded','Recorded endpoints and checkpoint readouts',
     'The 4,800 intervals contain 40 transitions from a positive link count to zero, all in AV0 or AV2. The matched endpoint analysis compares separate episodes with the reported time gaps. The paired-input sensitivity tables compare alternative inputs to the same checkpoint. Its offline readouts do not establish a causal effect on connectivity.',
     'summary.csv',[('endpoint-pairs.gif','AV0 and AV2 loss and retention, with the time gap between endpoints.'),('endpoint-readouts.png','Checkpoint readouts and weights at recorded endpoints.'),('paired-controls.png','Sensitivity of the three control readouts to paired graph inputs.'),('paired-weights.png','Node-weight distributions on paired graph inputs.'),('output-movement.png','Checkpoint output change relative to each episode’s initial observation.'),('checkpoint-agreement.gif','Recorded connectivity and the offline checkpoint readout before and after an AV0 last-link transition.')])]


def comparison_table(key, result):
    path = f'comparisons/{key}/results/{result}'
    descriptive = {
        'recorded': ('Recorded intervals', ['Group','Episodes','Intervals','Eligible intervals','Positive to zero','Links retained']),
        'matched': ('Matched loss and retention', ['Group','Layer','Intervals','Qualifying losses','Episodes with loss','Matched pairs','Pairs with equal radio counts']),
        'availability': ('Service availability', ['Group','Standby rule','Endpoints','Zero-link endpoints','Episodes with zero links','Availability (%)'])}
    if key in descriptive:
        records = data_rows(path)
        rows = [list(r.values()) for r in records]
        if key=='availability':
            for row in rows:
                row[1]=row[1].replace('_',' ').capitalize()
                row[-1]=f'{float(row[-1]):.2f}'
        caption,columns=descriptive[key]
        return table(caption,columns,rows)
    cells=json.loads((ROOT/path).read_text())['cells']
    if key=='timing':
        cell=next(c for c in cells if c['clock']=='irregular' and c['condition']=='precursor')
        labels={'acca_head':'Trained ACCA head','raw_acca':'Frozen readout trigger','telemetry':'Direct telemetry',
                'scheduled':'Scheduled grant','reactive':'First observed outage'}
        return table('Leading signal on the irregular clock',['Rule','Mean downtime (ms/window)','Covered at onset / pauses'],
                     [[label,f"{cell['policies'][k]['down_ms']:.2f}",f"{cell['policies'][k]['onset_covered']} / {cell['events']}"] for k,label in labels.items()])
    labels=({'full_embedding':'Full embeddings','self_embedding':'Self-only','sensor':'Sensor','edge_turnover':'Link count',
             'actor_summary':'Control and weight summary','any_turnover':'Any turnover'} if key=='embeddings' else
            {'sensor':'Sensor','full':'Full readout','ablated':'Self-only','raw_change':'Control change','edge_turnover':'Link count'})
    return table('Linked timing condition · mean uncovered time (ms/window)', ['Group','Windows',*labels.values()],
                 [['All groups' if c['av']=='all' else c['av'],c['n_cases'],*[f"{c['methods'][k]['down_ms']:.2f}" for k in labels]]
                  for c in cells if c['condition']=='linked'])


def comparisons():
    tables = json.loads((ROOT/'report_data/comparison_tables.json').read_text())
    parts = ['<h2>Additional comparisons</h2>']
    for key,title,summary,result,images in GROUPS:
        entries = tables[key]
        content = '<p>'+esc(summary)+'</p>'
        content += comparison_table(key,result)
        if key=='recorded':
            content += ('<p>Checkpoint <code>acca_7.pt</code> returned a finite output for each of the 4,800 observations. '
                        'Mean absolute difference from the logged action was 0.3962 across stored components and 0.0140 '
                        'after aligning scales on the controls and active slots. No complete vectors matched. The identity '
                        'of the policy responsible for the logged actions is unspecified.</p>')
        content += details('Supplementary tables from the saved evaluation',''.join(table(e['title'],e['columns'],e['rows']) for e in entries))
        content += details('Figures and replays',''.join(figure('media/'+f,s) for f,s in images))
        content += links([(f'comparisons/{key}/results/{result}','Analysis results')])
        parts.append(details(title,content))
    return ''.join(parts)


def describe():
    windows = data_rows('standby/data/windows.csv')
    lines = []
    for split in ['train','validation','test']:
        subset=[r for r in windows if r['split']==split]
        nodes=[int(r['active_sensors']) for r in subset]
        lines.append([split.capitalize(),len({(r['av'],r['graph']) for r in subset}),len(subset),
                      f"{min(nodes)}–{max(nodes)}",sum(r['pause_slot']!='-1' for r in subset)])
    return ('<h2>Sample data</h2><p>The standby sample contains 25 scans per window, spaced 50 ms apart. '
            'Each active node has ten measurement channels. Links are undirected; service outcomes use milliseconds. '
            'All windows of a given graph stay in one split.</p>'
            +table('Standby sample by split',['Split','Graphs','Windows','Active sensors','Windows with a pause'],lines)
            +'<p>The pilot link-loss sample contains 80 episodes and 4,800 targets. The smoke sample contains 20 episodes and 160 targets. '
            'Link-loss errors and gains are reported in percentage points; standby differences are reported in milliseconds per window.</p>'
            +links([('standby/DATA.md','Standby fields and units'),('standby/data/windows.csv','Window index'),('README.md','Run the analyses')]))


STYLE = """
:root{color-scheme:light;--ink:#15383b;--muted:#506568;--line:#cddbd7;--teal:#086b62;--paper:#fcfbf7}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:var(--ink);font-family:system-ui,-apple-system,sans-serif;line-height:1.55;background:var(--paper)}
header{background:#143a3c;color:#f8fcf8;padding:clamp(32px,6vw,78px) max(5vw,calc((100vw - 1120px)/2))}
h1,h2{font-family:Georgia,serif;letter-spacing:-.035em;line-height:1.1}h1{font-size:clamp(2.5rem,6vw,5rem);font-weight:normal;margin:0 0 1rem}header p{font-size:1.13rem;max-width:64ch;margin:0;color:#dceae3}
nav,main,footer{max-width:1180px;margin:auto;padding-inline:clamp(16px,4vw,32px)}nav{display:flex;gap:1rem 2rem;flex-wrap:wrap;padding-block:15px;border-bottom:1px solid var(--line)}a{color:var(--teal);text-underline-offset:3px}nav a{font-weight:650;text-decoration:none}a:hover{text-decoration:underline}header a{display:inline-block;margin-top:1rem;color:#fff;font-weight:650}
section{padding:2.5rem 0;border-bottom:1px solid var(--line);scroll-margin-top:1rem}h2{font-size:clamp(1.9rem,4vw,3rem);font-weight:normal;margin:0 0 1rem}h3{font-size:1.28rem;margin:1.5rem 0 .25rem}p{max-width:83ch;margin:1rem 0}.scroll{overflow:auto;margin:1rem 0 1.5rem}table{border-collapse:collapse;width:100%;background:#fff;font-size:.91rem;font-variant-numeric:tabular-nums}caption{text-align:left;font-weight:bold;font-size:1rem;background:var(--paper);padding:.65rem 0}th,td{padding:.58rem .75rem;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}thead th{background:#e8f0ec;color:#294749;line-height:1.35;vertical-align:bottom}th:first-child{text-align:left}tbody th{font-weight:580}tbody tr:hover{background:#f3f7f3}
figure{margin:1.2rem 0;background:#fff;border:1px solid var(--line);border-radius:8px;overflow:hidden}img{max-width:100%;height:auto;display:block;margin:auto}figcaption{padding:.7rem 1rem;color:var(--muted);border-top:1px solid #e4ebe7;font-size:.9rem}details{border-top:1px solid var(--line);padding:.72rem 0}summary{cursor:pointer;font-weight:650;color:var(--teal)}summary:focus-visible,a:focus-visible,.scroll:focus-visible{outline:2px solid #a54c30;outline-offset:2px}.inside{margin:.8rem 0 .4rem;padding-left:clamp(7px,2vw,20px);border-left:2px solid #cfdfd7}.links{display:flex;flex-wrap:wrap;gap:.5rem 1.25rem;font-size:.92rem}footer{padding-block:1.4rem 2rem;color:var(--muted)}@media(max-width:600px){th,td{padding:.5rem;font-size:.82rem}}@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""

SAVE_REPORT = r"""
document.getElementById("save-report").addEventListener("click", function (event) {
    event.preventDefault();
    const report = new Blob(["<!doctype html>\n", document.documentElement.outerHTML], {type: "text/html;charset=utf-8"});
    const url = URL.createObjectURL(report);
    const download = document.createElement("a");
    download.href = url;
    download.download = "result.html";
    download.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
});
"""


def main():
    if any(not (ROOT/'media'/name).exists() for name in ('av1-service.gif','av3-service.gif','standby-coverage.gif')):
        from report_data.replays import main as render_replays
        render_replays()
    metrics=json.loads((ROOT/'standby/results/metrics.json').read_text())
    sections=[('standby','Standby timing',standby(metrics)),('forecasts','Link-loss forecasts',forecast()),
              ('comparisons','Additional comparisons',comparisons()),('sample','Sample data',describe())]
    nav=''.join(f'<a href="#{k}">{name}</a>' for k,name,_ in sections)
    body=''.join(f'<section id="{k}">{body}</section>' for k,_,body in sections)
    doc=(f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
         f'<title>ACCA experiment results</title><link rel="icon" href="data:,"><style>{STYLE}</style></head><body><header><h1>ACCA experiment results</h1>'
         '<p>Standby timing, link-loss forecasts and checkpoint behavior on the AV0–AV3 and link-loss samples.</p>'
         '<a id="save-report" href="" download="result.html">Save report offline</a></header>'
         f'<nav aria-label="Results sections">{nav}</nav><main>{body}</main><footer>Results apply to the included Sample data.</footer>'
         f'<script>{SAVE_REPORT}</script></body></html>\n')
    (ROOT/'result.html').write_text(doc,encoding='utf-8')
    print('Wrote result.html')


if __name__=='__main__':
    main()
