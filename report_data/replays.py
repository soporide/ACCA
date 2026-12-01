"""Render observation replays from the released Sample data."""
import json
import math
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
TEAL = '#08796d'
RUST = '#a2472b'
INK = '#18343b'
MUTED = '#516870'
LINE = '#c2d4d0'
PAPER = '#fbfaf7'


def font(size, bold=False):
    prop = font_manager.FontProperties(family='DejaVu Sans', weight='bold' if bold else 'normal')
    return ImageFont.truetype(font_manager.findfont(prop), size)


TITLE, SUB, BODY, NUMBER = font(25, True), font(17, True), font(14), font(24, True)


def save_frames(frames, delays, path):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=delays, loop=0, optimize=True)


def draw_trajectory(draw, series, index, box, color):
    left, top, right, bottom = box
    tx = [t for t, _ in series]
    values = [n for _, n in series]
    ceiling = max(1, max(values))
    points = [(left+(right-left)*(t-tx[0])/max(1,tx[-1]-tx[0]),
               bottom-(bottom-top)*v/ceiling) for t,v in series]
    draw.line((left,bottom,right,bottom),fill=LINE)
    draw.line(points,fill=LINE,width=2)
    if index:
        draw.line(points[:index+1],fill=color,width=3)
    x,y = points[index]
    draw.ellipse((x-4,y-4,x+4,y+4),fill=color)


def matched_replay(group, sample):
    panels = sample['panels']
    assert [f['tick'] for f in panels[0]] == [f['tick'] for f in panels[1]]
    nodes = sorted({node for panel in panels for frame in panel for node in frame['active']})
    angle = {node:2*math.pi*i/len(nodes) for i,node in enumerate(nodes)}
    frames, delays = [], []
    for index, frame in enumerate(panels[0]):
        im = Image.new('RGB',(940,460),PAPER)
        d = ImageDraw.Draw(im)
        d.rectangle((0,0,940,63),fill=INK)
        d.text((24,17),f'{group}   |   Service link availability',font=TITLE,fill='white')
        d.text((799,21),f"{frame['time_s']:.2f} s",font=SUB,fill='white')
        for side, panel in enumerate(panels):
            f = panel[index]
            x = 24 + 460*side
            d.text((x,79),('Loss case','Retention case')[side],font=SUB,fill=INK)
            coord = {n:(x+207+136*math.cos(a),203+84*math.sin(a)) for n,a in angle.items()}
            for a,b in f['edges']:
                d.line([coord[a],coord[b]],fill=LINE,width=1)
            color = TEAL if f['edges'] else RUST
            for n in f['active']:
                px,py = coord[n]; d.ellipse((px-3,py-3,px+3,py+3),fill=color)
            d.text((x,298),f"{len(f['edges'])} service links",font=NUMBER,fill=color)
            d.text((x,335),f"{f['native_links']} physical links   ·   {len(f['active'])} awake radios",font=BODY,fill=MUTED)
            draw_trajectory(d,[(s['time_s'],len(s['edges'])) for s in panel],index,(x,364,x+414,403),color)
        d.line((20,422,920,422),fill=LINE)
        d.text((24,430),'Dots mark awake radios. Each trace shows service links over the displayed interval in its own panel scale.',font=BODY,fill=MUTED)
        frames.append(im);delays.append(1100 if frame['tick']==sample['reference_tick'] else 115)
    save_frames(frames,delays,ROOT/'media'/f'{group.lower()}-service.gif')


def availability_replay(samples):
    frames, delays = [], []
    policies = [('Primary only','primary_link_count',MUTED),('Fixed rule','fixed_link_count',RUST),('ACCA standby','acca_link_count',TEAL)]
    for group,sample in samples.items():
        obs = sample['observations']
        for i,record in enumerate(obs):
            im=Image.new('RGB',(940,406),PAPER);d=ImageDraw.Draw(im)
            d.rectangle((0,0,940,66),fill=INK)
            d.text((24,16),f'{group}   |   Standby coverage',font=TITLE,fill='white')
            d.text((795,23),f"{record['time_ms']} ms",font=SUB,fill='white')
            for j,(name,key,color) in enumerate(policies):
                top=85+j*81
                d.text((26,top),name,font=SUB,fill=INK)
                d.text((26,top+26),f"{record[key]} links",font=NUMBER,fill=color)
                draw_trajectory(d,[(r['time_ms'],r[key]) for r in obs],i,(278,top+5,911,top+52),color)
            d.line((24,334,913,334),fill=LINE)
            d.text((25,349),f"ACCA requests at the preceding observation: {record['new_acca_requests_at_prior_tick']}",font=SUB,fill=INK)
            d.text((25,377),'Traces show available links around the reference observation; each trace uses its own vertical scale.',font=BODY,fill=MUTED)
            frames.append(im);delays.append(1250 if record['time_ms']==sample['reference_ms'] else 125)
    save_frames(frames,delays,ROOT/'media'/'standby-coverage.gif')


def main():
    samples = json.loads((ROOT/'report_data/replay_samples.json').read_text())
    for group in ('AV1','AV3'):
        matched_replay(group,samples[group])
    availability_replay(samples['availability'])


if __name__=='__main__':
    main()
