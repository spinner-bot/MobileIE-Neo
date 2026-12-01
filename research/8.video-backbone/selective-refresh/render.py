"""Complete C1 outputs, all pairs and preselected training-crop contacts."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageDraw

from io_c1 import BASE, ROOT, digest, read, stamp, write
from summarize_c1 import ARMS, REFERENCES

SOURCE=BASE/'results/probe001'
OUT=BASE/'report/analysis001'
GROUPS=[(0,'SYN'),(0,'ND'),(1,'SYN'),(1,'ND')]
COLORS=['#2474b5','#c45312','#268543','#8a419d']


def lines(path):
    import json
    return [json.loads(s) for s in path.read_text().splitlines()]


def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(OUT/(name+'.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)


def main():
    assert read(SOURCE/'runtime.json')['completed_normally']
    rows=lines(SOURCE/'per_sequence.jsonl');means=read(SOURCE/'means.json');gates=read(SOURCE/'gates.json')
    manifest=lines(SOURCE/'prediction_manifest.jsonl')
    assert (len(rows),len(means),len(gates['comparisons']),len(manifest))==(96,24,20,16)
    OUT.mkdir(parents=True,exist_ok=False)
    index={(r['seed'],r['draw'],r['arm']):r for r in rows}
    paired=[]
    for ref in REFERENCES:
        for r in rows:
            if r['arm']!='body_delta':continue
            other=index[r['seed'],r['draw'],ref]
            paired.append(dict(seed=r['seed'],domain=r['domain'],draw=r['draw'],reference=ref,
                PSNR_delta=r['psnr_rgb']-other['psnr_rgb'],Etemp_ratio=r['temporal_error']/other['temporal_error']))
    assert len(paired)==80
    with (OUT/'paired-windows.csv').open('w',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    fig,axes=plt.subplots(2,2,figsize=(11,9))
    marks=['o','s','^','*','D','P']
    armcolors=['#555555','#555555','#555555','#2474b5','#268543','#c45312']
    for ax,(seed,domain) in zip(axes.flat,GROUPS):
        for arm,mark,color in zip(ARMS,marks,armcolors):
            r=next(r for r in means if (r['seed'],r['domain'],r['arm'])==(seed,domain,arm))
            ax.scatter(r['psnr_rgb'],r['temporal_error'],marker=mark,s=85,color=color)
        ax.set(title=f'{domain} / seed{seed}',xlabel='PSNR (dB; higher better)',ylabel='Etemp (lower better)');ax.grid(alpha=.2)
    handles=[Line2D([],[],marker=m,color=c,linestyle='none',label=a) for a,m,c in zip(ARMS,marks,armcolors)]
    fig.legend(handles=handles,ncol=3,loc='lower center');fig.suptitle('C1: all24 fixed training-window means; not DEV or phone')
    fig.tight_layout(rect=(0,.10,1,.96));save(fig,'quality-temporal')
    fig,axes=plt.subplots(2,3,figsize=(14,9))
    for ax,ref in zip(axes.flat,REFERENCES):
        for (seed,domain),color in zip(GROUPS,COLORS):
            p=[r for r in paired if (r['seed'],r['domain'],r['reference'])==(seed,domain,ref)]
            ax.scatter([r['PSNR_delta'] for r in p],[r['Etemp_ratio'] for r in p],color=color,s=30)
        ax.axvline(0,color='gray',ls='--');ax.axhline(1,color='gray',ls='--')
        ax.set(title='body_delta / '+ref,xlabel='Paired PSNR difference (dB)',ylabel='Etemp ratio');ax.grid(alpha=.2)
    axes.flat[-1].axis('off');axes.flat[-1].legend(handles=[Line2D([],[],marker='o',color=c,linestyle='none',label=f'{d} seed{s}') for (s,d),c in zip(GROUPS,COLORS)],loc='center')
    fig.suptitle('All80 fixed paired comparisons; eight repeated training draws, two models');fig.tight_layout(rect=(0,0,1,.95));save(fig,'paired-windows')
    fig,ax=plt.subplots(figsize=(12,7));matrix=np.zeros((5,4))
    for y,ref in enumerate(REFERENCES):
        for x,(seed,domain) in enumerate(GROUPS):
            g=next(g for g in gates['comparisons'] if (g['reference'],g['seed'],g['domain'])==(ref,seed,domain))
            matrix[y,x]=g['passed'];ax.text(x,y,f"{'PASS' if g['passed'] else 'FAIL'} {g['PSNR_delta']:+.3f}dB\nworst {g['worst_window_PSNR_delta']:+.3f}; E {g['Etemp_ratio']:.3f}",ha='center',va='center',fontsize=8)
    ax.imshow(matrix,cmap=ListedColormap(['#f1d6d1','#d4e8d5']),vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(4),[f'{d} / seed{s}' for s,d in GROUPS]);ax.set_yticks(range(5),['body_delta / '+r for r in REFERENCES])
    ax.set_title(f"All20 gates; arithmetic={gates['arithmetic_passed']}; cost eligibility={gates['eligible_complete_cost_registration']}")
    fig.tight_layout();save(fig,'gates')
    sheet=Image.new('RGB',(128*8,4*164+40),'white');draw=ImageDraw.Draw(sheet)
    draw.text((2,2),'Fixed training crops / t7; first SYN and ND draw, both models. Static, not video perception.',fill='black')
    for col,arm in enumerate(('gt','low',*ARMS)):draw.text((col*128+2,18),arm,fill='black')
    contacts=[]
    for row,(seed,step) in enumerate([(0,30000),(0,30001),(1,30000),(1,30001)]):
        item=next(m for m in manifest if m['seed']==seed and m['draw']==f'step{step}')
        path=ROOT/item['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo') and digest(path)==item['sha256']
        draw.text((2,40+row*164),f'seed{seed} / step{step} / complete128x128 crop / t7',fill='black')
        with np.load(path,allow_pickle=False) as bundle:
            for col,arm in enumerate(('gt','low',*ARMS)):
                sheet.paste(Image.fromarray(np.rint(np.clip(bundle[arm][7],0,255)).astype(np.uint8)),(col*128,64+row*164))
        contacts.append(item)
    sheet.save(OUT/'contact.png');sheet.save(OUT/'contact.pdf',resolution=140)
    write(OUT/'contact-sources.json',dict(at=stamp(),selection='Preregistered first SYN/ND draw and last frame7, both seeds',items=contacts))
    inputs=[SOURCE/name for name in ('runtime.json','means.json','gates.json','per_sequence.jsonl','prediction_manifest.jsonl','work.jsonl')]
    write(OUT/'render-record.json',dict(at=stamp(),input_sha256={str(p.relative_to(ROOT)):digest(p) for p in inputs},
        actual_viewed=False,new_inference=False,new_optimization=False,all_paired_windows=80,
        renderer_sha256=digest(__file__),independent_final=False,actual_phone_or_CPU_speed_claimed=False))


if __name__=='__main__':main()
