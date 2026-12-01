"""All fixed-reference comparisons and preregistered static contacts, no inference."""
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image,ImageDraw

from nr_io import BASE,ROOT,digest,read,stamp,write
from summary import ARMS,NEW,VIEWS

SOURCE=BASE/'results/eval001'
OUT=BASE/'report/eval001'
GROUPS=[(d,v,s) for d in ('indoor','outdoor') for v in VIEWS for s in (0,1)]


def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(OUT/(name+'.'+ext),dpi=150,bbox_inches='tight')
    plt.close(fig)


def main():
    assert read(SOURCE/'runtime.json')['completed_normally']
    means=read(SOURCE/'means.json');contrasts=read(SOURCE/'contrasts.json')
    assert len(means)==64 and len(contrasts['paired_source_view_seed'])==224
    OUT.mkdir(parents=True,exist_ok=False)
    colors=['#999999','#222222','#1b9e77','#d95f02','#246ab5','#9d4dc4','#e7298a','#b1a216']
    markers=['x','o','s','^','D','P','v','*']
    fig,axes=plt.subplots(2,4,figsize=(19,9))
    for ax,(domain,view,seed) in zip(axes.flat,GROUPS):
        for arm,color,marker in zip(ARMS,colors,markers):
            r=next(r for r in means if (r['domain'],r['view'],r['seed'],r['arm'])==(domain,view,seed,arm))
            ax.scatter(r['psnr_rgb'],r['temporal_error'],c=color,marker=marker,s=60)
        ax.set(title=f'{domain} / {view} / seed{seed}',xlabel='PSNR (dB; higher better)',ylabel='Etemp (lower better)');ax.grid(alpha=.2)
    fig.legend(handles=[Line2D([],[],color=c,marker=m,ls='none',label=a) for a,c,m in zip(ARMS,colors,markers)],ncol=8,loc='lower center')
    fig.suptitle('All64 exploratory means; window uses two future frames, self/classical zero; four sources')
    fig.tight_layout(rect=(0,.06,1,.96));save(fig,'quality-temporal')
    paired=contrasts['paired_source_view_seed']
    with (OUT/'paired-comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]),lineterminator='\n');writer.writeheader();writer.writerows(paired)
    fig,axes=plt.subplots(2,2,figsize=(15,11));palette=plt.get_cmap('tab10')
    choices=[('pre_window','pre_self'),('post_window','post_self'),('pre_window','F0_DIS'),('post_window','F0_DIS')]
    for ax,(candidate,reference) in zip(axes.flat,choices):
        for i,(domain,view,seed) in enumerate(GROUPS):
            part=[r for r in paired if (r['domain'],r['view'],r['seed'],r['candidate'],r['reference'])==(domain,view,seed,candidate,reference)]
            assert len(part)==2
            ax.scatter([r['PSNR_delta'] for r in part],[r['Etemp_ratio'] for r in part],color=palette(i),s=45)
        ax.axvline(0,color='gray',ls='--');ax.axhline(1,color='gray',ls='--');ax.grid(alpha=.2)
        ax.set(title=f'{candidate} / {reference}; all16 source/view/seed pairs',xlabel='Paired PSNR difference (dB)',ylabel='Etemp ratio')
    fig.legend(handles=[Line2D([],[],color=palette(i),marker='o',ls='none',label=f'{d}/{v}/seed{s}') for i,(d,v,s) in enumerate(GROUPS)],ncol=4,loc='lower center')
    fig.suptitle('Full descriptive contrasts, no method gates; two future frames differ from causal DIS')
    fig.tight_layout(rect=(0,.09,1,.96));save(fig,'paired-controls')
    manifest=[json.loads(s) for s in (SOURCE/'prediction_manifest.jsonl').read_text().splitlines()]
    old_manifest=[json.loads(s) for s in (SOURCE/'reused-baseline-manifest.jsonl').read_text().splitlines()]
    columns=['input','gt','F0','F0_FB','F0_DIS',*NEW];width=150;contacts=[]
    for seed in (0,1):
        sheet=Image.new('RGB',(width*len(columns),1160),'white');draw=ImageDraw.Draw(sheet)
        draw.text((2,2),f'seed{seed}; fixed first source/domain, both views, ordinal8; static contact only',fill='black')
        for col,arm in enumerate(columns):draw.text((col*width+2,18),arm,fill='black')
        for row,(scene,view) in enumerate([(s,v) for s in ('sdsd_indoor_pair1','sdsd_outdoor_pair2') for v in VIEWS]):
            key=f'seed{seed}-{scene}-{view}'
            new=next(m for m in manifest if m['key']==key);old=next(m for m in old_manifest if m['key']==key)
            values={}
            for item in (old,new):
                path=ROOT/item['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
                assert digest(path)==item['sha256']
                with np.load(path,allow_pickle=False) as bundle:
                    values.update({k:bundle[k][8].copy() for k in bundle.files})
            y=40+row*276;draw.text((2,y),scene+' / '+view+'; full view + center128',fill='black')
            for col,arm in enumerate(columns):
                array=values[arm];h,w=array.shape[:2]
                thumb=Image.fromarray(np.rint(np.clip(array,0,255)).astype(np.uint8));thumb.thumbnail((150,100),Image.Resampling.LANCZOS)
                sheet.paste(thumb,(col*width,y+20))
                patch=array[h//2-64:h//2+64,w//2-64:w//2+64]
                sheet.paste(Image.fromarray(np.rint(np.clip(patch,0,255)).astype(np.uint8)),(col*width+11,y+133))
            contacts.append(dict(key=key,ordinal=8,old=old['path'],new=new['path']))
        sheet.save(OUT/f'contact-seed{seed}.png');sheet.save(OUT/f'contact-seed{seed}.pdf',resolution=140)
    write(OUT/'contact-sources.json',dict(at=stamp(),items=contacts))
    inputs=[SOURCE/n for n in ('runtime.json','means.json','contrasts.json','prediction_manifest.jsonl','reused-baseline-manifest.jsonl')]
    write(OUT/'render-record.json',dict(at=stamp(),renderer_sha256=digest(__file__),
        input_sha256={str(p.relative_to(ROOT)):digest(p) for p in inputs},actual_viewed=False,
        new_inference=False,independent_final=False,phone_timing=False))


if __name__=='__main__':main()
