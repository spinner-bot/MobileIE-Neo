"""All fixed SDSD reference means/pairs and preregistered source contacts."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image,ImageDraw

from baseline_io import BASE,ROOT,digest,read,stamp,write
from baseline_summary import ARMS,VIEWS

SOURCE=BASE/'results/baseline001'
OUT=BASE/'report/baseline001'
GROUPS=[(d,v,s) for d in ['indoor','outdoor'] for v in VIEWS for s in [0,1]]


def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)


def main():
    assert read(SOURCE/'runtime.json')['completed_normally']
    means=read(SOURCE/'means.json');contrasts=read(SOURCE/'contrasts.json')
    assert len(means)==32 and len(contrasts['paired_source_view_seed'])==32
    import json
    manifest=[json.loads(s) for s in (SOURCE/'prediction_manifest.jsonl').read_text().splitlines()]
    assert len(manifest)==16
    OUT.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(2,4,figsize=(17,8));markers=['x','o','s','^']
    colors=['#999999','#333333','#2474b5','#c45312']
    for ax,(domain,view,seed) in zip(axes.flat,GROUPS):
        for arm,marker,color in zip(ARMS,markers,colors):
            row=next(r for r in means if (r['domain'],r['view'],r['seed'],r['arm'])==(domain,view,seed,arm))
            ax.scatter(row['psnr_rgb'],row['temporal_error'],color=color,marker=marker,s=65)
        ax.set(title=f'{domain} / {view} / seed{seed}',xlabel='PSNR (dB; higher better)',ylabel='Etemp (lower better)');ax.grid(alpha=.2)
    fig.legend(handles=[Line2D([],[],marker=m,color=c,linestyle='none',label=a) for a,m,c in zip(ARMS,markers,colors)],ncol=4,loc='lower center')
    fig.suptitle('All32 zero-update exploratory means; input is unenhanced, four sources only')
    fig.tight_layout(rect=(0,.07,1,.96));save(fig,'quality-temporal')
    paired=contrasts['paired_source_view_seed']
    with (OUT/'paired-sources.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]),lineterminator='\n');writer.writeheader();writer.writerows(paired)
    fig,axes=plt.subplots(1,3,figsize=(17,5));palette=plt.get_cmap('tab10')
    for ax,post in zip(axes[:2],['F0_FB','F0_DIS']):
        for i,(domain,view,seed) in enumerate(GROUPS):
            part=[p for p in paired if (p['domain'],p['view'],p['seed'],p['candidate'])==(domain,view,seed,post)]
            assert len(part)==2
            ax.scatter([p['PSNR_delta'] for p in part],[p['Etemp_ratio'] for p in part],color=palette(i),s=45)
        ax.axvline(0,color='gray',ls='--');ax.axhline(1,color='gray',ls='--')
        ax.set(title=post+' / F0; all16 pairs',xlabel='Paired PSNR difference (dB)',ylabel='Etemp ratio');ax.grid(alpha=.2)
    axes[2].axis('off');axes[2].legend(handles=[Line2D([],[],marker='o',color=palette(i),linestyle='none',label=f'{d} / {v} / seed{s}') for i,(d,v,s) in enumerate(GROUPS)],loc='center',fontsize=9)
    fig.suptitle('All32 source/view/seed post contrasts; descriptive, related views and repeated models')
    fig.tight_layout(rect=(0,0,1,.95));save(fig,'paired-post')
    contacts=[];columns=['input','gt','F0','F0_FB','F0_DIS'];width=176
    for seed in [0,1]:
        sheet=Image.new('RGB',(width*5,1200),'white');draw=ImageDraw.Draw(sheet)
        draw.text((2,2),f'seed{seed}: fixed first indoor/outdoor source; two views; ordinal8; static only, not MOS or phone',fill='black')
        for col,arm in enumerate(columns):draw.text((col*width+2,18),arm,fill='black')
        for row,(scene,view) in enumerate([('sdsd_indoor_pair1',VIEWS[0]),('sdsd_indoor_pair1',VIEWS[1]),('sdsd_outdoor_pair2',VIEWS[0]),('sdsd_outdoor_pair2',VIEWS[1])]):
            item=next(m for m in manifest if (m['seed'],m['scene'],m['view'])==(seed,scene,view))
            path=ROOT/item['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo') and digest(path)==item['sha256']
            y=40+row*286;draw.text((2,y),scene+' / '+view+' / ordinal8; full view and center128',fill='black')
            with np.load(path,allow_pickle=False) as bundle:
                for col,arm in enumerate(columns):
                    array=bundle[arm][8];h,w=array.shape[:2]
                    thumb=Image.fromarray(np.rint(np.clip(array,0,255)).astype(np.uint8));thumb.thumbnail((176,108),Image.Resampling.LANCZOS)
                    sheet.paste(thumb,(col*width,y+20))
                    patch=array[h//2-64:h//2+64,w//2-64:w//2+64]
                    sheet.paste(Image.fromarray(np.rint(np.clip(patch,0,255)).astype(np.uint8)),(col*width+24,y+144))
            contacts.append(item)
        sheet.save(OUT/f'contact-seed{seed}.png');sheet.save(OUT/f'contact-seed{seed}.pdf',resolution=140)
    write(OUT/'contact-sources.json',dict(at=stamp(),registered_selection='First source/domain, both views and seeds, ordinal8, full FOV plus native center128',items=contacts))
    inputs=[SOURCE/name for name in ['runtime.json','means.json','contrasts.json','prediction_manifest.jsonl']]
    write(OUT/'render-record.json',dict(at=stamp(),renderer_sha256=digest(__file__),
        input_sha256={str(p.relative_to(ROOT)):digest(p) for p in inputs},actual_viewed=False,
        new_inference=False,independent_final=False,actual_speed_or_phone_claimed=False))


if __name__=='__main__':main()
