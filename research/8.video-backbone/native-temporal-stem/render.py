"""All finite pilot means, necessary comparisons and fixed contacts; no inference."""
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image,ImageDraw

from study_io import BASE,ROOT,digest,read,stamp,write
from summarize import ARMS,COMPARISONS

SOURCE=BASE/'results/pilot001';OUT=BASE/'report/pilot001'
GROUPS=[(d,s) for d in ('SYN','ND') for s in (0,1)]


def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(OUT/(name+'.'+ext),dpi=150,bbox_inches='tight')
    plt.close(fig)


def main():
    assert read(SOURCE/'runtime.json')['completed_normally']
    means=read(SOURCE/'means.json');gates=read(SOURCE/'gates.json');paired=read(SOURCE/'paired.json')
    assert (len(means),len(gates['gates']),len(paired))==(44,44,352)
    OUT.mkdir(parents=True,exist_ok=False)
    palette=plt.get_cmap('tab20');markers=['o','s','^','o','s','^','o','s','^','D','x']
    fig,axes=plt.subplots(1,4,figsize=(21,6))
    for ax,(domain,seed) in zip(axes,GROUPS):
        for index,(arm,marker) in enumerate(zip(ARMS,markers)):
            r=next(r for r in means if (r['domain'],r['seed'],r['arm'])==(domain,seed,arm))
            ax.scatter(r['psnr_rgb'],r['temporal_error'],c=[palette(index)],marker=marker,s=60)
        ax.set(title=f'{domain}/F0seed{seed}',xlabel='PSNR (dB; higher better)',ylabel='Etemp (lower better)');ax.grid(alpha=.2)
    fig.legend(handles=[Line2D([],[],color=palette(i),marker=m,ls='none',label=a) for i,(a,m) in enumerate(zip(ARMS,markers))],ncol=6,loc='lower center')
    fig.suptitle('All44 training-source pilot means; native three-tap stem; fixed512, no future')
    fig.tight_layout(rect=(0,.16,1,.94));save(fig,'quality-temporal')
    matrix=np.array([[next(r['passed'] for r in gates['gates'] if (r['domain'],r['seed'],r['kind'],r['candidate'],r['reference'])==(d,s,k,c,b)) for d,s in GROUPS] for k,c,b in COMPARISONS],dtype=float)
    fig,ax=plt.subplots(figsize=(13,9));ax.imshow(matrix,cmap='RdYlGn',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(4),[f'{d}/seed{s}' for d,s in GROUPS]);ax.set_yticks(range(11),[f'{k}: {c}/{r}' for k,c,r in COMPARISONS])
    for y,(kind,candidate,reference) in enumerate(COMPARISONS):
        for x,(domain,seed) in enumerate(GROUPS):
            r=next(r for r in gates['gates'] if (r['domain'],r['seed'],r['kind'],r['candidate'],r['reference'])==(domain,seed,kind,candidate,reference))
            ax.text(x,y,f"{r['PSNR_delta']:+.3f}dB / E{r['Etemp_ratio']:.3f}\nworst{r['worst_window_PSNR_delta']:+.3f}",ha='center',va='center',fontsize=9)
    ax.set_title(f"All44 preregistered comparisons: {gates['passed_count']}/44; green=passes full necessary comparison")
    fig.tight_layout();save(fig,'gates')
    with (OUT/'paired-windows.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]),lineterminator='\n');writer.writeheader();writer.writerows(paired)
    choices=COMPARISONS[3:];fig,axes=plt.subplots(2,4,figsize=(21,11))
    for ax,(kind,candidate,reference) in zip(axes.flat,choices):
        for index,(domain,seed) in enumerate(GROUPS):
            part=[r for r in paired if (r['domain'],r['seed'],r['candidate'],r['reference'])==(domain,seed,candidate,reference)]
            assert len(part)==8
            ax.scatter([r['PSNR_delta'] for r in part],[r['Etemp_ratio'] for r in part],color=palette(index*2),s=35)
        ax.axvline(0,c='gray',ls='--');ax.axhline(1,c='gray',ls='--');ax.grid(alpha=.2)
        ax.set(title=candidate+'/'+reference,xlabel='Paired PSNR delta (dB)',ylabel='Etemp ratio')
    fig.legend(handles=[Line2D([],[],color=palette(i*2),marker='o',ls='none',label=f'{d}/seed{s}') for i,(d,s) in enumerate(GROUPS)],ncol=4,loc='lower center')
    fig.suptitle('Every window of both history and six strong-post comparisons; fixed training draws')
    fig.tight_layout(rect=(0,.05,1,.96));save(fig,'paired-history')
    manifest=[json.loads(s) for s in (SOURCE/'prediction_manifest.jsonl').read_text().splitlines()]
    columns=['input','gt',*ARMS];width=130
    sheet=Image.new('RGB',(width*len(columns),700),'white');draw=ImageDraw.Draw(sheet)
    draw.text((2,2),'Fixed first SYN/ND draw, last frame ordinal7, two F0 model seeds; static only, not independent final or video MOS',fill='black')
    for col,arm in enumerate(columns):draw.text((col*width+2,20),arm,fill='black')
    selected=[]
    for row,(domain,seed) in enumerate(GROUPS):
        item=next(r for r in manifest if r['domain']==domain and r['seed']==seed)
        path=ROOT/item['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
        assert digest(path)==item['sha256'];y=45+row*160
        draw.text((2,y),f'{domain}/seed{seed}: '+item['scene']+f" / window{item['window']}",fill='black')
        with np.load(path,allow_pickle=False) as bundle:
            for col,arm in enumerate(columns):
                image=np.rint(np.clip(bundle[arm][7],0,255)).astype(np.uint8)
                sheet.paste(Image.fromarray(image),(col*width,y+20))
        selected.append(item)
    sheet.save(OUT/'contact.png');sheet.save(OUT/'contact.pdf',resolution=140)
    write(OUT/'contact-sources.json',dict(at=stamp(),items=selected,ordinal=7,selection='first draw per domain; both F0 model seeds'))
    write(OUT/'render-record.json',dict(at=stamp(),renderer_sha256=digest(__file__),
        input_sha256={str((SOURCE/n).relative_to(ROOT)):digest(SOURCE/n) for n in ['runtime.json','means.json','gates.json','paired.json','prediction_manifest.jsonl']},
        new_inference=False,actual_viewed=False,phone=False,independent_final=False))


if __name__=='__main__':main()
