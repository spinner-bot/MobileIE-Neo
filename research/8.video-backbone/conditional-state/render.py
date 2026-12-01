"""Four fixed complete-result scientific figures; PNGs require separate actual review."""
import json
from cf_io import BASE,ROOT,digest,read,stamp,write
from cf_summary import ARMS,COMPARISONS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    data=BASE/'results/task001';assert read(data/'runtime.json')['completed_normally']
    out=BASE/'report/task001';out.mkdir(parents=True,exist_ok=False)
    means=read(data/'means.json');gates=read(data/'gates.json')['gates'];paired=read(data/'paired.json')
    assert (len(means),len(gates),len(paired))==(56,56,448)
    groups=[(d,s) for d in ('SYN','ND') for s in (0,1)];manifest=[]
    colors=plt.get_cmap('tab20')(np.linspace(0,1,len(ARMS)))

    def save(fig,name,scope):
        for ext in ('png','pdf'):
            p=out/f'{name}.{ext}';fig.savefig(p,dpi=160,bbox_inches='tight')
            manifest.append(dict(path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size,scope=scope))
        plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,(domain,seed) in zip(axes.flat,groups):
        for arm,color in zip(ARMS,colors):
            r=next(r for r in means if (r['domain'],r['seed'],r['arm'])==(domain,seed,arm))
            ax.scatter(r['temporal_error'],r['psnr_rgb'],color=color,label=arm,s=45)
        ax.set(title=f'{domain} / seed {seed} / all 14 means',xlabel='Temporal residual (lower is better)',ylabel='RGB PSNR (dB)')
        ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8,bbox_to_anchor=(.5,-.075))
    fig.suptitle('CF1: all 56 group means; training-source pilot, not independent final evidence')
    fig.tight_layout();save(fig,'01-all-means','All 56 domain/seed/arm means, no omissions')

    fig,ax=plt.subplots(figsize=(14,13))
    grid=np.zeros((14,4));annotations={}
    for i,(kind,candidate,reference) in enumerate(COMPARISONS):
        for j,(domain,seed) in enumerate(groups):
            r=next(r for r in gates if (r['domain'],r['seed'],r['candidate'],r['reference'])==(domain,seed,candidate,reference))
            grid[i,j]=r['passed']
            annotations[i,j]=f"{'PASS' if r['passed'] else 'FAIL'}  dQ={r['PSNR_delta']:+.3f}\nworst={r['worst_window_PSNR_delta']:+.3f}; E={r['Etemp_ratio']:.3f}"
    ax.imshow(grid,cmap='RdYlGn',vmin=0,vmax=1,aspect='auto',alpha=.35)
    for (i,j),value in annotations.items():ax.text(j,i,value,ha='center',va='center',fontsize=8)
    ax.set_xticks(range(4),[f'{d} seed{s}' for d,s in groups]);ax.xaxis.tick_top()
    ax.set_yticks(range(14),[f'{k}: {c}\nvs {r}' for k,c,r in COMPARISONS],fontsize=8)
    ax.set_title('All 56 necessary gates; dQ=mean PSNR delta; worst=minimum window delta; E=group ratio',pad=25)
    fig.tight_layout();save(fig,'02-all-gates','All 56 registered gates with full quality/worst/temporal statistics')

    fig,axes=plt.subplots(2,2,figsize=(13,10))
    for ax,kind in zip(axes.flat,('spatial','history','moment','strong')):
        part=[r for r in paired if r['kind']==kind]
        for color,(domain,seed) in zip(('tab:blue','tab:orange','tab:green','tab:red'),groups):
            selected=[r for r in part if (r['domain'],r['seed'])==(domain,seed)]
            ax.scatter([r['PSNR_delta'] for r in selected],[r['Etemp_ratio'] for r in selected],
                s=24,alpha=.65,label=f'{domain} seed{seed}',color=color)
        ax.axvline(0,color='black',lw=.7);ax.axhline(1,color='black',lw=.7)
        ax.set(title=f'{kind}: all {len(part)} paired windows',xlabel='Candidate - reference PSNR (dB)',ylabel='Candidate/reference temporal residual')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('CF1: all 448 paired comparisons; point quadrant alone is not the registered group gate')
    fig.tight_layout();save(fig,'03-all-pairs','All spatial/history/moment/strong paired-window outcomes, no positive-only selection')

    records=[json.loads(line) for line in (data/'prediction-manifest.jsonl').read_text().splitlines()]
    columns=('input','GT',*ARMS);fig,axes=plt.subplots(4,len(columns),figsize=(28,8))
    contact_sources=[]
    for row,(domain,seed) in enumerate(groups):
        window=0 if domain=='SYN' else 1
        record=next(r for r in records if (r['seed'],r['window'])==(seed,window))
        p=ROOT/record['path'];assert digest(p)==record['sha256']
        contact_sources.append(record)
        with np.load(p) as values:
            for col,name in enumerate(columns):
                image=np.clip(values[name][7]/255,0,1);axes[row,col].imshow(image)
                axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
                if row==0:axes[row,col].set_title(name.replace('_','\n'),fontsize=7)
                if col==0:axes[row,col].set_ylabel(f'{domain} seed{seed}\nw{window} t7',fontsize=8)
    fig.suptitle('Fixed first SYN/ND window, last frame, both seeds: input/GT and all 14 outputs; stills do not measure flicker')
    fig.tight_layout();save(fig,'04-fixed-contacts','Fixed first SYN/ND windows, final frame, both seeds and all arms')
    write(out/'manifest.json',dict(at=stamp(),figures=manifest,contact_sources=contact_sources,
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (data/'means.json',data/'gates.json',data/'paired.json',BASE/'render.py')},
        PNGs_actually_reviewed=False,PDFs_export_only=True))
    print(dict(figures=4,files=len(manifest),out=str(out)),flush=True)


if __name__=='__main__':main()
