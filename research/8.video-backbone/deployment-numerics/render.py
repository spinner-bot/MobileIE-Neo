"""All fixed numerical precision outcomes and fixed contacts, no mobile claim."""
import json
from dn_io import BASE,ROOT,digest,read,stamp,write
from dn_summary import ARMS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--profile',choices=('profile001','profile002'),default='profile001')
    profile=parser.parse_args().profile
    data=BASE/'results'/profile;assert read(data/'runtime.json')['completed_normally']
    out=BASE/'report'/profile;out.mkdir(parents=True,exist_ok=False)
    means=read(data/'means.json');gates=read(data/'gates.json')['gates'];pairs=read(data/'paired.json')
    assert (len(means),len(gates),len(pairs))==(24,12,96)
    groups=[(d,s) for d in ('SYN','ND') for s in (0,1)];manifest=[]
    colors=plt.get_cmap('tab10')(range(6))
    def save(fig,name,scope):
        for ext in ('png','pdf'):
            p=out/f'{name}.{ext}';fig.savefig(p,dpi=160,bbox_inches='tight')
            manifest.append(dict(path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size,scope=scope))
        plt.close(fig)
    fig=plt.figure(figsize=(17,9));grid=fig.add_gridspec(2,3)
    axes=[fig.add_subplot(grid[i//2,i%2]) for i in range(4)]
    for ax,(domain,seed) in zip(axes,groups):
        for arm,color in zip(ARMS,colors):
            r=next(r for r in means if (r['domain'],r['seed'],r['arm'])==(domain,seed,arm))
            ax.scatter(r['temporal_error'],r['psnr_rgb'],color=color,label=arm,s=45)
        ax.set(title=f'{domain} seed{seed}: all six means',xlabel='Temporal residual',ylabel='RGB PSNR / dB');ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    ax=fig.add_subplot(grid[:,2]);matrix=np.zeros((12,1));labels=[]
    for i,r in enumerate(gates):
        matrix[i,0]=r['passed'];labels.append(f"{r['domain']}/{r['seed']} {r['candidate']}")
    ax.imshow(matrix,cmap='RdYlGn',vmin=0,vmax=1,aspect='auto',alpha=.35)
    for i,r in enumerate(gates):
        ax.text(0,i,f"{'PASS' if r['passed'] else 'FAIL'} dQ={r['PSNR_delta']:+.3f}\nworst={r['worst_window_PSNR_delta']:+.3f}, E={r['Etemp_ratio']:.3f}",ha='center',va='center',fontsize=8)
    ax.set_yticks(range(12),labels,fontsize=8);ax.set_xticks([]);ax.set_title('All 12 fixed gates')
    fig.suptitle('DN1: fixed S8S8 Conv QDQ numerical qualification; no phone speed or fully integer claim')
    fig.tight_layout();save(fig,'01-means-and-gates','All 24 means and 12 registered gates, no omissions')
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    for ax,arm in zip(axes,('INT8','INT8_FB','INT8_DIS')):
        for color,(domain,seed) in zip(('tab:blue','tab:orange','tab:green','tab:red'),groups):
            part=[r for r in pairs if r['candidate']==arm and (r['domain'],r['seed'])==(domain,seed)]
            ax.scatter([r['PSNR_delta'] for r in part],[r['Etemp_ratio'] for r in part],color=color,label=f'{domain} seed{seed}')
        ax.axvline(0,color='black',lw=.7);ax.axhline(1,color='black',lw=.7)
        ax.set(title=arm+': all 32 pairs',xlabel='QDQ - FP32 PSNR / dB',ylabel='QDQ/FP32 temporal residual');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle('All 96 paired windows; no independent-source significance claim')
    fig.tight_layout();save(fig,'02-all-pairs','All 96 paired windows across raw and own FB/DIS')
    records=[json.loads(s) for s in (data/'prediction-manifest.jsonl').read_text().splitlines()]
    cols=('input','GT',*ARMS);fig,axes=plt.subplots(4,8,figsize=(16,8));sources=[]
    for row,(domain,seed) in enumerate(groups):
        window=0 if domain=='SYN' else 1
        r=next(r for r in records if (r['seed'],r['window'])==(seed,window));p=ROOT/r['path']
        assert digest(p)==r['sha256'];sources.append(r)
        with np.load(p) as values:
            for col,name in enumerate(cols):
                axes[row,col].imshow(np.clip(values[name][7]/255,0,1));axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
                if row==0:axes[row,col].set_title(name,fontsize=9)
                if col==0:axes[row,col].set_ylabel(f'{domain} seed{seed}\nw{window} t7',fontsize=8)
    fig.suptitle('Fixed first SYN/ND windows and final frame, both seeds, all six outputs; stills do not measure flicker')
    fig.tight_layout();save(fig,'03-fixed-contacts','Fixed windows 0/1 at frame7, both seeds, input/GT and all six arms')
    write(out/'manifest.json',dict(at=stamp(),files=manifest,contact_sources=sources,
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (data/'means.json',data/'gates.json',data/'paired.json',BASE/'render.py')},
        PNGs_actual_reviewed=False,PDFs_export_only=True))
    print(dict(figures=3,out=str(out)),flush=True)


if __name__=='__main__':main()
