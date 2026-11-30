"""Scientific plots from verified seed-level CSV files."""
import csv
import os
from pathlib import Path
import numpy as np
from .tables import OUT

def draw():
    os.environ.setdefault('MPLCONFIGDIR',str(Path('transfer_runs/mpl-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    rc={'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#20252B',
        'xtick.color':'#343A40','ytick.color':'#343A40','axes.edgecolor':'#ABB3BA','font.size':10}
    path=OUT/'horizons_per_seed.csv'
    if path.exists():
        with path.open() as f:
            rows=list(csv.DictReader(f))
        hs=[16,32,64,128,256]
        fig,axes=plt.subplots(1,3,figsize=(10.4,3.7),layout='constrained')
        with plt.rc_context(rc):
            for ax,size,color in zip(axes,(8,12,16),('#24606A','#705493','#A45427')):
                matched=[r for r in rows if r['sample']=='fresh' and int(r['size'])==size]
                if len(matched)!=25:
                    plt.close(fig)
                    return
                matrix=np.array([[float(next(r['solved_pct'] for r in matched if int(r['seed'])==s and int(r['eval_horizon'])==h))
                                  for h in hs] for s in (11,23,37,53,71)])
                for line in matrix:
                    ax.plot(range(5),line,color=color,alpha=.25,linewidth=1.25)
                ax.plot(range(5),matrix.mean(0),color=color,marker='o',markersize=5,linewidth=2.8)
                ax.set_title(f'DFS {size}×{size}',loc='left',fontweight='bold')
                ax.set_xticks(range(5),hs)
                ax.set_ylim(0,{8:105,12:55,16:23}[size])
                ax.grid(axis='y',color='#E1E6EA',linewidth=.7)
                ax.set_axisbelow(True)
                ax.spines[['top','right']].set_visible(False)
                ax.set_xlabel('Горизонт оценки r')
            axes[0].set_ylabel('Полностью решено, %')
            fig.suptitle('F4 на независимых тестах DFS',x=.052,ha='left',fontweight='bold',fontsize=14)
            fig.savefig(OUT/'horizons_fresh.png',dpi=170,facecolor='white')
            plt.close(fig)


if __name__=='__main__':
    draw()
