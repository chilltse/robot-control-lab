import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plots(out):
    out=Path(out)
    with (out/'metrics.csv').open() as f: rows=list(csv.DictReader(f))
    cases=list(dict.fromkeys(r['scenario'] for r in rows)); names=list(dict.fromkeys(r['controller'] for r in rows))
    fig,ax=plt.subplots(figsize=(9,4.5)); x=np.arange(len(cases)); width=.75/len(names)
    for i,n in enumerate(names):
        vals=[np.array([float(r['joint_rmse_rad']) for r in rows if r['controller']==n and r['scenario']==c]) for c in cases]
        ax.bar(x+(i-(len(names)-1)/2)*width,[v.mean() for v in vals],width,yerr=[v.std() for v in vals],capsize=3,label=n)
    ax.set(xticks=x,xticklabels=cases,ylabel='Joint tracking RMSE (rad)',title='Closed-loop tracking under controlled perturbations'); ax.legend(); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(out/'tracking_summary.png',dpi=160); plt.close(fig)
    case='combined' if 'combined' in cases else 'pulse'; seed=rows[0]['seed']; fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for i,n in enumerate(names):
        a=np.genfromtxt(out/'traces'/f'{case}_{n.replace(" ","_")}_{seed}.csv',delimiter=',',names=True)
        for j,ax in enumerate(axes): ax.plot(a['t'],a[f'q{j+1}'],label=n)
        if i==0:
            for j,ax in enumerate(axes): ax.plot(a['t'],a[f'ref_q{j+1}'],'k--',label='Reference')
    for j,ax in enumerate(axes): ax.axvspan(1.5,1.75,alpha=.12,color='gray'); ax.set_ylabel(f'q{j+1} (rad)'); ax.grid(alpha=.25)
    axes[0].legend(ncol=2); axes[-1].set_xlabel('Time (s)'); fig.suptitle(f'{case.capitalize()} stress test (seed {seed})'); fig.tight_layout(); fig.savefig(out/'trajectory.png',dpi=160); plt.close(fig)
