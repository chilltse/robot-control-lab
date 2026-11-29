"""Animate measured and desired joint configurations from a benchmark trace."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def joints(q):
    a,b=q; return np.array([[0,0],[.4*np.sin(a),-.4*np.cos(a)],[.4*np.sin(a)+.3*np.sin(a+b),-.4*np.cos(a)-.3*np.cos(a+b)]])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--save'); a=p.parse_args()
    d=np.genfromtxt(a.input,delimiter=',',names=True); fig,ax=plt.subplots(figsize=(6,6)); ax.set(xlim=(-.8,.8),ylim=(-.8,.35),aspect='equal',xlabel='x (m)',ylabel='z (m)'); ax.grid(alpha=.25)
    real,=ax.plot([],[],'o-',lw=5,label='Simulated arm'); ref,=ax.plot([],[],'o--',lw=2,label='Reference'); trail,=ax.plot([],[],lw=1,alpha=.6,label='Tip path'); label=ax.set_title(''); ax.legend(loc='upper left')
    def update(i):
        q=joints([d['q1'][i],d['q2'][i]]); r=joints([d['ref_q1'][i],d['ref_q2'][i]]); real.set_data(q[:,0],q[:,1]); ref.set_data(r[:,0],r[:,1]); trail.set_data(d['tip_x'][:i+1],d['tip_z'][:i+1]); label.set_text(f'Analytical simulation | t={d["t"][i]:.2f} s'); return real,ref,trail,label
    ani=FuncAnimation(fig,update,frames=range(0,len(d),2),interval=40,blit=False)
    if a.save: ani.save(a.save,writer='ffmpeg',fps=25,dpi=110)
    else: plt.show()
if __name__=='__main__': main()
