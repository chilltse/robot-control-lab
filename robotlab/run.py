"""Reproducible simulation benchmark. No wall-clock real-time guarantee."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from .dynamics import physical,fk
from .interfaces import AnalyticalRobot,MujocoRobot,LIMIT
from .controllers import PD,MPC,reference
from .identify import fit

ROOT=Path(__file__).resolve().parents[1]

def run_case(name,controller,scenario,seed,seconds=4.,dt=.02,backend='analytical'):
    rng=np.random.default_rng(seed); q,v,_=reference(0); x=np.r_[q,v]+rng.normal(0,.03,4)
    p=physical(1.25 if scenario in ('shift','combined') else .8,1.5 if scenario in ('shift','combined') else 1.)
    robot=AnalyticalRobot(p,x,dt) if backend=='analytical' else MujocoRobot(ROOT/'models/two_link.xml',x,dt)
    records=[]; prev_u=np.zeros(2); stopped=False
    for k in range(round(seconds/dt)):
        t=k*dt; x=robot.read(); q,v,_=reference(t)
        if not np.all(np.isfinite(x)) or np.max(np.abs(x[:2]))>2.8 or np.max(np.abs(x[2:]))>25:
            stopped=True; break
        obs=x+(rng.normal(0,[.006,.006,.03,.03]) if scenario=='combined' else 0)
        begin=time.perf_counter(); u=controller(obs,t,dt); elapsed=time.perf_counter()-begin
        if not np.all(np.isfinite(u)): stopped=True; break
        u=np.clip(u,-LIMIT,LIMIT)
        # Synthetic one-control-tick transport delay in combined stress scenario.
        applied=prev_u.copy() if scenario=='combined' else u.copy(); prev_u=u.copy()
        disturbance=np.array([.9,-.45]) if scenario in ('pulse','combined') and 1.5<=t<1.75 else np.zeros(2)
        robot.step(applied,disturbance)
        records.append([t,*x,*q,*v,*u,*applied,*disturbance,elapsed*1000,*fk(x[:2]),*fk(q)])
    a=np.array(records)
    if len(a)==0: raise RuntimeError('no samples')
    err=a[:,1:3]-a[:,5:7]; tip=a[:,16:18]-a[:,18:20]
    metrics=dict(controller=name,scenario=scenario,seed=seed,backend=backend,samples=len(a),guard_triggered=stopped,
        joint_rmse_rad=float(np.sqrt(np.mean(err**2))),tip_rmse_m=float(np.sqrt(np.mean(np.sum(tip**2,axis=1)))),
        effort_rms_nm=float(np.sqrt(np.mean(a[:,11:13]**2))),controller_p95_ms=float(np.percentile(a[:,15],95)),
        deadline_miss_fraction=float(np.mean(a[:,15]>dt*1000)),saturation_fraction=float(np.mean(np.any(np.abs(a[:,9:11])>=LIMIT-1e-6,axis=1))))
    return metrics,a

HEADER='t,q1,q2,dq1,dq2,ref_q1,ref_q2,ref_dq1,ref_dq2,cmd1,cmd2,applied1,applied2,dist1,dist2,compute_ms,tip_x,tip_z,ref_x,ref_z'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=ROOT/'results'); ap.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); ap.add_argument('--seconds',type=float,default=4.); ap.add_argument('--backend',choices=['analytical','mujoco'],default='analytical'); args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True); (args.out/'traces').mkdir(exist_ok=True)
    est,report=fit(physical(1.25,1.5)); (args.out/'identification.json').write_text(json.dumps(report,indent=2)+'\n')
    controllers={'PD':PD(physical()),'Nominal MPC':MPC(physical()),'Identified MPC':MPC(est)}
    cases=['nominal','shift','pulse','combined'] if args.backend=='analytical' else ['nominal','pulse']
    if args.backend=='mujoco': controllers.pop('Identified MPC')
    rows=[]
    for scenario in cases:
        for seed in args.seeds:
            for name,c in controllers.items():
                m,a=run_case(name,c,scenario,seed,args.seconds,backend=args.backend); rows.append(m)
                np.savetxt(args.out/'traces'/f'{scenario}_{name.replace(" ","_")}_{seed}.csv',a,delimiter=',',header=HEADER,comments='')
                print(f'{scenario:9s} {name:15s} seed={seed} joint RMSE={m["joint_rmse_rad"]:.4f} rad, p95={m["controller_p95_ms"]:.2f} ms',flush=True)
    with (args.out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (args.out/'run_config.json').write_text(json.dumps(dict(backend=args.backend,seeds=args.seeds,seconds=args.seconds,control_dt_s=.02,plant_dt_s=.002,horizon=12,identification_seed=123),indent=2)+'\n')
    from .plot import plots
    plots(args.out)
if __name__=='__main__': main()
