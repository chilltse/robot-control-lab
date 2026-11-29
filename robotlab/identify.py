"""Physics-informed identification using measured state transitions and applied effort."""
import numpy as np
from .dynamics import Params, physical, rk4, regressor, mass, derivative
from .interfaces import LIMIT

def collect(p,seed,episodes=8,steps=240,dt=.004):
    rng=np.random.default_rng(seed); rows=[]; torques=[]; transitions=[]
    for _ in range(episodes):
        x=rng.uniform(-.5,.5,4); phase=rng.uniform(0,2*np.pi,(3,2)); amp=np.array([1.4,.7])
        for k in range(steps):
            t=k*dt; u=np.clip((np.sin(np.array([3.,7.,11.])[:,None]*t+phase).sum(axis=0))*amp-.4*x[2:],-LIMIT,LIMIT)
            nxt=rk4(x,u,p,dt)
            mid=(x+nxt)/2; acc=(nxt[2:]-x[2:])/dt
            rows.append(regressor(mid[:2],mid[2:],acc)); torques.append(u); transitions.append((x.copy(),u.copy(),nxt.copy()))
            x=nxt
    return np.vstack(rows),np.concatenate(torques),transitions

def fit(p,seed=123):
    Y,u,train=collect(p,seed); theta,_,rank,_=np.linalg.lstsq(Y,u,rcond=None)
    if rank!=7: raise RuntimeError('identification lacks excitation')
    est=Params(*theta)
    if min(np.linalg.eigvalsh(mass([0,q],est)).min() for q in np.linspace(-np.pi,np.pi,100))<=0 or min(est.d1,est.d2)<0:
        raise RuntimeError('unphysical estimate')
    _,_,test=collect(p,seed+1,episodes=3)
    def rmse(model):
        e=np.array([rk4(x,u,model,.004)-n for x,u,n in test]); return float(np.sqrt(np.mean(e[:,2:]**2)))
    report={'train_transitions':len(train),'heldout_transitions':len(test),'rank':int(rank),'condition_number':float(np.linalg.cond(Y)),
            'nominal_velocity_prediction_rmse_rad_s':rmse(physical()),'identified_velocity_prediction_rmse_rad_s':rmse(est),
            'estimated_parameters':theta.tolist(),'true_sim_parameters':p.array().tolist()}
    return est,report
