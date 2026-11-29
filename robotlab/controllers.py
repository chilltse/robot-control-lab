"""Gravity-compensated PD and locally linearized, box-constrained MPC."""
import numpy as np
from scipy.optimize import lsq_linear
from .dynamics import bias, inverse, derivative
from .interfaces import LIMIT

def reference(t):
    w=np.array([1.3,1.7]); amp=np.array([.5,.6]); phase=np.array([0.,.4]); z=w*t+phase
    return amp*np.sin(z),amp*w*np.cos(z),-amp*w*w*np.sin(z)

class PD:
    def __init__(self,p): self.p=p
    def __call__(self,x,t,dt):
        q,v,_=reference(t)
        return np.clip(bias(x[:2],np.zeros(2),self.p)+np.array([10.,5.])*(q-x[:2])+np.array([1.8,.65])*(v-x[2:]),-LIMIT,LIMIT)

class MPC:
    def __init__(self,p,horizon=12):
        self.p=p; self.H=horizon
        self.W=np.tile(np.sqrt([80,80,2,2]),horizon)
        self.R=np.tile(np.sqrt([.12,.12]),horizon)
    def __call__(self,x,t,dt):
        p=self.p; H=self.H
        q,v,a=reference(t); u0=np.clip(inverse(q,v,a,p),-LIMIT,LIMIT)
        f=derivative(x,u0,p); eps=1e-5; I=np.eye(4); J=np.eye(2)
        Ac=np.column_stack([(derivative(x+eps*e,u0,p)-derivative(x-eps*e,u0,p))/(2*eps) for e in I])
        Bc=np.column_stack([(derivative(x,u0+eps*e,p)-derivative(x,u0-eps*e,p))/(2*eps) for e in J])
        # Second-order Taylor discretization of the frozen affine model.
        A=I+dt*Ac+0.5*dt*dt*Ac@Ac; B=(dt*I+0.5*dt*dt*Ac)@Bc
        c=(dt*I+0.5*dt*dt*Ac)@(f-Ac@x-Bc@u0)
        S=np.zeros((4*H,2*H)); free=np.empty(4*H); base=x.copy(); P=np.zeros((4,2*H))
        target=[]; feed=[]
        for k in range(H):
            base=A@base+c; P=A@P; P[:,2*k:2*k+2]+=B
            free[4*k:4*k+4]=base; S[4*k:4*k+4]=P
            q,v,a=reference(t+(k+1)*dt); target.extend(np.r_[q,v]); feed.extend(inverse(q,v,a,p))
        L=np.vstack([self.W[:,None]*S,np.diag(self.R)])
        y=np.r_[self.W*(np.array(target)-free),self.R*np.array(feed)]
        bounds=np.tile(LIMIT,H); sol=np.linalg.solve(L.T@L,L.T@y)
        if np.any(np.abs(sol)>bounds):
            result=lsq_linear(L,y,bounds=(-bounds,bounds),tol=1e-6,max_iter=50)
            if not result.success: raise RuntimeError('MPC solver failed')
            sol=result.x
        return np.clip(sol[:2],-LIMIT,LIMIT)
