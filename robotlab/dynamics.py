"""Planar rigid-body dynamics, q=0 hanging down; SI units throughout."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Params:
    # Composite inertial parameters A, B, D; gravity G1,G2; viscous friction.
    A: float; B: float; D: float; G1: float; G2: float; d1: float; d2: float
    def array(self): return np.array([self.A,self.B,self.D,self.G1,self.G2,self.d1,self.d2])

def physical(m2=0.8, friction=1.0):
    m1,L1,L2,g=1.0,0.4,0.3,9.81
    l1,l2=L1/2,L2/2
    I1,I2=m1*L1**2/12,m2*L2**2/12
    return Params(I1+I2+m1*l1**2+m2*(L1**2+l2**2),m2*L1*l2,I2+m2*l2**2,
                  (m1*l1+m2*L1)*g,m2*l2*g,0.06*friction,0.04*friction)

def mass(q,p):
    b=p.B*np.cos(q[1]); return np.array([[p.A+2*b,p.D+b],[p.D+b,p.D]])

def bias(q,v,p):
    h=p.B*np.sin(q[1]); a,b=v
    return np.array([-h*(2*a*b+b*b)+p.G1*np.sin(q[0])+p.G2*np.sin(q.sum())+p.d1*a,
                     h*a*a+p.G2*np.sin(q.sum())+p.d2*b])

def inverse(q,v,acc,p): return mass(q,p)@acc+bias(q,v,p)

def derivative(x,u,p):
    return np.r_[x[2:],np.linalg.solve(mass(x[:2],p),u-bias(x[:2],x[2:],p))]

def rk4(x,u,p,dt):
    k1=derivative(x,u,p); k2=derivative(x+dt*k1/2,u,p)
    k3=derivative(x+dt*k2/2,u,p); k4=derivative(x+dt*k3,u,p)
    return x+dt*(k1+2*k2+2*k3+k4)/6

def fk(q):
    a,b=q; return np.array([0.4*np.sin(a)+0.3*np.sin(a+b),-0.4*np.cos(a)-0.3*np.cos(a+b)])

def regressor(q,v,a): # q关节角度，v关节角速度，a关节加速度
    # 输出动力学参数前面各自的『系数』
    """Y(q,dq,ddq) such that tau=Y @ [A,B,D,G1,G2,d1,d2]."""
    c,s=np.cos(q[1]),np.sin(q[1]); z=np.sin(q.sum()); v1,v2=v; a1,a2=a
    return np.array([[a1,2*c*a1+c*a2-s*(2*v1*v2+v2*v2),a2,np.sin(q[0]),z,v1,0],
                     [0,c*a1+s*v1*v1,a1+a2,0,z,0,v2]])
