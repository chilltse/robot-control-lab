import numpy as np
from robotlab.dynamics import physical,mass,inverse,derivative,regressor,rk4,fk
from robotlab.controllers import PD,MPC,reference
from robotlab.identify import fit
from robotlab.interfaces import AnalyticalRobot,LIMIT

def test_dynamics_and_regressor():
    p=physical(); q=np.array([.4,-.2]); v=np.array([.7,-.3]); a=np.array([2.,-3.]); u=inverse(q,v,a,p)
    assert np.allclose(regressor(q,v,a)@p.array(),u)
    assert np.allclose(derivative(np.r_[q,v],u,p)[2:],a)
    for t in np.linspace(-np.pi,np.pi,20): assert np.linalg.eigvalsh(mass([0,t],p)).min()>0

def test_rest_and_fk():
    p=physical(); assert np.allclose(rk4(np.zeros(4),np.zeros(2),p,.002),0); assert np.allclose(fk([0,0]),[0,-.7])

def test_controllers_and_backend():
    q,v,_=reference(0); x=np.r_[q,v]; r=AnalyticalRobot(physical(),x)
    for c in [PD(physical()),MPC(physical())]:
        u=c(x,0,.02); assert np.all(np.isfinite(u)); assert np.all(np.abs(u)<=LIMIT); r.step(u,np.zeros(2)); assert np.all(np.isfinite(r.read()))

def test_identification_heldout():
    p=physical(1.25,1.5); est,r=fit(p); assert r['rank']==7
    assert r['identified_velocity_prediction_rmse_rad_s']<r['nominal_velocity_prediction_rmse_rad_s']
    assert np.allclose(est.array(),p.array(),rtol=.03,atol=.003)

def test_optional_mujoco():
    import pytest
    pytest.importorskip('mujoco')
    from pathlib import Path
    from robotlab.interfaces import MujocoRobot
    x=np.array([.3,-.2,.1,.2]); u=np.array([.4,-.1]); d=np.array([.05,0.])
    a=AnalyticalRobot(physical(),x); b=MujocoRobot(Path(__file__).resolve().parents[1]/'models/two_link.xml',x)
    a.step(u,d); b.step(u,d); assert np.allclose(a.read(),b.read(),atol=2e-4)
