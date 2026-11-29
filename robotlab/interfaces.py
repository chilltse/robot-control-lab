"""Backend contract: state [q1,q2,dq1,dq2], effort in Nm, disturbance in Nm."""
from typing import Protocol
import numpy as np
from .dynamics import rk4

LIMIT=np.array([7.0,3.0])
class Robot(Protocol):
    def read(self) -> np.ndarray: ...
    def step(self, effort: np.ndarray, disturbance: np.ndarray) -> None: ...

class AnalyticalRobot:
    def __init__(self,params,x,dt=0.02,substeps=10):
        self.params=params; self.x=np.array(x,dtype=float); self.dt=dt; self.substeps=substeps
    def read(self): return self.x.copy()
    def step(self,effort,disturbance):
        effort=np.clip(effort,-LIMIT,LIMIT)
        for _ in range(self.substeps):
            self.x=rk4(self.x,effort+disturbance,self.params,self.dt/self.substeps)

class MujocoRobot:
    """Optional MuJoCo plant for nominal-parameter cross-check; no physical hardware."""
    def __init__(self,path,x,dt=0.02):
        import mujoco
        self.mj=mujoco; self.model=mujoco.MjModel.from_xml_path(str(path)); self.data=mujoco.MjData(self.model)
        self.data.qpos[:]=x[:2]; self.data.qvel[:]=x[2:]; mujoco.mj_forward(self.model,self.data)
        self.substeps=round(dt/self.model.opt.timestep)
        if not np.isclose(self.substeps*self.model.opt.timestep,dt): raise ValueError('incompatible step')
    def read(self): return np.r_[self.data.qpos.copy(),self.data.qvel.copy()]
    def step(self,effort,disturbance):
        self.data.ctrl[:]=np.clip(effort,-LIMIT,LIMIT); self.data.qfrc_applied[:]=disturbance
        for _ in range(self.substeps): self.mj.mj_step(self.model,self.data)
