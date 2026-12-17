import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .rig import BONES

class StartPose:
    def __init__(self, pose, duration=.35):
        self.pose=pose;self.duration=duration;self.first=None
        if pose is None:return
        if not isinstance(pose,dict) or set(pose)!={'rotations','hipsOffset'}:raise ValueError('Invalid initialPose')
        self.rot={}
        for name,q in pose['rotations'].items():
            q=np.asarray(q,dtype=float)
            if q.shape!=(4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>.01:raise ValueError('Invalid initialPose quaternion')
            if name in BONES:self.rot[name]=q/np.linalg.norm(q)
        self.offset=np.asarray(pose['hipsOffset'],dtype=float)
        if self.offset.shape!=(3,) or not np.isfinite(self.offset).all() or not -.9<=self.offset[1]<=2:raise ValueError('Invalid initialPose offset')
    def apply(self,t,q,root):
        if self.pose is None:return q,root
        if self.first is None:self.first=t
        a=np.clip((t-self.first)/self.duration,0,1);a=float(a*a*(3-2*a))
        if a>=1:return q,root
        r={b:Slerp([0,1],Rotation.from_quat([self.rot[b],v]))([a]).as_quat()[0] if b in self.rot else v for b,v in q.items()}
        start=root.copy();start[1]=.95+self.offset[1]*.95/.9
        return r,start*(1-a)+root*a
