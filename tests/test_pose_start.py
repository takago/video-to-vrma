import numpy as np
from video_to_vrma.pose_start import StartPose
from video_to_vrma.rig import BONES

def test_start_and_end():
    q={b:np.array([0,0,0,1.]) for b in BONES};p={'rotations':{'leftUpperArm':[0,0,1.,0]},'hipsOffset':[0,-.3,0]}
    a=StartPose(p);root=np.array([0,.95,0]);start,r=a.apply(0,q,root)
    assert np.allclose(start['leftUpperArm'],p['rotations']['leftUpperArm'])
    assert r[1]<root[1]
    middle,_=a.apply(.175,q,root);assert np.isclose(abs(middle['leftUpperArm'][3]),2**-.5)
    end,r=a.apply(.35,q,root);assert np.allclose(end['leftUpperArm'],q['leftUpperArm']);assert np.allclose(r,root)
