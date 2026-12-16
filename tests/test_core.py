import json,struct
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from video_to_vrma.rig import BONES,Retarget,swing
from video_to_vrma.vrma import encode

def sample():
    j=np.zeros((70,3));j[9]=[.1,0,0];j[10]=[-.1,0,0];j[5]=[.18,.48,0];j[6]=[-.18,.48,0];j[7]=[.46,.48,0];j[8]=[-.46,.48,0];j[62]=[.71,.48,0];j[41]=[-.71,.48,0];j[11]=[.1,-.42,0];j[12]=[-.1,-.42,0];j[13]=[.1,-.84,0];j[14]=[-.1,-.84,0];j[17]=[.1,-.89,-.03];j[20]=[-.1,-.89,-.03];j[15]=[.1,-.89,.11];j[18]=[-.1,-.89,.11];j[3]=[.07,.73,0];j[4]=[-.07,.73,0];j[69]=[0,.6,0]
    for s,base,wrist in [(1,42,62),(-1,21,41)]:
        for f in range(5):
            for k in range(4):j[base+4*f+k]=j[wrist]+[s*(.07+.025*(3-k)),0,.04-.02*f]
    return j*[1,-1,-1]

def parse(b):
    magic,version,total=struct.unpack_from('<4sII',b);assert (magic,version,total)==(b'glTF',2,len(b));n,typ=struct.unpack_from('<I4s',b,12);assert typ==b'JSON';doc=json.loads(b[20:20+n]);size,typ=struct.unpack_from('<I4s',b,20+n);assert typ==b'BIN\0';data=b[28+n:];assert len(data)==size;return doc,data

def test_t_pose():
    q,root=Retarget(smooth=1).frame(sample(),[0,0,2]);assert set(q)==set(BONES);assert np.allclose(root,[0,.95,0]);
    for name in ('hips','chest','head','leftUpperArm','rightLowerArm','leftUpperLeg','rightFoot','leftHand','rightHand'):assert np.allclose(R.from_quat(q[name]).as_matrix(),np.eye(3),atol=1e-6),name

def test_root_modes():
    for mode in (False,True):
        ret=Retarget(mode,smooth=1);ret.frame(sample(),[0,0,2]);_,root=ret.frame(sample(),[.5,-.2,2.5]);assert np.allclose(root,[.5 if mode else 0,1.15,-.5 if mode else 0])

def test_glb_tracks_and_chunks():
    ret=Retarget();q,r=ret.frame(sample(),[0,0,2]);j=sample();j[7]=[.18,-.75,0];q2,r2=ret.frame(j,[0,0,2]);frames=[(0,q,r),(.5,q2,r2),(1,q,r)]
    doc,bin=parse(encode(frames));assert doc['extensions']['VRMC_vrm_animation']['specVersion']=='1.0';a=doc['animations'][0];assert len(a['channels'])==len(BONES)+1
    def arr(i):
        ac=doc['accessors'][i];view=doc['bufferViews'][ac['bufferView']];return np.frombuffer(bin,dtype='<f4',offset=view['byteOffset'],count=view['byteLength']//4)
    for ch in a['channels']:
        s=a['samplers'][ch['sampler']];assert np.allclose(arr(s['input']),[0,.5,1]);v=arr(s['output']);
        if ch['target']['path']=='rotation':assert np.allclose(np.linalg.norm(v.reshape(-1,4),axis=1),1)
    for f in (frames[:2],frames[1:]):parse(encode(f))

def test_swing_antiparallel():assert np.allclose(swing([1,0,0],[-1,0,0]).apply([1,0,0]),[-1,0,0])
def test_invalid():
    with pytest.raises(ValueError):Retarget().frame(np.zeros((3,3)),[0,0,0])
    with pytest.raises(ValueError):encode([])

def test_api_auth_and_source(monkeypatch):
    from video_to_vrma import server as s
    from fastapi.testclient import TestClient
    monkeypatch.setattr(s,'KEY','secret');monkeypatch.setattr(s.manager,'pipeline',object());c=TestClient(s.app);h={'Authorization':'Bearer secret'}
    assert c.get('/v1/motions/captures/health').status_code==401
    assert c.get('/v1/motions/captures/health',headers=h).json()['ready']
    assert c.post('/v1/motions/captures',headers=h,json={'source':'file:///etc/passwd'}).status_code==400
    assert c.post('/v1/motions/captures',headers=h,json={'max_duration':0}).status_code==400
    assert c.get('/v1/motions/captures/missing',headers=h).status_code==404

def test_events():
    from video_to_vrma.server import Job,Start,events
    import asyncio
    j=Job(Start());j.emit('meta');j.finish()
    async def collect():
        return [line async for line in events(j)]
    assert asyncio.run(collect())[-1]=='data: [DONE]\n\n'
