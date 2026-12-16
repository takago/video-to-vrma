import numpy as np
from types import SimpleNamespace
from video_to_vrma.selection import NearestPerson

A=[0,0,20,50]; B=[50,0,70,50]
class Fake:
    def __init__(self):
        self.boxes=[A,B]; self.z=[2.,3.]; self.calls=[]; self.hmr=SimpleNamespace(predict=self.predict)
    def detector(self,img):return np.array(self.boxes),np.ones(len(self.boxes))
    def predict(self,img,boxes,scores,timestamp):
        self.calls.append(len(boxes))
        return [SimpleNamespace(bbox=b,cam_trans=[0,0,self.z[self.boxes.index(list(b))]],joints_2d=b) for b in boxes]

def step(s,p,t):return s.step(p,np.zeros((100,100,3)),t,lambda j,w,h:j)

def test_nearest_and_single_between_scans():
    p=Fake();s=NearestPerson();assert step(s,p,0).person.bbox.tolist()==A
    assert step(s,p,.1).person.bbox.tolist()==A;assert p.calls==[2,1]

def test_delay_and_margin():
    p=Fake();s=NearestPerson();step(s,p,0);p.z=[2,1.9]
    assert not step(s,p,.5).changed;p.z=[2,1.]
    assert not step(s,p,1.).changed;assert not step(s,p,1.5).changed
    r=step(s,p,2.);assert r.changed and r.person.bbox.tolist()==B

def test_lost_and_invalid():
    p=Fake();s=NearestPerson();step(s,p,0);p.boxes=[B];p.z=[1.]
    assert step(s,p,.5).person is None
    assert step(s,p,1.).changed
    s.reset();p.z=[-1.];assert step(s,p,2.).person is None

def test_order_change():
    p=Fake();s=NearestPerson();step(s,p,0);p.boxes=[B,A];p.z=[3.,2.]
    assert step(s,p,.5).person.bbox.tolist()==A
