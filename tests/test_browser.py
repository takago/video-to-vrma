import sys
import time
from types import ModuleType, SimpleNamespace
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from video_to_vrma import server as s
from video_to_vrma.input import BrowserVideo, decode_browser_jpeg
from test_core import sample, parse

BASE='/v1/motions/captures'
H={'Authorization':'Bearer secret'}

def jpeg(w=320,h=180):
    a=np.zeros((h,w,3),np.uint8);a[:]=(0,0,255)
    return cv2.imencode('.jpg',a)[1].tobytes()

@pytest.fixture
def client(monkeypatch):
    m=s.Manager();m.loading=False;m.pipeline=object();monkeypatch.setattr(s,'manager',m);monkeypatch.setattr(s,'KEY','secret')
    yield TestClient(s.app),m
    for j in m.jobs.values():
        j.stop.set()
        if j.thread:j.thread.join(3)

def test_source_labels(client,monkeypatch):
    c,m=client
    monkeypatch.setattr(s,'SOURCES',{'camera':'srt://0.0.0.0:9001','ipcam':'rtsp://localhost/a','rtp':'rtp://0.0.0.0:5004'})
    h=c.get(BASE+'/health',headers=H).json()
    assert h['sources']==['camera','ipcam','rtp']
    assert [x['label'] for x in h['source_options']]==['Camera','SRT-stream','RTSP-stream','RTP-stream']
    assert h['source_options'][0]['id']=='browser-camera'
    assert c.get(BASE+'/current').status_code==401
    assert c.get(BASE+'/current',headers=H).json() is None

def test_latest_mailbox_and_producer_lock():
    r=BrowserVideo();o=r.acquire();assert r.acquire() is None
    a=np.zeros((2,2,3),np.uint8);assert r.push(o,a);assert r.push(o,a+1)
    assert r.next(0)[0]==2;assert r.next(2,.01) is None
    r.release(o);assert r.next(0,.01) is None;new=r.acquire();assert not r.push(o,a);assert r.push(new,a)
    r.close();assert not r.push(new,a)

def test_jpeg_validation():
    image=decode_browser_jpeg(jpeg());assert image.shape==(720,1280,3);assert image[360,640,0]>240
    for raw in [b'bad',b'x'*(2*1024*1024+1),jpeg(1921,10)]:
        with pytest.raises(Exception):decode_browser_jpeg(raw)

def test_websocket_auth_and_reconnect(client):
    c,m=client;j=s.Job(s.Start(source='browser-camera'));m.jobs[j.id]=j;path=BASE+'/'+j.id+'/camera'
    with pytest.raises(WebSocketDisconnect) as e:
        with c.websocket_connect(path) as ws:ws.send_json({'api_key':'wrong'});ws.receive_json()
    assert e.value.code==1008
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect(path) as ws:ws.send_bytes(b'wrong');ws.receive_json()
    with c.websocket_connect(path) as ws:
        ws.send_json({'api_key':'secret'});assert ws.receive_json()['type']=='ready'
        ws.send_bytes(jpeg());assert ws.receive_json()['type']=='ack';assert j.browser.next(0,.1)[0]==1
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect(path) as other:other.send_json({'api_key':'secret'});other.receive_json()
        assert e.value.code==1008
    with c.websocket_connect(path) as ws:
        ws.send_json({'api_key':'secret'});assert ws.receive_json()['type']=='ready'
        ws.send_bytes(jpeg());assert ws.receive_json()['type']=='ack';assert j.browser.next(1,.1)[0]==2
    assert c.get(BASE+'/current',headers=H).json()['id']==j.id

def test_invalid_jpeg_closes_socket(client):
    c,m=client;j=s.Job(s.Start(source='browser-camera'));m.jobs[j.id]=j
    with pytest.raises(WebSocketDisconnect) as e:
        with c.websocket_connect(BASE+'/'+j.id+'/camera') as ws:
            ws.send_json({'api_key':'secret'});ws.receive_json();ws.send_bytes(b'not jpeg');ws.receive_json()
    assert e.value.code==1003

def test_browser_to_vrma_with_fake_pose_model(client,monkeypatch):
    c,m=client
    pkg=ModuleType('instanthmr');mod=ModuleType('instanthmr.pipeline');mod.keypoint_box=lambda j,w,h:j
    monkeypatch.setitem(sys.modules,'instanthmr',pkg);monkeypatch.setitem(sys.modules,'instanthmr.pipeline',mod)
    box=np.array([10,10,100,200],np.float32)
    person=SimpleNamespace(bbox=box,cam_trans=np.array([0.,0.,2.]),joints_2d=box,joints_3d_local=sample())
    m.pipeline=SimpleNamespace(detector=lambda img:(box[None,:],np.ones(1)),hmr=SimpleNamespace(predict=lambda *a,**kw:[person]))
    resp=c.post(BASE,headers=H,json={'source':'browser-camera','preview':True,'chunk_duration':.1,'fps':30});assert resp.status_code==202
    jid=resp.json()['id'];j=m.jobs[jid]
    assert c.post(BASE,headers=H,json={'source':'browser-camera'}).status_code==409
    with c.websocket_connect(BASE+'/'+jid+'/camera') as ws:
        ws.send_json({'api_key':'secret'});assert ws.receive_json()['type']=='ready'
        for n in range(8):ws.send_bytes(jpeg());assert ws.receive_json()['type']=='ack';time.sleep(.05)
        deadline=time.monotonic()+2
        while j.frames<3 and time.monotonic()<deadline:time.sleep(.02)
        assert j.frames>=3
        assert c.get(BASE+'/'+jid+'/preview',headers=H).status_code==200
        assert c.post(BASE+'/'+jid+'/stop',headers=H).status_code==200
    j.thread.join(5);assert j.state=='finished';assert j.final
    doc,_=parse(c.get(BASE+'/'+jid+'/file',headers=H).content);assert doc['animations']
    assert any(e['type']=='chunk' for _,e in j.events)
