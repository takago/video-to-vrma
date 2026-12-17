import os, time, threading, uuid, base64, json, hmac, logging, asyncio
from .events import EventLog, events, CaptureEventStream
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException, Depends, Header, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from .input import LatestVideo, BrowserVideo, decode_browser_jpeg
from .rig import Retarget
from .pose_start import StartPose
from .vrma import encode, PoseRecording
from .selection import NearestPerson, depth

MODEL=os.getenv('CAPTURE_MODEL','medium-commercial'); DEVICE=os.getenv('CAPTURE_DEVICE','cuda'); KEY=os.getenv('CAPTURE_API_KEY','')
SOURCES=json.loads(os.getenv('CAPTURE_SOURCES','{"camera":"srt://0.0.0.0:9001?mode=listener&latency=120000"}'))
if not isinstance(SOURCES,dict) or any(not isinstance(v,str) or not v.startswith(('srt://','rtsp://','rtp://','udp://')) for v in SOURCES.values()):raise RuntimeError('Invalid CAPTURE_SOURCES')
BROWSER_SOURCE='browser-camera'
if BROWSER_SOURCE in SOURCES:raise RuntimeError('Reserved source id: browser-camera')

def source_options():
    options=[dict(id=BROWSER_SOURCE,label='Camera',kind='browser')]
    labels={'srt':'SRT-stream','rtsp':'RTSP-stream','rtp':'RTP-stream','udp':'UDP-stream'}
    for name,url in SOURCES.items():
        kind=url.split(':',1)[0];label=labels[kind]
        if sum(v.startswith(kind+':') for v in SOURCES.values())>1:label+=' ('+name+')'
        options.append(dict(id=name,label=label,kind=kind))
    return options

class Start(BaseModel):
    source:str='camera'; fps:int=Field(30,ge=5,le=60); chunk_duration:float=Field(.5,ge=.1,le=5)
    root_motion:bool=False; record:bool=True; max_duration:float=Field(300,ge=0,le=600)
    preview:bool=False
    initialPose:dict|None=None

class Job(EventLog):
    def __init__(self, cfg):
        super().__init__()
        self.start_pose=StartPose(cfg.initialPose)
        self.cfg=cfg;self.id=uuid.uuid4().hex;self.stop=threading.Event();self.state='waiting';self.final=None;self.error=None;self.frames=0;self.dropped=0;self.jpeg=None;self.joints=None;self.rotations=None;self.root=None;self.fps=0.;self.thread=None;self.person_depth=None;self.candidates=0;self.person_switches=0
        self.browser=BrowserVideo() if cfg.source==BROWSER_SOURCE else None
    def chunk(self, frames):
        if len(frames)<2:return
        self.emit('chunk',start=frames[0][0],end=frames[-1][0],vrma_base64=base64.b64encode(encode(frames)).decode())
    def run(self, pipeline):
        cfg=self.cfg;chunk=[];t0=None;last=None;started=time.monotonic();reader=None;seq=0;last_frame=started;last_pose=None;count=0;last_time=None;elapsed=0.0;reconnect=False
        error = None
        try:
            all_frames=PoseRecording()
            # Reset per-source temporal state without loading model weights again.
            pipeline._frame=0;pipeline._boxes=np.zeros((0,4),np.float32);pipeline._scores=np.zeros(0,np.float32)
            from instanthmr.pipeline import keypoint_box
            # Disable upstream filtering across candidates; Retarget smooths the chosen person only.
            pipeline.hmr.pose_filter=None
            selector=NearestPerson(scan_interval=float(os.getenv('CAPTURE_DEPTH_INTERVAL','0.5')),switch_delay=float(os.getenv('CAPTURE_SWITCH_DELAY','1.0')),depth_margin=float(os.getenv('CAPTURE_DEPTH_MARGIN','0.2')),lost_timeout=float(os.getenv('CAPTURE_LOST_TIMEOUT','1.0')),detector_stride=int(os.getenv('CAPTURE_STRIDE','3')))
            self.emit('meta',id=self.id,model=MODEL,format='vrma_base64',fps=cfg.fps,chunk_duration=cfg.chunk_duration)
            while not self.stop.is_set() and (cfg.max_duration==0 or time.monotonic()-started<cfg.max_duration):
                if reader is None:
                    reader=self.browser or LatestVideo(SOURCES[cfg.source],1280,720,cfg.fps).start();seq=0;last_frame=time.monotonic()
                    pipeline._frame=0;pipeline._boxes=np.zeros((0,4),np.float32);pipeline._scores=np.zeros(0,np.float32)
                    selector.reset();ret=Retarget(cfg.root_motion);last_pose=None
                sample=reader.next(seq,.25)
                if sample is None:
                    if self.browser:
                        if seq and time.monotonic()-last_frame>2 and self.state!='waiting':
                            self.state='waiting';self.person_depth=None;self.candidates=0;reconnect=True
                            selector.reset();ret=Retarget(cfg.root_motion);last_pose=None
                    elif reader.closed or ((seq>0 or SOURCES[cfg.source].startswith('rtsp:')) and time.monotonic()-last_frame>10):
                        # Initial listener may wait indefinitely until the user sends video.
                        logging.info('Video reader ended or stalled; reconnecting source %s',cfg.source)
                        reader.close();reader=None;self.state='waiting';self.person_depth=None;self.candidates=0;reconnect=True;self.stop.wait(.5)
                    continue
                s,t,img=sample;self.dropped+=max(0,s-seq-1);seq=s;last_frame=time.monotonic();self.state='running'
                result=selector.step(pipeline,img,t,keypoint_box);self.candidates=result.candidates
                if cfg.preview and count%3==0:
                    ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(cv2.resize(img,(640,360)),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,75]);self.jpeg=jpeg.tobytes() if ok else None
                count+=1
                if result.person is not None:
                    person=result.person;d=depth(person);self.person_depth=d if np.isfinite(d) else None
                    if result.changed:
                        self.person_switches+=1;self.emit('person_switched',depth_m=self.person_depth);ret=Retarget(cfg.root_motion);last_pose=None
                    try:q,root=ret.frame(person.joints_3d_local,person.cam_trans)
                    except ValueError:continue
                    last_pose=(q,root);self.joints=(person.joints_3d_local*[1,-1,-1]).tolist()
                else:
                    self.person_depth=None
                    if last_pose is None:continue
                    q,root=last_pose
                if t0 is None:t0=t
                if last_time is not None:
                    dt=t-last_time
                    if reconnect:
                        self.emit('discontinuity',reason='video_reconnected',paused_seconds=round(dt,3));dt=1/cfg.fps
                    elapsed+=max(dt,1e-5)
                reconnect=False;last_time=t
                if last is not None and elapsed<=last:continue
                q,root=self.start_pose.apply(elapsed,q,root)
                self.rotations={k:v.tolist() for k,v in q.items()};self.root=root.tolist()
                f=(elapsed,q,root);last=elapsed;chunk.append(f)
                if cfg.record:all_frames.append(f)
                self.frames+=1;self.fps=(self.frames-1)/max(.001,t-t0)
                if elapsed-chunk[0][0]>=cfg.chunk_duration-1e-6:
                    self.chunk(chunk);chunk=[f]
            if len(chunk)>1:self.chunk(chunk)
            if all_frames:self.final=all_frames.encode()
        except Exception:
            logging.exception('capture failed')
            error = 'Capture failed; inspect server logs'
        finally:
            # Close each distinct reader once, even if the other one fails.
            for source in (reader, self.browser if self.browser is not reader else None):
                if source is not None:
                    try:
                        source.close()
                    except Exception:
                        logging.exception('capture source cleanup failed')
                        error = error or 'Capture cleanup failed; inspect server logs'
            self.finish(error)
    def status(self):return dict(id=self.id,source=self.cfg.source,capture_fps=self.cfg.fps,state=self.state,stopping=self.stop.is_set() and self.state not in ('finished','failed'),camera_connected=bool(self.browser and self.browser.owner is not None),frames=self.frames,dropped=self.dropped,fps=round(self.fps,1),recorded=self.final is not None,error=self.error,person_depth_m=self.person_depth,candidates=self.candidates,person_switches=self.person_switches)

class Manager:
    def __init__(self):self.pipeline=None;self.error=None;self.jobs={};self.lock=threading.Lock();self.loading=True;self.closing=False
    def load(self):
        try:
            if MODEL!='medium-commercial' and os.getenv('ALLOW_NONCOMMERCIAL')!='1':raise RuntimeError('Explicit opt-in required for non-commercial weights')
            from instanthmr import PosePipeline
            pipeline=PosePipeline(MODEL,fit=int(os.getenv('CAPTURE_FIT','1')),device=DEVICE,detector=os.getenv('CAPTURE_DETECTOR','nano'),max_persons=int(os.getenv('CAPTURE_MAX_PERSONS','4')),detector_stride=int(os.getenv('CAPTURE_STRIDE','3')),pose_filter=None)
            if DEVICE in ('cuda','tensorrt') and pipeline.hmr.provider=='CPUExecutionProvider':raise RuntimeError('GPU provider not available')
            with self.lock:
                if not self.closing:
                    self.pipeline=pipeline
                    self.error=None
        except Exception:
            with self.lock:
                self.pipeline=None;self.error='Model initialization failed; inspect server logs'
            logging.exception('model initialization failed')
        finally:
            with self.lock:
                self.loading=False
    def start(self,cfg):
        with self.lock:
            if self.closing or self.pipeline is None:raise HTTPException(503,'Model not ready')
            if cfg.record and cfg.max_duration==0:raise HTTPException(400,'Unlimited capture requires record=false')
            if cfg.source not in SOURCES and cfg.source!=BROWSER_SOURCE:raise HTTPException(400,'Unknown source')
            if any(j.thread and j.thread.is_alive() for j in self.jobs.values()):raise HTTPException(409,'Only one active capture is supported')
            self.jobs.clear() # bounded memory: only latest capture retained
            j=Job(cfg);self.jobs[j.id]=j;j.thread=threading.Thread(target=j.run,args=(self.pipeline,),daemon=True);j.thread.start();return j
    def current(self):
        with self.lock:return next(iter(self.jobs.values()),None)
    def get(self,id):
        with self.lock:
            j=self.jobs.get(id)
        if j is None:raise HTTPException(404,'Unknown capture')
        return j
    def shutdown(self):
        with self.lock:
            self.closing = True
            jobs = list(self.jobs.values())
        for job in jobs:
            job.stop.set()
        for job in jobs:
            if job.thread:
                job.thread.join(timeout=15)
                if job.thread.is_alive():
                    logging.warning('Capture worker did not stop within shutdown timeout')
manager=Manager()
@asynccontextmanager
async def lifespan(app):
    if not KEY:raise RuntimeError('Set CAPTURE_API_KEY before startup')
    threading.Thread(target=manager.load,daemon=True).start()
    try:
        yield
    finally:
        await asyncio.to_thread(manager.shutdown)
app=FastAPI(title='video-to-vrma',version='0.2.0',lifespan=lifespan)
def auth(authorization:str=Header(default='')):
    if not KEY or not hmac.compare_digest(authorization.encode(),('Bearer '+KEY).encode()):raise HTTPException(401,'Invalid API key')
@app.get('/livez')
def live():return {'status':'ok'}
@app.get('/capture-ui',response_class=HTMLResponse)
def ui():return Path(__file__).with_name('ui.html').read_text()
@app.get('/capture-ui/viewer.js')
def viewer():
    p=Path(__file__).with_name('viewer.js')
    if not p.exists():raise HTTPException(404,'VRM viewer not built')
    return Response(p.read_bytes(),media_type='text/javascript')
@app.get('/capture-ui/milo.vrm')
def sample_avatar():
    p=Path(__file__).with_name('milo.vrm')
    if not p.is_file():raise HTTPException(404,'Milo not installed; run tools/fetch-milo.py or rebuild Docker')
    return FileResponse(p,media_type='model/gltf-binary',headers={'Cache-Control':'no-cache'})
@app.get('/v1/motions/captures/health',dependencies=[Depends(auth)])
def health():return {'ready':manager.pipeline is not None,'loading':manager.loading,'model':MODEL,'device':DEVICE,'error':manager.error,'sources':list(SOURCES),'source_options':source_options()}
@app.post('/v1/motions/captures',dependencies=[Depends(auth)],status_code=202)
def start(cfg:Start):
    try:return manager.start(cfg).status()
    except ValueError as exc:raise HTTPException(422,"Invalid initialPose") from exc
@app.get('/v1/motions/captures/current',dependencies=[Depends(auth)])
def current():
    j=manager.current();return j.status() if j else None
@app.get('/v1/motions/captures/{id}',dependencies=[Depends(auth)])
def status(id:str):return manager.get(id).status()
@app.post('/v1/motions/captures/{id}/stop',dependencies=[Depends(auth)])
def stop(id:str):j=manager.get(id);j.stop.set();return j.status()
@app.get('/v1/motions/captures/{id}/preview',dependencies=[Depends(auth)])
def preview(id:str):
    j=manager.get(id)
    if j.jpeg is None:raise HTTPException(404,'No preview')
    return Response(j.jpeg,media_type='image/jpeg',headers={'Cache-Control':'no-store'})
@app.get('/v1/motions/captures/{id}/pose',dependencies=[Depends(auth)])
def pose(id:str):
    j=manager.get(id);return {'joints':j.joints,'rotations':j.rotations,'root':j.root,**j.status()}
@app.get('/v1/motions/captures/{id}/file',dependencies=[Depends(auth)])
def file(id:str):
    j=manager.get(id)
    if j.final is None:raise HTTPException(409,'Recording unavailable')
    return Response(j.final,media_type='model/gltf-binary',headers={'Content-Disposition':'attachment; filename="capture.vrma"','Cache-Control':'no-store'})
@app.get('/v1/motions/captures/{id}/stream',dependencies=[Depends(auth)])
def stream(id:str):return CaptureEventStream(events(manager.get(id)),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})


@app.websocket('/v1/motions/captures/{id}/camera')
async def browser_camera(ws:WebSocket,id:str):
    # No credential in the URL or access log. Authenticate the first message.
    await ws.accept()
    owner=None;reader=None
    try:
        try:
            message=await asyncio.wait_for(ws.receive(),5)
            if message['type']=='websocket.disconnect':return
            hello=json.loads(message.get('text') or '')
        except (ValueError,TypeError,asyncio.TimeoutError):
            await ws.close(1008,'Authentication required');return
        token=hello.get('api_key','') if isinstance(hello,dict) else ''
        if not KEY or not isinstance(token,str) or not hmac.compare_digest(token.encode(),KEY.encode()):
            await ws.close(1008,'Invalid API key');return
        j=manager.jobs.get(id)
        if j is None or j.browser is None or j.stop.is_set() or j.state in ('finished','failed'):
            await ws.close(1008,'No active camera capture');return
        reader=j.browser;owner=reader.acquire()
        if owner is None:
            await ws.close(1008,'Camera already connected');return
        await ws.send_json({'type':'ready'})
        last=0.0
        while not j.stop.is_set() and not reader.closed:
            try:message=await asyncio.wait_for(ws.receive(),2)
            except asyncio.TimeoutError:continue
            if message['type']=='websocket.disconnect':return
            data=message.get('bytes')
            if data is None or len(data)>2*1024*1024:
                await ws.close(1009,'Expected JPEG up to 2 MiB');return
            now=time.monotonic()
            if now-last>=0.9/j.cfg.fps:
                try:img=await asyncio.to_thread(decode_browser_jpeg,data)
                except Exception:
                    await ws.close(1003,'Invalid JPEG or dimensions');return
                if not reader.push(owner,img):break
                last=now
            # ACK bounds the browser to one in-flight frame.
            await ws.send_json({'type':'ack'})
        await ws.close(1000)
    except (WebSocketDisconnect,RuntimeError):pass
    finally:
        if reader is not None and owner is not None:reader.release(owner)
