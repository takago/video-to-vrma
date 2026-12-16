"""FFmpeg reader with a single latest-frame slot and watchdog."""
import logging, subprocess, threading, time
import numpy as np

class LatestVideo:
    def __init__(self,url,w,h,fps):
        self.url=url;self.w=w;self.h=h;self.fps=fps;self.cv=threading.Condition();self.frame=None;self.seq=0;self.closed=False;self.proc=None;self.thread=None;self._close_lock=threading.Lock()
    def start(self):
        args=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-fflags','nobuffer','-flags','low_delay','-probesize','32768','-analyzeduration','1000000']
        if self.url.startswith('rtsp:'):args+=['-rtsp_transport','tcp']
        args+=['-i',self.url,'-an','-sn','-vf',f'fps={self.fps},scale={self.w}:{self.h}:force_original_aspect_ratio=decrease,pad={self.w}:{self.h}:(ow-iw)/2:(oh-ih)/2','-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1']
        self.proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=None,bufsize=0)
        self.thread=threading.Thread(target=self._read,daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.thread = None
            self.close()
            raise
        return self
    def _read(self):
        size=self.w*self.h*3
        try:
            while not self.closed:
                data=bytearray(size);mv=memoryview(data);off=0
                while off<size:
                    n=self.proc.stdout.readinto(mv[off:])
                    if not n:return
                    off+=n
                with self.cv:
                    if self.closed: return
                    self.seq+=1;self.frame=(self.seq,time.monotonic(),np.frombuffer(data,np.uint8).reshape(self.h,self.w,3));self.cv.notify_all()
        except OSError:
            if not self.closed:
                logging.exception('FFmpeg frame read failed')
        finally:
            with self.cv:self.closed=True;self.cv.notify_all()
    def next(self,seq,timeout=1):
        with self.cv:
            self.cv.wait_for(lambda:self.closed or self.seq>seq,timeout)
            return self.frame if self.seq>seq else None
    def close(self):
        with self._close_lock:
            with self.cv:
                self.closed = True
                self.frame = None
                self.cv.notify_all()
            proc = self.proc
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2)
                if self.thread:
                    self.thread.join(timeout=2)
                    if self.thread.is_alive():
                        raise RuntimeError('FFmpeg reader did not stop')
            finally:
                if proc.poll() is not None:
                    proc.stdout.close()
                    self.proc = None


class BrowserVideo:
    """One producer, latest-frame mailbox; no unbounded video queue."""
    def __init__(self,w=1280,h=720):
        self.w=w;self.h=h;self.cv=threading.Condition();self.seq=0;self.frame=None
        self.closed=False;self.owner=None
    def acquire(self):
        with self.cv:
            if self.closed or self.owner is not None:return None
            self.owner=object();return self.owner
    def release(self,owner):
        with self.cv:
            if self.owner is owner:self.owner=None;self.frame=None;self.cv.notify_all()
    def push(self,owner,img):
        with self.cv:
            if self.closed or self.owner is not owner:return False
            self.seq+=1;self.frame=(self.seq,time.monotonic(),img);self.cv.notify_all();return True
    def next(self,seq,timeout=1):
        with self.cv:
            self.cv.wait_for(lambda:self.closed or (self.frame is not None and self.seq>seq),timeout)
            return self.frame if self.frame is not None and self.seq>seq else None
    def close(self):
        with self.cv:
            self.closed=True;self.owner=None;self.frame=None;self.cv.notify_all()


def decode_browser_jpeg(data,w=1280,h=720):
    """Check encoded size and dimensions before allocating decoded pixels."""
    import io
    import cv2
    from PIL import Image
    if not 0<len(data)<=2*1024*1024:raise ValueError('JPEG size limit exceeded')
    with Image.open(io.BytesIO(data),formats=['JPEG']) as image:
        iw,ih=image.size
        if not (0<iw<=1920 and 0<ih<=1080):raise ValueError('JPEG dimensions exceed 1920x1080')
    bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:raise ValueError('Invalid JPEG')
    ih,iw=bgr.shape[:2];scale=min(w/iw,h/ih)
    nw,nh=max(1,round(iw*scale)),max(1,round(ih*scale))
    resized=cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    result=np.zeros((h,w,3),np.uint8);x=(w-nw)//2;y=(h-nh)//2
    result[y:y+nh,x:x+nw]=cv2.cvtColor(resized,cv2.COLOR_BGR2RGB)
    return result
