#!/usr/bin/env python3
"""Regression test: delayed SRT sender, no real pose model/GPU needed. Run with PYTHONPATH=."""
import sys, socket, subprocess, time
from types import ModuleType, SimpleNamespace
import numpy as np
from video_to_vrma import server as s
from video_to_vrma.input import LatestVideo

def main():
    pkg=ModuleType('instanthmr'); mod=ModuleType('instanthmr.pipeline');mod.keypoint_box=lambda j,w,h:j
    sys.modules['instanthmr']=pkg;sys.modules['instanthmr.pipeline']=mod
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url=f'srt://127.0.0.1:{port}'
    s.SOURCES={'camera':url+'?mode=listener&latency=120000'}
    readers=[]
    class Reader(LatestVideo):
        def start(self):
            super().start();readers.append(self);return self
    s.LatestVideo=Reader
    p=SimpleNamespace(detector=lambda img:(np.zeros((0,4)),np.zeros(0)),hmr=SimpleNamespace())
    m=s.Manager();m.pipeline=p;j=m.start(s.Start(source='camera',record=False,max_duration=0,preview=True))
    sender=None
    try:
        time.sleep(11.3)
        assert len(readers)==1 and readers[0].proc.poll() is None and j.state=='waiting', (len(readers),j.status())
        sender=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-re','-f','lavfi','-i','testsrc2=size=320x180:rate=30','-t','4','-an','-c:v','libx264','-threads','1','-preset','ultrafast','-tune','zerolatency','-g','30','-f','mpegts',url+'?mode=caller&latency=120000'])
        deadline=time.monotonic()+6
        while not j.jpeg and time.monotonic()<deadline:time.sleep(.05)
        assert j.jpeg and j.state=='running' and len(readers)==1,j.status()
        print('PASS: SRT initial listener remained alive for >11 seconds and received delayed video')
    finally:
        j.stop.set();j.thread.join(5)
        if sender and sender.poll() is None:sender.terminate();sender.wait(4)

if __name__=="__main__":main()
