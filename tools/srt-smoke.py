#!/usr/bin/env python3
"""Local loopback FFmpeg/SRT smoke test; no AI models or GPU required."""
import socket, subprocess, time
from video_to_vrma.input import LatestVideo

def main():
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    url=f'srt://127.0.0.1:{port}'
    reader=LatestVideo(url+'?mode=listener&latency=120000',320,180,15).start();time.sleep(.5)
    sender=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-re','-f','lavfi','-i','testsrc2=size=320x180:rate=15','-t','5','-an','-c:v','libx264','-threads','1','-preset','ultrafast','-tune','zerolatency','-g','15','-f','mpegts',url+'?mode=caller&latency=120000'],stderr=subprocess.PIPE)
    try:
        start=time.monotonic();seq=0;n=0
        while time.monotonic()-start<8 and n<10:
            f=reader.next(seq,.5)
            if f:
                seq,t,img=f;assert img.shape==(180,320,3);n+=1
            elif reader.closed:break
        print(f'SRT frames received: {n}');assert n>=10
    finally:
        reader.close()
        if sender.poll() is None:sender.terminate()
        try:sender.communicate(timeout=3)
        except subprocess.TimeoutExpired:sender.kill();sender.communicate()
if __name__=='__main__':main()
