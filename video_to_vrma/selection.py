"""Nearest-person selection using camera-space depth and geometric tracking.
No identity recognition; tracking is best-effort based on box overlap.
"""
from dataclasses import dataclass
import numpy as np


def iou(a, b):
    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:])
    inter=float(np.prod(np.maximum(0,hi-lo)))
    union=float(np.prod(np.maximum(0,a[2:]-a[:2]))+np.prod(np.maximum(0,b[2:]-b[:2]))-inter)
    return inter/union if union>0 else 0.0


def match(box, boxes, threshold=.25):
    if box is None or not len(boxes): return None
    scores=[iou(box,b) for b in boxes]; i=int(np.argmax(scores))
    return i if scores[i]>=threshold else None


def depth(person):
    v=np.asarray(person.cam_trans,dtype=float)
    return float(v[2]) if v.shape==(3,) and np.isfinite(v).all() and v[2]>0 else float('inf')


@dataclass
class Selection:
    person: object=None
    changed: bool=False
    candidates: int=0


class NearestPerson:
    def __init__(self, scan_interval=.5, switch_delay=1., depth_margin=.2, lost_timeout=1., detector_stride=3):
        if not (np.isfinite([scan_interval,switch_delay,depth_margin,lost_timeout]).all() and scan_interval>0 and switch_delay>=0 and depth_margin>=0 and lost_timeout>=0):
            raise ValueError("Invalid person selection timing or margin")
        self.scan_interval=scan_interval; self.switch_delay=switch_delay
        self.depth_margin=depth_margin; self.lost_timeout=lost_timeout; self.stride=max(1,detector_stride)
        self.reset()

    def reset(self):
        self.active=None; self.pending=None; self.pending_since=None; self.last_seen=None
        self.last_scan=float('-inf'); self.frame=0; self.candidates=0; self.had_target=False

    def _clear_pending(self):
        self.pending=None; self.pending_since=None

    def _choose(self, person, t):
        self.active=np.asarray(person.bbox,dtype=float).copy(); self.last_seen=t
        self.had_target=True

    def step(self, pipeline, image, t, box_from_pose):
        scan=t-self.last_scan>=self.scan_interval or self.active is None
        detect=scan or self.frame%self.stride==0
        self.frame+=1
        if detect:
            boxes,scores=pipeline.detector(image)
            boxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4); scores=np.asarray(scores,dtype=np.float32)
            self.candidates=len(boxes)
        else:
            boxes=np.asarray([self.active],dtype=np.float32); scores=np.ones(1,dtype=np.float32)
        idx=match(self.active,boxes)
        if idx is None: scan=True
        if scan:
            self.last_scan=t
            people=pipeline.hmr.predict(image,boxes,scores,timestamp=t) if len(boxes) else []
            idx=match(self.active,[p.bbox for p in people]); current=people[idx] if idx is not None else None
            valid=[p for p in people if np.isfinite(depth(p))]
            best=min(valid,key=depth) if valid else None
            changed=False
            if self.active is None or (current is None and self.last_seen is not None and t-self.last_seen>=self.lost_timeout):
                self.active=None; self._clear_pending()
                if best is not None:
                    changed=self.had_target; current=best
            elif current is None:
                self._clear_pending()
            elif best is not None and best is not current and depth(best)+self.depth_margin<depth(current):
                if self.pending is None or iou(self.pending,best.bbox)<.25:
                    self.pending_since=t
                self.pending=np.asarray(best.bbox,dtype=float).copy()
                if t-self.pending_since+1e-9>=self.switch_delay:
                    current=best; changed=True; self._clear_pending()
            else:
                self._clear_pending()
            if current is None: return Selection(candidates=self.candidates)
        else:
            people=pipeline.hmr.predict(image,boxes[idx:idx+1],scores[idx:idx+1],timestamp=t)
            if not people: return Selection(candidates=self.candidates)
            current=people[0]; changed=False
        self._choose(current,t)
        h,w=image.shape[:2]; b=np.asarray(box_from_pose(current.joints_2d,w,h),dtype=float)
        if b.shape==(4,) and np.isfinite(b).all() and np.all(b[2:]>b[:2]):self.active=b
        return Selection(current,changed,self.candidates)
