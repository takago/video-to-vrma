"""Independent geometric retargeter for documented MHR70 landmarks.
Canonical VRM T pose: +Y up, +Z forward, anatomical left +X.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

BONES = {'hips':(None,(0,0.95,0)), 'spine':('hips',(0,.15,0)), 'chest':('spine',(0,.18,0)), 'upperChest':('chest',(0,.055,0)), 'neck':('upperChest',(0,.115,0)), 'head':('neck',(0,.10,0))}
for side, s in [('left',1),('right',-1)]:
    for n,p,v in [('Shoulder','upperChest',(s*.08,.065,0)),('UpperArm',side+'Shoulder',(s*.10,0,0)),('LowerArm',side+'UpperArm',(s*.28,0,0)),('Hand',side+'LowerArm',(s*.25,0,0)),('UpperLeg','hips',(s*.10,-.03,0)),('LowerLeg',side+'UpperLeg',(0,-.42,0)),('Foot',side+'LowerLeg',(0,-.42,0)),('Toes',side+'Foot',(0,-.05,.14))]: BONES[side+n]=(p,v)
    for finger in ('Thumb','Index','Middle','Ring','Little'):
        names=('Metacarpal','Proximal','Distal') if finger=='Thumb' else ('Proximal','Intermediate','Distal')
        for i,n in enumerate(names):
            p=side+'Hand' if i==0 else side+finger+names[i-1]
            z={'Thumb':.038,'Index':.025,'Middle':0,'Ring':-.02,'Little':-.035}[finger] if i==0 else 0
            v=(s*(.035 if i==0 and finger=='Thumb' else .065 if i==0 else .027),-.018 if finger=='Thumb' and i==0 else 0,z)
            BONES[side+finger+n]=(p,v)

IDENT=R.identity()
def unit(x):
    n=np.linalg.norm(x)
    if n<1e-7: raise ValueError('degenerate bone')
    return x/n

def basis(x,y):
    x=unit(x); y=unit(y-x*np.dot(x,y)); return R.from_matrix(np.column_stack([x,y,np.cross(x,y)]))

def swing(a,b):
    a,b=unit(a),unit(b); c=np.clip(a@b,-1,1); cross=np.cross(a,b)
    if np.linalg.norm(cross)<1e-7:
        if c>0:return IDENT
        axis=unit(np.cross(a,np.eye(3)[np.argmin(abs(a))])); return R.from_rotvec(axis*np.pi)
    return R.from_rotvec(unit(cross)*np.arccos(c))

class Retarget:
    def __init__(self, root_motion=False, smooth=.65):
        self.root_motion=root_motion; self.smooth=smooth; self.origin=None; self.last=None; self.last_root=None
    def frame(self, joints, cam_trans):
        j=np.asarray(joints,dtype=float)*[1,-1,-1]; cam=np.asarray(cam_trans,dtype=float)*[1,-1,-1]
        if j.shape!=(70,3) or cam.shape!=(3,) or not np.isfinite(j).all() or not np.isfinite(cam).all(): raise ValueError('invalid landmarks')
        hip=(j[9]+j[10])/2; shoulder=(j[5]+j[6])/2; torso=shoulder-hip
        world={}; local={}
        def setrot(n, fn):
            p=BONES[n][0]; parent=world[p] if p else IDENT
            try: w=fn(parent)
            except ValueError: w=parent*(R.from_quat(self.last[n]) if self.last else IDENT)
            world[n]=w; local[n]=(parent.inv()*w).as_quat()
        def aim(n,a,b,axis): setrot(n,lambda p: swing(p.apply(axis),b-a)*p)
        setrot('hips',lambda p:basis(j[9]-j[10],torso))
        setrot('spine',lambda p:p)
        setrot('chest',lambda p:basis(j[5]-j[6],torso))
        setrot('upperChest',lambda p:p)
        setrot('neck',lambda p:p)
        setrot('head',lambda p:basis(j[3]-j[4],(j[3]+j[4])/2-j[69]))
        for side,s,sh,el,wr,h,k,a,toe,heel,base in [('left',1,5,7,62,9,11,13,15,17,42),('right',-1,6,8,41,10,12,14,18,20,21)]:
            x=np.array([s,0,0]); down=np.array([0,-1,0]); fwd=np.array([0,0,1])
            setrot(side+'Shoulder',lambda p:p)
            aim(side+'UpperArm',j[sh],j[el],x); aim(side+'LowerArm',j[el],j[wr],x)
            # Palm frame supplies wrist twist when landmarks are nondegenerate.
            def palm(p):
                along=unit(j[base+11]-j[wr]); across=j[base+7]-j[base+19]
                return basis(s*along, -s*np.cross(along,across))
            setrot(side+'Hand',palm)
            aim(side+'UpperLeg',j[h],j[k],down); aim(side+'LowerLeg',j[k],j[a],down)
            aim(side+'Foot',j[heel],j[toe],fwd); setrot(side+'Toes',lambda p:p)
            for fi,finger in enumerate(('Thumb','Index','Middle','Ring','Little')):
                names=('Metacarpal','Proximal','Distal') if fi==0 else ('Proximal','Intermediate','Distal')
                start=base+4*fi
                # MHR order tip, distal, intermediate, proximal.
                for i,n in enumerate(names):
                    aa,bb=j[start+3-i],j[start+2-i]
                    bn=side+finger+n
                    axis=np.array(BONES[side+finger+names[i+1]][1]) if i<2 else x
                    aim(bn,aa,bb,axis)
        if self.last:
            for n,q in local.items():
                old=self.last[n]
                if old@q<0:q=-q
                mixed=(1-self.smooth)*old+self.smooth*q
                local[n]=unit(mixed)
        # Preserve vertical pelvis displacement even in in-place mode; horizontal optional.
        pos=hip+cam
        if self.origin is None:self.origin=pos.copy()
        delta=pos-self.origin
        if not self.root_motion:delta[[0,2]]=0
        root=np.array(BONES['hips'][1])+delta
        if self.last_root is not None: root=(1-self.smooth)*self.last_root+self.smooth*root
        self.last={k:v.copy() for k,v in local.items()}; self.last_root=root.copy()
        return local,root
