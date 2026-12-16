"""GLB writer, VRMC_vrm_animation 1.0. No third-party exporter required."""
import json, struct
import numpy as np
from .rig import BONES

def encode(frames):
    if not frames: raise ValueError('no pose frames')
    names=list(BONES); index={n:i for i,n in enumerate(names)}; nodes=[]
    for n,(p,v) in BONES.items():
        children=[index[c] for c,(parent,_) in BONES.items() if parent==n]
        node={'name':n,'translation':list(v)}
        if children:node['children']=children
        nodes.append(node)
    buf=bytearray(); views=[]; accessors=[]; samplers=[]; channels=[]
    def acc(a,typ):
        a=np.asarray(a,dtype='<f4'); a=a.reshape(len(a),-1)
        if not np.isfinite(a).all():raise ValueError('nonfinite animation')
        v=len(views); views.append({'buffer':0,'byteOffset':len(buf),'byteLength':a.nbytes});buf.extend(a.tobytes())
        i=len(accessors); accessors.append({'bufferView':v,'componentType':5126,'count':len(a),'type':typ,'min':a.min(0).tolist(),'max':a.max(0).tolist()});return i
    times=np.array([f[0]-frames[0][0] for f in frames],dtype=np.float32)
    if len(times)>1 and np.any(np.diff(times)<=0):raise ValueError('nonmonotonic time')
    t=acc(times,'SCALAR')
    def track(n,path,values,typ):
        output=acc(values,typ); i=len(samplers); samplers.append({'input':t,'output':output,'interpolation':'LINEAR'});channels.append({'sampler':i,'target':{'node':index[n],'path':path}})
    for n in names:
        q=np.array([f[1][n] for f in frames]); q=q/np.linalg.norm(q,axis=1,keepdims=True)
        for i in range(1,len(q)):
            if q[i-1]@q[i]<0:q[i]*=-1
        track(n,'rotation',q,'VEC4')
    track('hips','translation',[f[2] for f in frames],'VEC3')
    ext='VRMC_vrm_animation'; doc={'asset':{'version':'2.0','generator':'video-to-vrma 0.1.0'},'extensionsUsed':[ext],'extensions':{ext:{'specVersion':'1.0','humanoid':{'humanBones':{n:{'node':i} for n,i in index.items()}}}},'scene':0,'scenes':[{'nodes':[0]}],'nodes':nodes,'buffers':[{'byteLength':len(buf)}],'bufferViews':views,'accessors':accessors,'animations':[{'name':'capture','samplers':samplers,'channels':channels}]}
    raw=json.dumps(doc,separators=(',',':'),allow_nan=False).encode(); raw+=b' '*(-len(raw)%4);buf.extend(b'\0'*(-len(buf)%4))
    return struct.pack('<4sII',b'glTF',2,12+8+len(raw)+8+len(buf))+struct.pack('<I4s',len(raw),b'JSON')+raw+struct.pack('<I4s',len(buf),b'BIN\0')+buf
