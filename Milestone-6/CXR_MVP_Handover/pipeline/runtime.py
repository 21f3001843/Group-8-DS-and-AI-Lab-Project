import numpy as np, cv2, torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
WEAK=['Consolidation','Atelectasis','Mass','Nodule']
# 3. Filter definitions: original 384 Gabor/CLAHE and candidate filters
FILTERS={
'F0':('original','original'), 'F1':('clahe','gabor'), 'F2':('gabor','sobel'),
'F3':('gabor','vertical'), 'F4':('tophat','log'), 'F5':('tophat','sobel'),
'F6':('dog','localstd'), 'F7':('clahe','localstd'), 'F8':('localmean','localstd')}
TARGETS={'F0':WEAK,'F1':WEAK,'F2':['Atelectasis'],'F3':['Atelectasis'],'F4':['Mass','Nodule'],'F5':['Nodule'],'F6':['Mass'],'F7':['Consolidation'],'F8':['Consolidation','Effusion']}
KERNELS=[]
for theta in np.linspace(0,np.pi,4,endpoint=False):
    k=cv2.getGaborKernel((25,25),5.1,float(theta),13.7,.5,0,ktype=cv2.CV_32F); k-=k.mean(); k/=max(float(np.abs(k).sum()),1e-8); KERNELS.append(k)
def clip(a): return np.clip(a,0,1).astype(np.float32)
def feature(a,name):
    if name=='original': return a
    if name=='clahe': return cv2.createCLAHE(2.,(8,8)).apply(np.rint(a*255).astype('uint8')).astype('float32')/255
    if name=='gabor': return clip(2*np.maximum.reduce([np.abs(cv2.filter2D(a,cv2.CV_32F,k)) for k in KERNELS]))
    if name in ('sobel','vertical'):
        gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)
        return clip(np.abs(gy)/4 if name=='vertical' else cv2.magnitude(cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3),gy)/4)
    if name=='tophat': return clip(cv2.morphologyEx(a,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))))
    if name=='log': return clip(np.abs(cv2.Laplacian(cv2.GaussianBlur(a,(0,0),2),cv2.CV_32F,ksize=3))/4)
    if name=='dog': return clip(2*np.abs(cv2.GaussianBlur(a,(0,0),3.4)-cv2.GaussianBlur(a,(0,0),13.7)))
    mu=cv2.GaussianBlur(a,(0,0),5)
    if name=='localmean': return mu
    if name=='localstd': return clip(4*np.sqrt(np.maximum(cv2.GaussianBlur(a*a,(0,0),5)-mu*mu,0)))
    raise KeyError(name)
def channels(a,f): return np.stack([a,*[feature(a,k) for k in FILTERS[f]]]).astype('float32')

def prepare(a,spec):
    a=np.asarray(a); assert a.shape==(384,384)
    a=a.astype(np.float32)/255 if a.dtype==np.uint8 else a.astype(np.float32)
    assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1.00001
    if spec['percentile'] is not None:
        lo,hi=np.percentile(a,spec['percentile']); a=clip((a-lo)/(hi-lo)) if hi>lo else a
    return torch.from_numpy((channels(a,spec['filter'])-.449)/.226)
def head(state,prefix,dropout):
    keys=[k for k in state if k.startswith(prefix+'.') and k.endswith('weight')];assert len(keys)==1,keys
    k=keys[0];w=state[k];lin=nn.Linear(w.shape[1],w.shape[0]); suffix=k[len(prefix)+1:].split('.')
    return lin if suffix==['weight'] else nn.Sequential(*[nn.Dropout(dropout) for _ in range(int(suffix[0]))],lin)
class B4Net(nn.Module):
    def __init__(self,kind,state,dropout):
        super().__init__();self.kind=kind;self.features=models.densenet121(weights=None).features;self.base_head=head(state,'base_head',dropout)
        if kind=='aux':
            layers=[];ch=2
            for n in [24,48,96,128]:layers.extend([nn.Conv2d(ch,n,3,stride=2,padding=1,bias=False),nn.GroupNorm(8,n),nn.ReLU()]);ch=n
            self.aux=nn.Sequential(*layers);self.delta=nn.Linear(256,7)
        elif kind=='fpn':
            self.lateral=nn.ModuleList([nn.Conv2d(n,64,1) for n in [256,512,1024,1024]])
            self.smooth=nn.ModuleList([nn.Sequential(nn.Conv2d(64,64,3,padding=1,bias=False),nn.GroupNorm(8,64),nn.ReLU()) for _ in range(4)]);self.delta=nn.Linear(512,7)
    def forward(self,x):
        f=self.features;a=x[:,:1].expand(-1,3,-1,-1);a=f.pool0(f.relu0(f.norm0(f.conv0(a))))
        a1=f.denseblock1(a);a2=f.denseblock2(f.transition1(a1));a3=f.denseblock3(f.transition2(a2));a4=F.relu(f.norm5(f.denseblock4(f.transition3(a3))),inplace=False)
        z=self.base_head(F.adaptive_avg_pool2d(a4,1).flatten(1))
        def pool(t):return torch.cat([F.adaptive_avg_pool2d(t,1).flatten(1),F.adaptive_max_pool2d(t,1).flatten(1)],1)
        if self.kind=='aux':z=z+self.delta(pool(self.aux(x[:,1:])))
        elif self.kind=='fpn':
            p=[l(a) for l,a in zip(self.lateral,[a1,a2,a3,a4])]
            for i in range(2,-1,-1):p[i]=p[i]+F.interpolate(p[i+1],size=p[i].shape[-2:],mode='nearest')
            z=z+self.delta(torch.cat([pool(s(a)) for s,a in zip(self.smooth,p)],1))
        return z
def load_model(spec,path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if spec.get('run_hash'):assert ck['hash']==spec['run_hash']
    if 'labels' in ck:assert list(ck['labels'])==spec['labels']
    state=ck['model_state_dict'] if spec['stage']=='B2' else ck['state']
    for prefix in ('module.','_orig_mod.'):
        if all(k.startswith(prefix) for k in state):state={k[len(prefix):]:v for k,v in state.items()}
    if spec['stage']=='B4':net=B4Net(spec['kind'],state,spec['dropout'])
    else:
        net=getattr(models,spec['arch'])(weights=None);net.classifier=head(state,'classifier',spec['dropout'])
        # B5 NIH forward is equivalent to torchvision DenseNet in eval mode.
    net.load_state_dict(state,strict=True);return net.to(device).eval()
