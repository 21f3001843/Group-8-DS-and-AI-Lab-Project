from pathlib import Path
import json, hashlib, threading, time
import numpy as np, cv2, torch
from scipy.special import expit
from PIL import Image, ImageOps
from . import camera, runtime

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def entropy(p):
    p=np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8);return -(p*np.log2(p)+(1-p)*np.log2(1-p))

class CXREngine:
    def __init__(self,root=None,device='cpu'):
        self.root=Path(root) if root else Path(__file__).resolve().parents[1]
        cfg=json.loads((self.root/'config/model.json').read_text());self.labels=cfg['labels'];self.names=list(cfg['weights']);self.W=np.array(list(cfg['weights'].values()),np.float32);self.registry=cfg['registry'];self.cal=cfg['calibration'];self.device=torch.device(device);self.lock=threading.RLock()
        self.quality=json.loads((self.root/'config/quality.json').read_text())['limits'];self.cutoffs=json.loads((self.root/'config/uncertainty.json').read_text())['entropy_max'];self.models={}
        assert len(self.names)==3 and np.allclose(self.W.sum(0),1)
        for n in self.names:
            s=self.registry[n];p=self.root/s['file'];assert sha(p)==s['sha256'],n;self.models[n]=runtime.load_model(s,p,self.device)
        self.coef=np.array([self.cal[l]['coef'] for l in self.labels]);self.intercept=np.array([self.cal[l]['intercept'] for l in self.labels]);self.threshold=np.array([self.cal[l]['threshold'] for l in self.labels])
    def predict(self,a):
        with self.lock,torch.inference_mode():
            z=np.stack([self.models[n](runtime.prepare(a,self.registry[n]).unsqueeze(0).to(self.device)).float().cpu().numpy()[0] for n in self.names]);f=(z*self.W).sum(0);p=expit(f*self.coef+self.intercept)
        return f,p,expit(z).std(0)
    def heatmap(self,a,label):
        j=self.labels.index(label);hs=[];ws=[]
        with self.lock,torch.enable_grad():
            for i,n in enumerate(self.names):
                if self.W[i,j]<=0:continue
                model=self.models[n];layer=model.features.norm5 if self.registry[n]['arch']=='densenet121' else model.features[-1];captured=[];hook=layer.register_forward_hook(lambda m,args,out:captured.append(out))
                try:
                    x=runtime.prepare(a,self.registry[n]).unsqueeze(0).to(self.device).requires_grad_(True);z=model(x);A=captured[-1];G=torch.autograd.grad(z[0,j],A)[0];A=A.detach().float();G=G.detach().float();g2=G.square();den=2*g2+A.sum((2,3),keepdim=True)*g2*G;valid=den.abs()>1e-12;alpha=torch.where(valid,g2/torch.where(valid,den,torch.ones_like(den)),torch.zeros_like(g2));h=((alpha*G.clamp_min(0)).sum((2,3),keepdim=True)*A).sum(1).clamp_min(0)[0].cpu().numpy()
                finally:hook.remove()
                h=cv2.resize(h,(384,384));span=h.max()-h.min()
                if np.isfinite(h).all() and span>1e-12:hs.append((h-h.min())/span);ws.append(self.W[i,j])
        if not hs:return None
        h=np.average(hs,axis=0,weights=ws);span=h.max()-h.min();return ((h-h.min())/span).tolist() if span>1e-12 else None
    def analyze_preprocessed(self,a,heatmap_labels=()):
        a=np.asarray(a);assert a.shape==(384,384) and a.dtype==np.uint8,'Expected uint8 384x384 grayscale before percentile clipping';f,p,d=self.predict(a);e=entropy(p)
        out={l:dict(probability=float(p[j]),entropy=float(e[j]),disagreement=float(d[j]),research_threshold=float(self.threshold[j]),research_positive=bool(p[j]>=self.threshold[j]),deferred=bool(e[j]>self.cutoffs[l])) for j,l in enumerate(self.labels)}
        # No positive/negative categorical output for deferred labels.
        for v in out.values():
            if v['deferred']:v['research_positive']=None
        return dict(status='review_uncertainty' if any(v['deferred'] for v in out.values()) else 'research_output',predictions=out,heatmaps={l:self.heatmap(a,l) for l in heatmap_labels},research_only=True)
    def analyze(self,image,corners=None,attempt=0,heatmap_labels=(),experimental_override=False):
        if not isinstance(attempt,int) or attempt<0:raise ValueError('attempt must be a nonnegative integer')
        if any(l not in self.labels for l in heatmap_labels):raise ValueError('unknown label')
        try:
            if isinstance(image,(str,Path)):
                with Image.open(image) as im:
                    if im.width*im.height>25_000_000:raise ValueError('image too large')
                    rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
            else:rgb=np.asarray(image)
            if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or min(rgb.shape[:2])<64 or rgb.shape[0]*rgb.shape[1]>25_000_000:raise ValueError('expected RGB uint8 image, 64 pixels minimum, 25 MP maximum')
            r=camera.assess(rgb,corners,attempt,self.quality)
        except (OSError,ValueError,AssertionError,TypeError,cv2.error) as exc:return dict(status='invalid_input',message=str(exc),predictions={},research_only=True)
        a=r.pop('model_input',None);r.pop('maps',None);r.pop('rectified_rgb',None);out=dict(quality=r,predictions={},heatmaps={},research_only=True,status=r['status'],attempt=attempt)
        if a is None or (r['status']!='provisional_pass' and not experimental_override):return out
        result=self.analyze_preprocessed(a,heatmap_labels);out.update(result);out['experimental_quality_override']=bool(r['status']!='provisional_pass');return out
    def compare(self,first,second):
        # Same film identity must be confirmed by caller; no patient matching is attempted.
        a=first.get('predictions',{});b=second.get('predictions',{});qa=first.get('quality',{}).get('metrics',{});qb=second.get('quality',{}).get('metrics',{})
        return dict(quality_delta={k:qb[k]-qa[k] for k in qa.keys()&qb.keys()},prediction_delta={l:{'probability':b[l]['probability']-a[l]['probability'],'entropy':b[l]['entropy']-a[l]['entropy']} for l in a.keys()&b.keys()},warning='Changes in confidence do not establish correctness. Same film must be confirmed by caller.')
