import numpy as np, cv2
from PIL import Image, ImageOps
from pathlib import Path
SIZE=384
LIMITS={'glare_fraction':0.025,'dark_fraction':0.20,'blur_score':35.,'illumination_range':0.48,'perspective_ratio':1.65}
GUIDANCE={'glare':'Adjust camera or light angle to remove visible reflections.','dark':'Use even backlighting and avoid shadows.','blur':'Hold the phone steady and refocus.','illumination':'Use uniform backlighting and avoid uneven exposure.','perspective':'Hold the camera parallel to the film.','coverage':'Include all four film corners and the full chest image.','boundary':'Retake with a contrasting background or mark all four corners manually.'}
def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
def order_quad(p):
    p=np.asarray(p,np.float32).reshape(4,2); c=p.mean(0)
    p=p[np.argsort(np.arctan2(p[:,1]-c[1],p[:,0]-c[0]))]; p=np.roll(p,-np.argmin(p.sum(1)),axis=0)
    if np.cross(p[1]-p[0],p[2]-p[1])<0:p=p[[0,3,2,1]]
    if not cv2.isContourConvex(p) or abs(cv2.contourArea(p))<100:raise ValueError('Invalid corners')
    return p
def find_film(rgb):
    h,w=rgb.shape[:2]; scale=min(1.,900/max(h,w)); a=cv2.resize(rgb,None,fx=scale,fy=scale) if scale<1 else rgb
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); g=cv2.GaussianBlur(g,(5,5),0); H,W=g.shape
    _,otsu=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    masks=[cv2.Canny(g,30,100),cv2.Canny(g,60,160),otsu,255-otsu]; candidates=[]
    for mask in masks:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours,key=cv2.contourArea,reverse=True)[:25]:
            for eps in (.015,.025,.04):
                q=cv2.approxPolyDP(cnt,eps*cv2.arcLength(cnt,True),True)
                if len(q)!=4 or not cv2.isContourConvex(q):continue
                try:p=order_quad(q)
                except ValueError:continue
                area=cv2.contourArea(p)/(H*W)
                if not .20<=area<=.96:continue
                if np.any(p[:,0]<3) or np.any(p[:,0]>W-4) or np.any(p[:,1]<3) or np.any(p[:,1]>H-4):continue
                sides=np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)
                if sides.min()<.15*min(H,W):continue
                score=area*min(1.,sides.min()/sides.max()*2)
                candidates.append((score,p/scale))
    if not candidates:return None,'missing'
    candidates.sort(key=lambda x:x[0],reverse=True); best,p=candidates[0]
    for score,q in candidates[1:]:
        if score<.88*best:break
        if np.mean(np.linalg.norm(p-q,axis=1))>.08*min(h,w):return None,'ambiguous'
    return p,'automatic'
def rectify(rgb,quad):
    p=order_quad(quad); h,w=rgb.shape[:2]
    if np.any(p<0) or np.any(p[:,0]>=w) or np.any(p[:,1]>=h):raise ValueError('Corners outside image')
    sides=np.linalg.norm(p-np.roll(p,-1,axis=0),axis=1); width=max(sides[0],sides[2]); height=max(sides[1],sides[3]); scale=min(1.,1600/max(width,height)); W,H=max(2,round(width*scale)),max(2,round(height*scale))
    dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],np.float32); mat=cv2.getPerspectiveTransform(p,dst)
    ratio=max(sides[0]/sides[2],sides[2]/sides[0],sides[1]/sides[3],sides[3]/sides[1])
    return cv2.warpPerspective(rgb,mat,(W,H)),mat,float(ratio)
def letterbox(gray):
    h,w=gray.shape; scale=SIZE/max(h,w); W,H=max(1,round(w*scale)),max(1,round(h*scale)); a=cv2.resize(gray,(W,H),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR); canvas=np.zeros((SIZE,SIZE),np.uint8); x,y=(SIZE-W)//2,(SIZE-H)//2; canvas[y:y+H,x:x+W]=a; return canvas
def quality(rgb):
    # Standardize analysis scale, not the native RGB values. Exclude border strip.
    h,w=rgb.shape[:2]; a=cv2.resize(rgb,(384,384),interpolation=cv2.INTER_AREA if max(h,w)>384 else cv2.INTER_LINEAR); g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); f=g.astype(np.float32)/255; hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV); local=cv2.GaussianBlur(f,(0,0),9); broad=cv2.GaussianBlur(f,(0,0),40)
    glare=((f>.94)&(hsv[:,:,1]<40)&((f-local)>.025)).astype(np.uint8); glare=cv2.dilate(glare,np.ones((9,9),np.uint8)); lap=cv2.Laplacian(g,cv2.CV_32F); energy=cv2.GaussianBlur(lap**2,(0,0),5); interior=np.s_[16:-16,16:-16]
    stats={'glare_fraction':float(glare[interior].mean()),'dark_fraction':float((f[interior]<.08).mean()),'blur_score':float(lap[interior].var()),'illumination_range':float(np.quantile(broad[interior],.95)-np.quantile(broad[interior],.05))}
    return stats,{'glare':glare,'blur_energy':energy,'illumination':broad}
def assess(rgb,corners=None,attempt=0,limits=None):
    limits=LIMITS if limits is None else limits; rgb=np.asarray(rgb); assert rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8
    try:q,status=find_film(rgb) if corners is None else (order_quad(corners),'manual')
    except ValueError:q,status=None,'invalid'
    if q is None:return {'status':'defer' if attempt>=2 else 'review_boundary','boundary':status,'flags':['boundary'],'guidance':[GUIDANCE['boundary']],'model_input':None}
    try: rect,mat,ratio=rectify(rgb,q)
    except ValueError:return {'status':'defer' if attempt>=2 else 'review_boundary','boundary':'invalid','flags':['boundary'],'guidance':[GUIDANCE['boundary']],'model_input':None}
    stats,maps=quality(rect); stats['perspective_ratio']=ratio; flags=[]
    for key,flag in [('glare_fraction','glare'),('dark_fraction','dark'),('illumination_range','illumination'),('perspective_ratio','perspective')]:
        if stats[key]>limits[key]:flags.append(flag)
    if stats['blur_score']<limits['blur_score']:flags.append('blur')
    h,w=rgb.shape[:2]; edge=min(q[:,0].min(),q[:,1].min(),w-1-q[:,0].max(),h-1-q[:,1].max())
    if edge<.015*min(h,w):flags.append('coverage')
    return {'status':('defer' if attempt>=2 else 'recapture_suggested') if flags else 'provisional_pass','boundary':status,'flags':flags,'guidance':[GUIDANCE[f] for f in flags],'metrics':stats,'corners':q.tolist(),'homography':mat.tolist(),'rectified_rgb':rect,'maps':maps,'model_input':letterbox(cv2.cvtColor(rect,cv2.COLOR_RGB2GRAY))}
