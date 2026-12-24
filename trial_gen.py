"""Tosses of known height drawn on real court footage: what does each detector make of them?"""
import sys,subprocess,json,cv2,numpy as np
from pathlib import Path
W,H=1920,1080
_C={}
def frames(name):
    if name not in _C:
        cap=cv2.VideoCapture(name); a=[]
        while True:
            ok,f=cap.read()
            if not ok: break
            a.append(cv2.imencode('.jpg',f,[1,96])[1])
        _C.clear(); _C[name]=a
    return _C[name]
def background(name,start,n,still,rng):
    a=[cv2.imdecode(x,1) for x in frames(name)[start:start+n]]
    if still:      # nobody plays behind: one empty picture and the sensor's noise
        A=[cv2.imdecode(x,1) for x in frames(name)[::max(1,len(frames(name))//15)]]; m=np.median(A,0)
        a=[np.clip(m+rng.normal(0,2.5,m.shape),0,255).astype(np.uint8) for _ in range(n)]
    return a
def draw(img,path,r,col,blur,rng):
    """ball along `path` (k,2) sub-positions during the exposure, 4x supersampled"""
    x0,y0=np.floor(path.min(0)-r-4).astype(int); x1,y1=np.ceil(path.max(0)+r+4).astype(int)
    x0,y0,x1,y1=max(x0,0),max(y0,0),min(x1,W),min(y1,H)
    if x1<=x0 or y1<=y0: return
    s=4; yy,xx=np.mgrid[y0*s:y1*s,x0*s:x1*s]/s+.5/s
    a=np.zeros(((y1-y0),(x1-x0))); shade=np.zeros_like(a)
    for px,py in path:
        d=np.hypot(xx-px,yy-py); m=(d<r).astype(float)
        l=1-.35*np.clip((yy-py)/r,-1,1)*.8-.1
        f=lambda q:q.reshape(y1-y0,s,x1-x0,s).mean((1,3))
        a+=f(m)/len(path); shade+=f(m*l)/len(path)
    a=cv2.GaussianBlur(a,(0,0),blur); shade=cv2.GaussianBlur(shade,(0,0),blur)
    p=img[y0:y1,x0:x1].astype(float)
    img[y0:y1,x0:x1]=np.clip(p*(1-a[...,None])+shade[...,None]*np.array(col)*1.0,0,255)
def make(tag,src,night,still,seed,tosses=12,ppm=200.,fps=25.):
    rng=np.random.default_rng(seed); total=len(frames(src)); L=34; meta=[]
    Path(tag).mkdir(exist_ok=True)
    for i in range(tosses):
        bg=background(src,int(rng.integers(0,total-L)),L,still,rng)
        contact=30; apexh=rng.uniform(.25,1.0); cy=rng.uniform(380,470); cx=rng.uniform(400,1500); vx=rng.uniform(-.5,.5)*ppm/fps
        g=ppm*9.81/fps**2; drop=apexh*ppm; ta=contact-np.sqrt(2*drop/g); ya=cy-drop
        yrel=cy+rng.uniform(.3,.6)*ppm; tr=ta-np.sqrt(2*(yrel-ya)/g); expo=.5 if night else .08
        truth={}
        for k,f in enumerate(bg):
            if night:
                f=(f.astype(float)*.10+np.array([14,10,8])+rng.normal(0,5,f.shape)); f=np.clip(f,0,255).astype(np.uint8); bg[k]=f
            if tr<=k<contact:
                t=k+np.linspace(-expo/2,expo/2,9); pth=np.stack([cx+vx*(t-contact),ya+g/2*(t-ta)**2],1)
                draw(bg[k],pth,.0335*ppm,(150,190,175) if night else (70,225,205),.7,rng); truth[k]=[float(cx+vx*(k-contact)),float(ya+g/2*(k-ta)**2)]
        p=f"{tag}/t{i:02d}.mp4"
        e=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r",str(fps),"-i","-","-c:v","libx264","-crf","21","-pix_fmt","yuv420p",p],stdin=subprocess.PIPE)
        for f in bg: e.stdin.write(f.tobytes())
        e.stdin.close(); e.wait()
        meta.append(dict(file=p,contact=contact,height=apexh,truth=truth,below=int(cy+.75*ppm),mid=cx,torso=.5*ppm,fps=fps,ppm=ppm))
    json.dump(meta,open(f"{tag}/meta.json","w"))
T=dict(grass=("amateur_grass.mp4",0,0,1),clay=("amateur_clay.mp4",0,0,2),hard=("amateur_hardcourt.mp4",0,0,3),night=("amateur_hardcourt.mp4",1,0,4),grass_empty=("amateur_grass.mp4",0,1,5),clay_empty=("amateur_clay.mp4",0,1,6),night_empty=("amateur_hardcourt.mp4",1,1,7))
for t in sys.argv[1:]: make(t,*T[t])
