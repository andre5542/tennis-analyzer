"""Trial only: WASB's tennis ball detector beside the app's own, on the same pictures."""
import sys,json,time,shutil,warnings,subprocess,cv2,yaml; warnings.simplefilter('ignore')
import numpy as np, torch
from pathlib import Path
from omegaconf import OmegaConf
sys.path.append('others/WASB-SBDT/src')
from tennis import ball,videoio,pose,segment
from models.hrnet import HRNet
torch.set_num_threads(4)
m=HRNet(OmegaConf.create(yaml.safe_load(open('others/WASB-SBDT/src/configs/model/wasb.yaml'))))
ck=torch.load('wasb.pth.tar',map_location='cpu',weights_only=True); m.load_state_dict(ck['model_state_dict']); m.eval()
print('OUT params',sum(p.numel() for p in m.parameters()))
MEAN,STD=np.array([.485,.456,.406],np.float32),np.array([.229,.224,.225],np.float32); clock=[0.,0]
@torch.no_grad()
def wasb(imgs):
    """(x,y,score) or None for each BGR picture; fits the width as its loader does, bands added or cut"""
    h,w=imgs[0].shape[:2]; k=512/w; M=np.float32([[k,0,0],[0,k,144-k*h/2]]); out=[None]*len(imgs)
    for i in range(0,len(imgs),3):
        i=min(i,len(imgs)-3); x=np.concatenate([(cv2.cvtColor(cv2.warpAffine(f,M,(512,288)),cv2.COLOR_BGR2RGB)/255.-MEAN)/STD for f in imgs[i:i+3]],2)
        t=time.time(); hm=torch.sigmoid(m(torch.from_numpy(x.transpose(2,0,1)[None].astype(np.float32)))[0])[0].numpy(); clock[0]+=time.time()-t; clock[1]+=3
        for j in range(3):
            b=hm[j]; best=None
            if b.max()>.5:
                n,l=cv2.connectedComponents((b>.5).astype(np.uint8))
                for q in range(1,n):
                    ys,xs=np.where(l==q); ws=b[ys,xs]
                    if best is None or ws.sum()>best[2]: best=((xs*ws).sum()/ws.sum()/k,((ys*ws).sum()/ws.sum()-144)/k+h/2,float(ws.sum()))
            out[i+j]=best
    return out
# 1. rallies: the 42 pictures already judged by eye
picks=json.load(open('trial_picks.json')); done={}
for v,s,g in picks:
    if v not in done:
        cap=cv2.VideoCapture(f'others/GridTrackNet/clips/{v}.mp4'); fr=[]
        while True:
            ok,f=cap.read()
            if not ok: break
            fr.append(cv2.imencode('.jpg',f,[1,97])[1])
        done={v:fr}
    fr=done[v]; o=wasb([cv2.imdecode(q,1) for q in fr[s-1:s+2]])[1]
    print('OUT rally',v,s,'gtn',g and [round(a) for a in g],'wasb',o and [round(a,1) for a in o])
print('OUT ms per picture',round(1000*clock[0]/clock[1]))
# 2. the drawn tosses
W=Path('w')
for t in ('grass_empty','clay_empty','night_empty','grass','clay','hard','night'):
    M=json.load(open(f'{t}/meta.json')); D=[]; P=[0,0,0]; err=[]
    for i,q in enumerate(M,1):
        info=videoio.probe(Path(q['file'])); shutil.rmtree(W,ignore_errors=True); wr=ball.frames_for(info,0,q['contact']+3,W)
        F=dict(motion=ball.detect(info,0,33,W,q['below'],written=wr)); F['colour'],F['colour-still']=ball.detect_colour_both(wr,q['below'])
        ks=sorted(wr); o=wasb([cv2.imread(str(wr[k])) for k in ks]); a=np.array([(k,p[0],p[1]) for k,p in zip(ks,o) if p and p[1]<q['below']]).reshape(-1,3)
        F['wasb']=ball.BallTrack(a[:,0].astype(int),a[:,1],a[:,2]); T={int(k):v for k,v in q['truth'].items() if 8<v[1]<q['below']}
        d=[np.hypot(x-T[int(f)][0],y-T[int(f)][1]) for f,x,y in a if int(f) in T]; P[0]+=sum(z<15 for z in d); P[1]+=len(T); P[2]+=len(a); err+=[z for z in d if z<15]
        D.append(({n:ball._reject_outliers(x,fps=q['fps']) for n,x in F.items()},i,q['contact'],q['torso'],q['mid']))
    print('OUT toss',t,f"wasb sees the ball in {100*P[0]/P[1]:.0f}% of pictures, off by {np.median(err) if err else 0:.1f} px")
    for n,inc,use in (('app',('motion','colour'),('motion','colour','colour-still')),('app, wasb fills in',('motion','colour'),('motion','colour','colour-still','wasb')),('wasb, then app',('wasb','motion','colour'),('wasb','motion','colour','colour-still')),('wasb alone',('wasb',),('wasb',))):
        ball.INCUMBENTS=inc; r=ball.resolve([({k:d[0][k] for k in use},)+d[1:] for d in D],M[0]['fps'],[q['torso'] for q in M])
        e=[100*(a.apex_height_m-q['height']) for a,q in zip(r.results,M) if not a.rejected]
        print(f"OUT    {n:20} {len(e)}/{len(M)} measured, {sum(abs(x)<5 for x in e)} within 5 cm, worst {max(map(abs,e),default=0):.0f}")
ball.INCUMBENTS=('motion','colour')
# 3. the public serves
for clip in sorted(Path('data').glob('*_sample-*.mp4')):
    info=videoio.probe(clip); tr=pose.analyse_clip(info,'models/pose_landmarker_full.task')
    for c in segment.serves_from_pose(tr.xy,info.fps,info.height,True):
        k=c.frame-tr.start_frame; sy=np.nanmean(tr.xy[k,[11,12],1]); lo=max(0,c.frame-int(1.6*info.fps)); shutil.rmtree(W,ignore_errors=True); wr=ball.frames_for(info,lo,c.frame-lo+3,W); ks=sorted(wr)
        o=wasb([cv2.imread(str(wr[f])) for f in ks]); below=int(sy)
        pt=lambda t:[(int(f)-c.frame,round(float(x)),round(float(y))) for f,x,y in zip(t.frames,t.x,t.y)]
        a=np.array([(f,p[0],p[1]) for f,p in zip(ks,o) if p and p[1]<below]).reshape(-1,3)
        print('OUT serve',clip.stem,c.index,'contact',c.frame,'shoulder row',below); print('OUT    wasb  ',pt(ball.BallTrack(a[:,0].astype(int),a[:,1],a[:,2])))
        print('OUT    motion',pt(ball.detect(info,0,0,W,below,written=wr))); p,s=ball.detect_colour_both(wr,below); print('OUT    still ',pt(s)); sys.stdout.flush()
