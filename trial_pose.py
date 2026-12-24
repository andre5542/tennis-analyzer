"""Trial only: which pose model keeps to the racket arm, how steadily, and at what price?"""
import sys,time,base64,subprocess,cv2; from pathlib import Path
import numpy as np
from tennis import pose,segment,videoio
from rtmlib import RTMPose
B='https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
src=Path(sys.argv[1]); CAMS,TAKES=int(sys.argv[2]),int(sys.argv[3]); AT=[int(x) for x in sys.argv[4].split(',')]; M='models/pose_landmarker_full.task'
NET={'rtm-m':RTMPose(B+'rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip',(192,256),backend='onnxruntime',device='cpu'),'rtm-s':RTMPose(B+'rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.zip',(192,256),backend='onnxruntime',device='cpu')}
for p in Path.home().rglob('*.onnx'): print('OUT file',p.name,p.stat().st_size//1000,'KB')
info=videoio.probe(src); fps,W,H=info.fps,info.width,info.height; rng=np.random.default_rng(3); work=Path('takes'); work.mkdir(exist_ok=True); before,after=int(3.2*fps),int(1.2*fps)
def ang(a,b,c):
    u,v=a-b,c-b; return np.degrees(np.arccos(np.clip((u*v).sum(-1)/np.linalg.norm(u,axis=-1)/np.linalg.norm(v,axis=-1),-1,1)))
def rtm(net,ims,roi):
    """the box the app already works in, then the box of the last picture's body"""
    K=[];S=[];box=roi
    for f in ims:
        k,s=net(f,[box]); k,s=k[0],s[0]; K.append(k); S.append(s); g=s>.3
        if g.sum()>=8:
            a,b=k[g].min(0),k[g].max(0); d=(b-a)*.12; box=[*(a-d),*(b+d)]
        else: box=roi
    return np.array(K),np.array(S)
R={}
for n_,at in enumerate(AT,1):
    lead=min(before,at)
    for cam in range(CAMS):
        z=1+rng.uniform(0,.12); w,h=int(W*z)//2*2,int(H*z)//2*2; px,py=rng.uniform(.1,.9,2); br=rng.uniform(-.06,.06)
        for take in range(TAKES):
            x=int(np.clip((w-W)*px+rng.integers(-4,5),0,w-W)); y=int(np.clip((h-H)*py+rng.integers(-4,5),0,h-H)); q=int(rng.integers(18,28)); p=work/f'k{n_}_{cam}_{take}.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{(at-lead)/fps:.4f}','-i',str(src),'-frames:v',str(lead+after),'-vf',f'scale={w}:{h},crop={W}:{H}:{x}:{y},eq=brightness={br:.3f}','-an','-c:v','libx264','-crf',str(q),'-preset','veryfast',str(p)],check=True)
            i=videoio.probe(p); a=max(0,lead-int(2.1*fps)); b=lead+int(.9*fps); arms={}
            for name,model in (('mp-full',M),('mp-heavy','models/pose_landmarker_heavy.task')):
                t0=time.time(); us=pose.analyse_windows(i,[(0,a,b-a)],model)[0]; arms[name]=(us.xy[:,[12,14,16]],us.xy[:,[24,26,28]],us.xy[:,[11,13,15]],time.time()-t0); start=us.start_frame; roi=list(us.roi)
            cap=cv2.VideoCapture(str(p)); ims=[]
            while True:
                ok,f=cap.read()
                if not ok: break
                ims.append(f)
            for name,net in NET.items():
                t0=time.time(); K,S=rtm(net,ims[start:start+len(us.xy)],roi); arms[name]=(K[:,[6,8,10]],K[:,[12,14,16]],K[:,[5,7,9]],time.time()-t0)
            k=lead-start; ref=arms['rtm-m'][0]
            for name,(A,L,O,dt) in arms.items():
                E=ang(A[:,0],A[:,1],A[:,2]); seg=slice(k-int(.9*fps),k+4); up=A[seg][:,2]; size=np.median(np.linalg.norm(ref[:,0]-ref[:,1],axis=1))
                far=np.linalg.norm(A[seg][:,2]-ref[seg][:,2],axis=1)>size; other=np.linalg.norm(O[seg][:,2]-ref[seg][:,2],axis=1)<np.linalg.norm(A[seg][:,2]-ref[seg][:,2],axis=1)
                R.setdefault((n_,name),[]).append((E[k-3:k+4],np.nanmin(E[k-int(.5*fps):k]),np.nanmin(ang(L[:,0],L[:,1],L[:,2])[k-int(1.3*fps):k+1]),far.mean(),(far&other).mean(),1000*dt/len(A)))
            if cam<1 and take==0:
                for name in arms: print('OUT drop',n_,name,ang(*arms[name][0].transpose(1,0,2))[k-11:k-3].round().tolist())
                cells=[]
                for d in range(-11,-3):
                    g=ims[lead+d].copy()
                    for name,col in (('mp-full',(0,255,0)),('mp-heavy',(255,255,0)),('rtm-m',(255,0,255)),('rtm-s',(0,140,255))): cv2.polylines(g,[np.round(np.nan_to_num(arms[name][0][k+d])).astype(int).reshape(-1,1,2)],False,col,3)
                    cx,cy=ref[k+d][1]; s=int(.28*H); g=cv2.copyMakeBorder(g,s,s,s,s,cv2.BORDER_CONSTANT); cells.append(cv2.resize(g[int(cy):int(cy)+2*s,int(cx):int(cx)+2*s],(330,330)))
                print('PIC',n_,cam,base64.b64encode(cv2.imencode('.jpg',np.vstack([np.hstack(cells[:4]),np.hstack(cells[4:])]),[1,80])[1]).decode())
for (n_,name),v in R.items():
    E=np.array([r[0] for r in v]); f=lambda j:(round(float(np.nanmedian([r[j] for r in v])),2),round(float(np.nanstd([r[j] for r in v])),2))
    print('OUT',n_,f'{name:9}','elbow -3..3',np.nanmedian(E,0).round().tolist(),'sd',np.nanstd(E,0).round(1).tolist(),'drop',f(1),'knee',f(2),'wrist elsewhere',round(float(np.mean([r[3] for r in v])),2),'of which other arm',round(float(np.mean([r[4] for r in v])),2),'ms',f(5)[0])
