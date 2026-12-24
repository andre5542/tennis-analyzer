"""Trial only: Sports2D's arm and scale beside the app's own, on takes of one serve that differ in nothing the player did."""
import sys,time,base64,subprocess,shutil,logging,cv2; from pathlib import Path
import numpy as np
from tennis import pose,segment,videoio,events
import metrics
from Sports2D import Sports2D
src=Path(sys.argv[1]); CAMS,TAKES=int(sys.argv[2]),int(sys.argv[3]); M='models/pose_landmarker_full.task'; HEIGHT=1.80
info=videoio.probe(src); fps,W,H=info.fps,info.width,info.height; tr=pose.analyse_clip(info,M); found=segment.serves_from_pose(tr.xy,fps,H,True); print('OUT serves',[c.frame for c in found],fps)
rng=np.random.default_rng(3); work=Path('takes'); work.mkdir(exist_ok=True); before,after=int(3.2*fps),int(1.2*fps)
def ang(a,b,c):
    u,v=a-b,c-b; return np.degrees(np.arccos(np.clip((u*v).sum(-1)/np.linalg.norm(u,axis=-1)/np.linalg.norm(v,axis=-1),-1,1)))
def trc(p):
    L=p.read_text().splitlines(); names=[n for n in L[3].split('\t')[2:] if n.strip()]; d=np.array([[float(x) if x.strip() else np.nan for x in l.split('\t')] for l in L[5:] if l.strip()]); return names,d[:,1],d[:,2:2+3*len(names)].reshape(len(d),-1,3)
def sports2d(clip,a,b,filt):
    out=Path('s2d'); shutil.rmtree(out,ignore_errors=True); cfg=dict(base=dict(video_input=clip.name,video_dir=str(clip.parent.resolve()),result_dir=str(out),nb_persons_to_detect=1,person_ordering_method='largest_size',first_person_height=HEIGHT,time_range=[a/fps,b/fps],show_realtime_results=False,save_vid=False,save_img=False,save_pose=True,calculate_angles=True,save_angles=True),
        pose=dict(device='CPU',backend='onnxruntime',blur_faces=False),px_to_meters_conversion=dict(to_meters=True,make_c3d=False,save_calib=False),kinematics=dict(do_ik=False,use_augmentation=False),logging=dict(use_custom_logging=False)); cfg['post-processing']=dict(filter=filt,show_graphs=False,save_graphs=False)
    t=time.time(); Sports2D.process(cfg); dt=time.time()-t; f=sorted(out.rglob('*.trc'))
    px=[p for p in f if '_px_' in p.name]; me=[p for p in f if '_m_' in p.name]
    if not px: print('OUT files',[p.name for p in f]); return None
    n,ts,P=trc(px[0]); j=lambda k,Q=P:Q[:,n.index(k),:2]; r=dict(frame=np.round(ts*fps).astype(int),elbow=ang(j('RShoulder'),j('RElbow'),j('RWrist')),knee=ang(j('RHip'),j('RKnee'),j('RAnkle')),pts=np.stack([j(k) for k in ('RShoulder','RElbow','RWrist')],1),dt=dt)
    if me:
        n2,_,Q=trc(me[0]); g=lambda A,nn:np.nanmedian(np.linalg.norm(A[:,nn.index('RHip'),:2]-A[:,nn.index('RKnee'),:2],axis=-1)); r['px_per_m']=g(P,n)/g(Q,n2)
    return r
R=[]
for c in found:
    lead=min(before,c.frame)
    for cam in range(CAMS):
        z=1+rng.uniform(0,.12); w,h=int(W*z)//2*2,int(H*z)//2*2; px,py=rng.uniform(.1,.9,2); br=rng.uniform(-.06,.06)
        for take in range(TAKES):
            x=int(np.clip((w-W)*px+rng.integers(-4,5),0,w-W)); y=int(np.clip((h-H)*py+rng.integers(-4,5),0,h-H)); q=int(rng.integers(18,28)); p=work/f'k{c.index}_{cam}_{take}.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{(c.frame-lead)/fps:.4f}','-i',str(src),'-frames:v',str(lead+after),'-vf',f'scale={w}:{h},crop={W}:{H}:{x}:{y},eq=brightness={br:.3f}','-an','-c:v','libx264','-crf',str(q),'-preset','veryfast',str(p)],check=True)
            i=videoio.probe(p); a=max(0,lead-int(2.1*fps)); b=lead+int(.9*fps); row=dict(s=c.index,cam=cam,take=take,z=z)
            t0=time.time(); us=pose.analyse_windows(i,[(0,a,b-a)],M)[0]; row['app_s']=time.time()-t0; k=lead-us.start_frame; row['app_contact']=ang(us.xy[:,12],us.xy[:,14],us.xy[:,16])[k]
            E=ang(us.xy[:,12],us.xy[:,14],us.xy[:,16]); row['app_drop']=np.nanmin(E[k-int(.5*fps):k]); row['app_knee']=np.nanmin(ang(us.xy[:,24],us.xy[:,26],us.xy[:,28])[k-int(1.3*fps):k+1])
            for name,f in (('s2d',True),('raw',False)):
                try: r=sports2d(p,a,b,f)
                except Exception as e: print('OUT failed',name,type(e).__name__,str(e)[:200]); r=None
                if r is None: continue
                o=int(np.argmin(np.abs(r['frame']-lead))); row[name+'_contact']=r['elbow'][o]; row[name+'_drop']=np.nanmin(r['elbow'][max(0,o-int(.5*fps)):o]); row[name+'_knee']=np.nanmin(r['knee'][max(0,o-int(1.3*fps)):o+1]); row[name+'_scale']=r.get('px_per_m',np.nan)/z; row[name+'_s']=r['dt']
                if cam<2 and take==0:
                    print('OUT around',name,'app',np.round(E[k-3:k+3]).tolist(),name,np.round(r['elbow'][o-3:o+3]).tolist(),'frames',(r['frame'][o-3:o+3]-lead).tolist())
                    if name=='raw':
                        cap=cv2.VideoCapture(str(p)); im=[cap.read()[1] for _ in range(lead+2)]; cells=[]
                        for d in (-1,0,1):
                            g=im[lead+d]; A=us.xy[k+d][[12,14,16]]; B=r['pts'][o+d]*np.array([1,1]); B=B if np.abs(B[:,1]).mean()>0 and B[1,1]>0 else B*np.array([1,-1])
                            for P_,col in ((A,(0,255,0)),(B,(255,0,255))): cv2.polylines(g,[np.round(P_).astype(int).reshape(-1,1,2)],False,col,3)
                            cx,cy=A[1]; s=int(.28*H); g=cv2.copyMakeBorder(g,s,s,s,s,cv2.BORDER_CONSTANT); cells.append(cv2.resize(g[int(cy):int(cy)+2*s,int(cx):int(cx)+2*s],(360,360)))
                        print('PIC',src.stem,c.index,cam,base64.b64encode(cv2.imencode('.jpg',np.hstack(cells),[1,80])[1]).decode())
            R.append(row); print('OUT row',{k_:(round(float(v),1)) for k_,v in row.items()}); sys.stdout.flush()
for s in sorted({r['s'] for r in R}):
    for k in ('contact','drop','knee','scale','s'):
        for n in ('app','s2d','raw'):
            v=np.array([r.get(f'{n}_{k}',np.nan) for r in R if r['s']==s],float)
            if np.isfinite(v).any(): print(f'OUT serve {s} {k:8} {n:4} median {np.nanmedian(v):7.1f} sd {np.nanstd(v):5.1f} n {np.isfinite(v).sum()}')
