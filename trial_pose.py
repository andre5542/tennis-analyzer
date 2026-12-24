import sys; from pathlib import Path
import numpy as np
from tennis import pose,segment,videoio
src=Path(sys.argv[1]); info=videoio.probe(src); rh=True
for name in ('full','heavy'):
    M=f'models/pose_landmarker_{name}.task'; tr=pose.analyse_clip(info,M); found=segment.serves_from_pose(tr.xy,info.fps,info.height,rh); print('OUT found',name,[(c.frame,) for c in found])
    H=np.nanmedian(np.nanmax(tr.xy[:,[27,28],1],1)-tr.xy[:,0,1]); print('OUT height',round(float(H)))
    for at in [int(x) for x in sys.argv[2].split(',')]:
        for off in (0,4,8):
            t=pose.analyse_windows(info,[(0,max(0,at-int(2.1*info.fps)+off),int(3*info.fps)-off)],M)[0]; k=at-t.start_frame; u=t.xy[:,12]-t.xy[:,14]; f=t.xy[:,16]-t.xy[:,14]
            e=np.degrees(np.arccos((u*f).sum(1)/np.linalg.norm(u,axis=1)/np.linalg.norm(f,axis=1))); w=t.xy[:,16,1]
            for nm,tk in (('win',(w,e,k)),)+((('clip',(tr.xy[:,16,1],np.degrees(np.arccos(((tr.xy[:,12]-tr.xy[:,14])*(tr.xy[:,16]-tr.xy[:,14])).sum(1)/np.linalg.norm(tr.xy[:,12]-tr.xy[:,14],axis=1)/np.linalg.norm(tr.xy[:,16]-tr.xy[:,14],axis=1))),at-tr.start_frame)),) if off==0 else ()):
                ww,ee,kk=tk; s=slice(kk-6,kk+7); print('OUT',name,at,off,nm,'dip%',np.round(100*(ww[s]-np.nanmin(ww[s]))/H).tolist(),'elbow',np.round(ee[s]).tolist(),'vis',round(float(t.visibility[k,16]),2))
