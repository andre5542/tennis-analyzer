import base64, io, pathlib, sys
from PIL import Image
# usage: log.py MAXW QUALITY files...
w,q=int(sys.argv[1]),int(sys.argv[2])
for f in sys.argv[3:]:
    p=pathlib.Path(f)
    if not p.exists(): print("missing",p); continue
    im=Image.open(p).convert("RGB"); im.thumbnail((w,4000))
    b=io.BytesIO(); im.save(b,"JPEG",quality=q); t=base64.b64encode(b.getvalue()).decode()
    print("@@@ "+(p.parent.name+"_"+p.stem).replace(" ","-")+".jpg")
    for i in range(0,len(t),4000): print("@@ "+t[i:i+4000])
