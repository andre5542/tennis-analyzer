import pathlib
from PIL import Image
from playwright.sync_api import sync_playwright
out=pathlib.Path("output/web"); out.mkdir(parents=True,exist_ok=True)
R=pathlib.Path("output").resolve(); W="side_sample-pexels-4902139"
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome")
    def page(w,h=1000,s=1.3): return b.new_page(viewport={"width":w,"height":h},device_scale_factor=s)
    def box(pg,sel): return pg.locator(sel).first.bounding_box()
    def clip(pg,n,x,y,w,h): pg.wait_for_timeout(700); pg.screenshot(path=str(out/f"{n}.png"),full_page=True,clip={"x":x,"y":y,"width":w,"height":h})
    def go(pg,cp): pg.locator("a.cp[data-f]").filter(has_text=cp).first.click(); pg.wait_for_timeout(500)
    pg=page(900,1000,2); pg.goto((R/W/"report.html").as_uri()+"#serve1"); pg.wait_for_timeout(1500)
    f=pg.locator("#dshots figure"); ims=[]
    for i in (0,2,3):
        q=out/f"f{i}.tmp.png"; f.nth(i).screenshot(path=str(q)); ims.append(Image.open(q))
    s=Image.new("RGB",(sum(i.width for i in ims)+24*(len(ims)-1),max(i.height for i in ims)),"white"); x=0
    for i in ims: s.paste(i,(x,0)); x+=i.width+24
    s.save(out/"checkpoints.png"); [q.unlink() for q in out.glob("*.tmp.png")]
    pg=page(1000); pg.goto((R/W/"report.html").as_uri()+"#serve1"); pg.wait_for_timeout(1200); pg.locator("#skel").check()
    pg.select_option("#cmp","ref:second clip"); pg.wait_for_timeout(900)
    print("anchors",pg.evaluate("[...document.querySelectorAll('#sanchor option')].map(o=>o.value)"))
    pg.select_option("#sanchor","trophy"); pg.wait_for_timeout(400); go(pg,"trophy")
    s=box(pg,".scrub"); clip(pg,"compare",16,22,968,s["y"]+s["height"]-22)
    pg=page(1560,900,1.2); pg.goto((R/"index.html").as_uri()); pg.wait_for_timeout(500)
    pg.add_style_tag(content="body{background:#fff}")
    h=pg.locator("h2,h3").filter(has_text="ide view").first.bounding_box()
    c=pg.locator("th").filter(has_text="contact height").first.bounding_box()
    clip(pg,"sessions",h["x"]-14,h["y"]-10,c["x"]+c["width"]-h["x"]+24,232)
    b.close()
