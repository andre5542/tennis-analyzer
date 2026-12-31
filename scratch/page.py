import pathlib
from playwright.sync_api import sync_playwright
out=pathlib.Path("output/web"); out.mkdir(parents=True,exist_ok=True)
R=pathlib.Path("output").resolve(); W="side_sample-pexels-4902139"
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome")
    def page(w,h=1000,s=1.5): return b.new_page(viewport={"width":w,"height":h},device_scale_factor=s)
    def box(pg,sel): return pg.locator(sel).first.bounding_box()
    def clip(pg,n,x,y,w,h): pg.wait_for_timeout(700); pg.screenshot(path=str(out/f"{n}.png"),full_page=True,clip={"x":x,"y":y,"width":w,"height":h})
    def serve(pg):
        pg.goto((R/W/"report.html").as_uri()+"#serve1"); pg.wait_for_timeout(1000)
        pg.locator("a.cp[data-f]").filter(has_text="contact").first.click(); pg.locator("#skel").check()
    pg=page(820); serve(pg); s=box(pg,".scrub"); clip(pg,"serve",0,0,820,s["y"]+s["height"]+8)
    pg=page(900,1000,2); serve(pg); s=box(pg,"#dshots"); clip(pg,"checkpoints",s["x"]-6,s["y"]-6,820,s["height"]+12)
    pg=page(1000); serve(pg)
    print("options",pg.evaluate("[...document.querySelectorAll('#cmp option')].map(o=>[o.value,o.textContent])"))
    v=pg.evaluate("[...document.querySelectorAll('#cmp option')].map(o=>o.value).find(v=>v&&v!=='mine')")
    if v:
        pg.select_option("#cmp",v); pg.wait_for_timeout(900)
        pg.locator("a.cp[data-f]").filter(has_text="contact").first.click(); pg.wait_for_timeout(400)
        s=box(pg,".scrub"); clip(pg,"compare",0,0,1000,s["y"]+s["height"]+8)
        s=box(pg,"#dshots"); clip(pg,"compare-shots",0,s["y"]-60,1000,s["height"]+70)
    pg=page(1560); pg.goto((R/"index.html").as_uri()); pg.wait_for_timeout(500)
    pg.screenshot(path=str(out/"sessions-all.png"),full_page=True)
    h=pg.locator("h2,h3").filter(has_text="ide view").first.bounding_box(); print(h)
    if h: clip(pg,"sessions",30,h["y"]-14,1500,260)
    b.close()
