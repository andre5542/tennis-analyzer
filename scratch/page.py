import asyncio, pathlib, sys
from playwright.sync_api import sync_playwright
out=pathlib.Path("output/web"); out.mkdir(parents=True,exist_ok=True)
R=pathlib.Path("output").resolve()
S="side_sample-pexels-4902145"; W="side_sample-pexels-4902139"; B="rear_sample-pexels-4902161"
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome")
    pg=b.new_page(viewport={"width":1280,"height":860}, device_scale_factor=1)
    def shot(n,full=False): pg.wait_for_timeout(700); pg.screenshot(path=str(out/f"{n}.png"),full_page=full)
    pg.goto((R/"index.html").as_uri()); shot("index",True)
    for i,t in enumerate(pg.locator("[role=tab], .tabs a, .tabs button, nav a, nav button").all()[:6]):
        try: print("tab",i,t.inner_text())
        except Exception as e: print(e)
    for k,s in (("up",S),("wide",W),("rear",B)):
        f=R/s/"report.html"
        if not f.exists(): print("no",f); continue
        pg.goto(f.as_uri()); shot(k+"-table",True)
        n=pg.evaluate("SERVES[0].n"); print(k,"serves",pg.evaluate("SERVES.map(s=>s.n)"))
        pg.goto(f.as_uri()+f"#serve{n}"); pg.reload(); pg.wait_for_timeout(800)
        try:
            fr=pg.evaluate("SERVES[0].checkpoints"); print(k,fr)
            pg.locator("a.cp[data-f]").filter(has_text="contact").first.click()
            pg.locator("#skel").check()
        except Exception as e: print("detail",e)
        shot(k+"-serve",True)
    b.close()
