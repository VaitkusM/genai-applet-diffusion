"""Screenshot a page of the local site in headless Chromium and print console errors.

    uv run python -m tools.screenshot "embed.html?demo=noising" out.png [width] [height] [wait_ms]
        [--dark] [--full] [--js="<expression evaluated in the page before the shot>"]

The path is relative to site/. Used during development to look at a demo;
the automated checks are in tests/test_site.py.
"""
import sys, functools, http.server, threading
from playwright.sync_api import sync_playwright
class Q(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
httpd=http.server.ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Q,directory=str(__import__("pathlib").Path(__file__).resolve().parent.parent / "site")))
threading.Thread(target=httpd.serve_forever,daemon=True).start()
args=[a for a in sys.argv[1:] if not a.startswith('--')]
path,out=args[0],args[1]; w=int(args[2]) if len(args)>2 else 1100; h=int(args[3]) if len(args)>3 else 800; wait=int(args[4]) if len(args)>4 else 1500
with sync_playwright() as p:
    b=p.chromium.launch(); pg=b.new_page(viewport={"width":w,"height":h}, color_scheme="dark" if "--dark" in sys.argv else "light")
    pg.on("console", lambda m: print("console",m.type,m.text) if m.type in("error","warning") else None)
    pg.on("pageerror", lambda e: print("pageerror",e))
    pg.on("requestfailed", lambda r: print("failed",r.url))
    pg.goto(f"http://127.0.0.1:{httpd.server_address[1]}/{path}"); pg.wait_for_timeout(wait)
    for js in [a[5:] for a in sys.argv if a.startswith('--js=')]: pg.evaluate(js); pg.wait_for_timeout(wait)
    pg.screenshot(path=out, full_page="--full" in sys.argv); b.close()
