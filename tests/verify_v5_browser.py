"""Real Chromium Desktop, Mobile, ZIP, and 4x CPU 5x2K Stress Verification for RemoveLayer v5."""

from __future__ import annotations

import http.server
import io
import socketserver
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS = REPO_ROOT / "docs"
OUT = Path(r"C:\Users\admin\.gemini\antigravity\brain\4721b92f-230b-4974-a560-0c6aa309b5bb\v6_verification")
(OUT / "screenshots").mkdir(parents=True, exist_ok=True)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DOCS), **kwargs)

    def log_message(self, format, *args):
        pass


def main() -> None:
    httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/index.html"

    p_oo09 = Path(r"C:\Users\admin\Downloads\oo09g1Ov_400x400.jpg_cd4bfb4c.png")
    p_real1 = Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_t79fgrt79fgrt79f.png")
    p_real2 = Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_lqs9ulqs9ulqs9ul.png")
    p_real3 = Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_jhs76pjhs76pjhs7.png")
    p_blk = Path(r"C:\Users\admin\Downloads\alphareverbno\11black.png")

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch(channel="msedge")

        # 1. Desktop (1280x800): oo09 + real1 -> ZIP download + verify ZIP contents
        ctx = browser.new_context(viewport={"width": 1280, "height": 800}, accept_downloads=True)
        page = ctx.new_page()
        page.goto(url, wait_until="networkidle")
        page.set_input_files("#webFileInput", [str(p_oo09), str(p_real1)])
        page.wait_for_selector(".item-card", timeout=15000)
        t0 = time.perf_counter()
        page.click("#runBtn")
        page.wait_for_function("() => document.querySelectorAll('.pill-status.pass').length === 2", timeout=60000)
        desk_ms = int((time.perf_counter() - t0) * 1000)
        sw_d = page.evaluate(
            """() => ({
                sw: document.documentElement.scrollWidth,
                cw: document.documentElement.clientWidth,
                zipVis: getComputedStyle(document.getElementById('downloadAllBtn')).display
            })"""
        )
        page.screenshot(path=str(OUT / "screenshots" / "desktop_v6.png"), full_page=False)

        with page.expect_download() as dl_info:
            page.click("#downloadAllBtn")
        zip_path = OUT / "removelayer_cleaned_v6.zip"
        dl_info.value.save_as(str(zip_path))
        with zipfile.ZipFile(zip_path) as zf:
            bad = zf.testzip()
            names = zf.namelist()
            oo09_bytes = zf.read(p_oo09.name)

        im_orig = np.asarray(Image.open(p_oo09).convert("RGB"), dtype=np.float32)
        im_dl = np.asarray(Image.open(io.BytesIO(oo09_bytes)).convert("RGB"), dtype=np.float32)
        corner_diff = float(np.mean(np.abs(im_dl[1639:1774, 1639:1774] - im_orig[1639:1774, 1639:1774])))
        global_rms = float(np.sqrt(np.mean((im_dl[:1500, :1500] - im_orig[:1500, :1500]) ** 2)))
        print(
            f"DESKTOP: {desk_ms}ms | scrollWidth={sw_d['sw']}<=clientWidth={sw_d['cw']} ({sw_d['sw']<=sw_d['cw']}) "
            f"| zipVis={sw_d['zipVis']} | zipBad={bad} names={names} | oo09_corner={corner_diff:.2f} global_rms={global_rms:.2f}"
        )
        # Also test STRONG preset in real browser on oo09 and save 200% zoomed detail+corner crop!
        page.click("#clearBtn")
        page.click("button[data-preset='strong']")
        page.set_input_files("#webFileInput", [str(p_oo09)])
        page.wait_for_selector(".item-card", timeout=15000)
        t_st = time.perf_counter()
        page.click("#runBtn")
        page.wait_for_function("() => document.querySelectorAll('.pill-status.pass').length === 1", timeout=60000)
        st_ms = int((time.perf_counter() - t_st) * 1000)
        with page.expect_download() as dl_st:
            page.click(".js-dl-one")
        st_path = OUT / "oo09_browser_strong_v6.png"
        dl_st.value.save_as(str(st_path))
        im_st = np.asarray(Image.open(st_path).convert("RGB"), dtype=np.float32)
        st_rms = float(np.sqrt(np.mean((im_st[:1500, :1500] - im_orig[:1500, :1500]) ** 2)))
        st_corner = float(np.mean(np.abs(im_st[1639:1774, 1639:1774] - im_orig[1639:1774, 1639:1774])))
        has_cabx = b"caBX" in st_path.read_bytes()
        print(f"BROWSER STRONG (oo09 2K): {st_ms}ms | global_rms={st_rms:.2f} | corner_change={st_corner:.2f} | has_caBX={has_cabx}")
        ctx.close()

        # 2. Mobile (390x844 touch): 1 image (<2 hides ZIP)
        mctx = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
        mpage = mctx.new_page()
        mpage.goto(url, wait_until="networkidle")
        mpage.set_input_files("#webFileInput", [str(p_oo09)])
        mpage.wait_for_selector(".item-card", timeout=15000)
        mpage.click("#runBtn")
        mpage.wait_for_function("() => document.querySelectorAll('.pill-status.pass').length === 1", timeout=60000)
        sw_m = mpage.evaluate(
            """() => ({
                sw: document.documentElement.scrollWidth,
                cw: document.documentElement.clientWidth,
                zipVis: getComputedStyle(document.getElementById('downloadAllBtn')).display
            })"""
        )
        mpage.screenshot(path=str(OUT / "screenshots" / "mobile_v6.png"), full_page=False)
        print(
            f"MOBILE: scrollWidth={sw_m['sw']}<=clientWidth={sw_m['cw']} ({sw_m['sw']<=sw_m['cw']}) "
            f"| zipVis_1img={sw_m['zipVis']}"
        )
        mctx.close()

        # 3. 4x CPU throttle + 5 consecutive 2K images stress test
        sctx = browser.new_context(viewport={"width": 1280, "height": 800})
        spage = sctx.new_page()
        cdp = sctx.new_cdp_session(spage)
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
        spage.goto(url, wait_until="networkidle")
        spage.evaluate(
            """() => {
                window.__lt = [];
                new PerformanceObserver(l => {
                    for (const e of l.getEntries()) window.__lt.push(e.duration);
                }).observe({ entryTypes: ['longtask'] });
            }"""
        )
        spage.set_input_files("#webFileInput", [str(p_oo09), str(p_real1), str(p_real2), str(p_real3), str(p_blk)])
        spage.wait_for_function("() => document.querySelectorAll('.item-card').length === 5", timeout=30000)
        t0 = time.perf_counter()
        spage.click("#runBtn")
        spage.wait_for_function("() => document.querySelectorAll('.pill-status.pass').length === 5", timeout=180000)
        stress_ms = int((time.perf_counter() - t0) * 1000)
        peak_mem = spage.evaluate(
            """() => ({
                heapMB: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : -1,
                ltCount: window.__lt.length,
                ltMaxMs: window.__lt.length ? Math.round(Math.max(...window.__lt)) : 0
            })"""
        )
        spage.click("#clearBtn")
        time.sleep(0.5)
        after_mem = spage.evaluate(
            "() => (performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : -1)"
        )
        print(
            f"STRESS 5x2K (4x CPU): {stress_ms}ms | longTasks={peak_mem['ltCount']} (max {peak_mem['ltMaxMs']}ms) "
            f"| heapPeak={peak_mem['heapMB']}MB -> afterClear={after_mem}MB"
        )
        sctx.close()
        browser.close()

    httpd.shutdown()


if __name__ == "__main__":
    main()
