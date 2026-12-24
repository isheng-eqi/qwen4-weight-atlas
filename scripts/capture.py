"""用本机 Chrome 无头渲染 1920×1080 成品图（三视图 + 导览 + 指南）。"""
from pathlib import Path
import os
import shutil
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = (ROOT / "docs" / "index.html").resolve().as_uri()
ARGS = ["--enable-webgl", "--ignore-gpu-blocklist", "--use-angle=swiftshader", "--disable-gpu-sandbox"]
OUT = ROOT / "docs" / "assets"
OUT.mkdir(exist_ok=True)


def find_chrome():
    env = os.environ.get("CHROME_PATH")
    if env and Path(env).exists():
        return env
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def shot(page, name, wait=1600):
    page.wait_for_timeout(wait)
    page.screenshot(path=str(OUT / name), timeout=120000)
    print("saved", name)


def main():
    errors = []
    with sync_playwright() as p:
        launch_kwargs = {"headless": True, "args": ARGS}
        chrome = find_chrome()
        if chrome:
            launch_kwargs["executable_path"] = chrome
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.add_init_script("try{localStorage.setItem('qwen4-atlas-tour-v1','1')}catch(e){}")
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL, wait_until="load", timeout=120000)
        page.wait_for_function("window.__atlasReady === true", timeout=90000)
        page.evaluate("window.__atlas.freeze(); window.__atlas.setCamera(34.1,16.1,57.2,0,-0.8,0)")
        shot(page, "atlas.png", 900)

        page.evaluate("window.__atlas.selectLayer(20); window.__atlas.setMode('star'); window.__atlas.finishTween()")
        shot(page, "experts.png")

        page.evaluate("window.__atlas.selectExpert(104,30); window.__atlas.setMode('terrain'); window.__atlas.finishTween()")
        shot(page, "terrain.png")

        # 新手导览首屏
        page.evaluate("window.__atlas.openTour(0); window.__atlas.finishTween()")
        shot(page, "tour.png", 1100)
        page.evaluate("window.__atlas.closeTour(true); window.__atlas.finishTween()")
        page.wait_for_timeout(650)

        # 指南截图（供使用说明/预览，不影响三张主图）
        page.evaluate("window.__atlas.openGuide()")
        shot(page, "guide.png", 500)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
