"""新手导览回归：首次访问自动出现、6 步场景切换、键盘/圆点、跳过与重新打开。"""
from pathlib import Path
import os
import shutil
import sys
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = (ROOT / "docs" / "index.html").resolve().as_uri()
ARGS = ["--enable-webgl", "--ignore-gpu-blocklist", "--use-angle=swiftshader", "--disable-gpu-sandbox"]


def find_chrome():
    env = os.environ.get("CHROME_PATH")
    if env and Path(env).exists():
        return env
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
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


def main():
    errors = []
    with sync_playwright() as p:
        launch_kwargs = {"headless": True, "args": ARGS}
        chrome = find_chrome()
        if chrome:
            launch_kwargs["executable_path"] = chrome
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL, wait_until="load", timeout=120000)
        page.wait_for_function("window.__atlasReady === true", timeout=90000)
        page.wait_for_function("window.__atlas.getTourState().active === true", timeout=10000)
        assert page.locator("#tour").is_visible()
        assert page.evaluate("document.body.classList.contains('tour-open')")
        assert page.evaluate("getComputedStyle(document.getElementById('inspector')).visibility") == "hidden"
        assert "数字体重" in page.locator("#tour-title").inner_text()
        assert page.locator("#tour-prev").is_disabled()
        print("[ok] 首次访问自动进入人话导览；普通仪表盘隐藏，只留下 3D 场景和讲解卡")

        expected = [
            (1, "atlas", 20, 126, "expert", "柱高不是"),
            (2, "atlas", 20, 126, "layer", "青蓝和金色"),
            (3, "atlas", 20, 126, "layer", "粉色圆环"),
            (4, "star", 20, 126, "expert", "星图"),
            (5, "terrain", 30, 104, "expert", "地形"),
        ]
        for step, mode, layer, expert, detail, needle in expected:
            page.locator("#tour-next").click()
            page.wait_for_timeout(250)
            s = page.evaluate("window.__atlas.getState()")
            ts = page.evaluate("window.__atlas.getTourState()")
            assert ts == {"active": True, "step": step, "total": 6}, ts
            assert (s["mode"], s["layer"], s["expert"], s["detail"]) == (mode, layer, expert, detail), (step, s)
            assert needle in page.locator("#tour-title").inner_text(), page.locator("#tour-title").inner_text()
            assert page.locator(f'.tour-dot[data-step="{step}"]').evaluate("e => e.classList.contains('active')")
            print(f"[ok] 第 {step + 1} 步 → {mode} / L{layer:02d} / E{expert:03d}：{page.locator('#tour-title').inner_text()}")
        assert page.locator("#tour-next").inner_text().strip() == "开始探索 →"
        assert page.locator("#tour-body").inner_text().find("512×2048") >= 0

        # 圆点可回跳；键盘左右可切换
        page.locator('.tour-dot[data-step="1"]').click()
        page.wait_for_timeout(200)
        assert page.evaluate("window.__atlas.getTourState().step") == 1
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(200)
        assert page.evaluate("window.__atlas.getTourState().step") == 2
        page.keyboard.press("ArrowLeft")
        page.wait_for_timeout(200)
        assert page.evaluate("window.__atlas.getTourState().step") == 1
        print("[ok] 进度圆点可回跳，← / → 可切换步骤")

        # 跳到末步并开始探索：回到全景，普通面板恢复，自动环绕恢复
        page.locator('.tour-dot[data-step="5"]').click()
        page.wait_for_timeout(200)
        page.locator("#tour-next").click()
        page.wait_for_timeout(250)
        assert not page.evaluate("window.__atlas.getTourState().active")
        assert not page.locator("#tour").is_visible()
        s = page.evaluate("window.__atlas.getState()")
        assert s["mode"] == "atlas" and s["layer"] == 20 and s["detail"] == "layer" and s["autoRotate"] is True, s
        assert page.evaluate("localStorage.getItem('qwen4-atlas-tour-v1')") == "1"
        assert page.locator("#inspector").is_visible()
        print("[ok] 点“开始探索”退出导览 → 回到全景、仪表盘恢复、自动环绕恢复")

        # 手动按钮可重新打开；跳过也会回到正常界面
        page.locator("#tour-btn").click()
        page.wait_for_timeout(250)
        assert page.evaluate("window.__atlas.getTourState()") == {"active": True, "step": 0, "total": 6}
        assert page.evaluate("window.__atlas.getState().autoRotate") is False
        page.locator("#tour-skip").click()
        page.wait_for_timeout(250)
        assert not page.evaluate("window.__atlas.getTourState().active")
        assert page.evaluate("window.__atlas.getState().autoRotate") is True
        print("[ok] “带你读懂”按钮可重开导览；“跳过导览”干净退出")

        # 读图指南里也能进入导览
        page.locator("#guide-btn").click()
        assert page.locator("#guide").evaluate("e => e.open")
        page.locator("#guide-tour-btn").click()
        page.wait_for_timeout(300)
        assert not page.locator("#guide").evaluate("e => e.open")
        assert page.evaluate("window.__atlas.getTourState().active") is True
        page.keyboard.press("Escape")
        page.wait_for_timeout(250)
        assert not page.evaluate("window.__atlas.getTourState().active")
        print("[ok] 读图指南内入口与 Esc 退出均正常")

        # 手机竖屏：导览卡在视口内、场景仍可见、按钮可点
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1)
        mobile.goto(URL, wait_until="load", timeout=120000)
        mobile.wait_for_function("window.__atlasReady === true", timeout=90000)
        mobile.wait_for_function("window.__atlas.getTourState().active === true", timeout=10000)
        mobile.evaluate("document.getElementById('tour').style.animation = 'none'")
        mobile.wait_for_timeout(150)
        rect = mobile.locator("#tour").bounding_box()
        assert rect and rect["x"] >= 0 and rect["x"] + rect["width"] <= 390 and rect["y"] + rect["height"] <= 844, rect
        assert mobile.locator("#tour-next").is_visible()
        mobile.locator("#tour-next").click()
        mobile.wait_for_timeout(250)
        assert mobile.evaluate("window.__atlas.getTourState().step") == 1
        mobile.close()
        print("[ok] 390×844 手机竖屏导览不溢出、可翻页")

        assert not errors, errors
        print("TOUR CHECKS PASSED")
        browser.close()


if __name__ == "__main__":
    main()
