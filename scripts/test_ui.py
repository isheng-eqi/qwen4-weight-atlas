"""浏览器端回归：真实打开单文件 HTML，检查三种视图、下钻、下拉定位、指南与键盘。"""
from pathlib import Path
import json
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
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def wait_mode(page, mode):
    page.wait_for_function("m => window.__atlas.getState().mode === m && !window.__atlas.getState().transitioning", arg=mode, timeout=30000)
    page.wait_for_timeout(650)


def scan_hover(page, x0, x1, y0, y1, step, wanted):
    """在画布区域扫描一个能拾取到目标类型的坐标。"""
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            page.mouse.move(x, y)
            page.wait_for_timeout(70)
            vis = page.locator("#tooltip").evaluate("e => e.classList.contains('visible')")
            if vis and wanted in page.locator("#tooltip").inner_text():
                return (x, y)
    return None


def main():
    errors, warnings = [], []
    with sync_playwright() as p:
        launch_kwargs = {"headless": True, "args": ARGS}
        chrome = find_chrome()
        if chrome:
            launch_kwargs["executable_path"] = chrome
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.add_init_script("try{localStorage.setItem('qwen4-atlas-tour-v1','1')}catch(e){}")
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else (warnings.append(m.text) if m.type == "warning" and "GL Driver" not in m.text else None))
        page.goto(URL, wait_until="load", timeout=120000)
        page.wait_for_function("window.__atlasReady === true", timeout=90000)
        page.evaluate("window.__atlas.freeze()")
        s = page.evaluate("window.__atlas.getState()")
        assert s["mode"] == "atlas" and s["detail"] == "layer" and s["layer"] == 20, s
        assert page.locator(".kpi-val").first.inner_text().replace("\n", " ").strip() == "55.52 B"
        assert "L20 · 门控线性注意力" in page.locator("#inspector").inner_text()
        assert "拆开这一层" in page.locator("#inspector").inner_text()
        print("[ok] 初始全景 + 左侧实测 KPI + L20 层详情")

        # 切到星图
        page.locator("[data-action='to-star']").click()
        wait_mode(page, "star")
        assert page.evaluate("window.__atlas.getState().expert") == 126
        assert "专家 E126" in page.locator("#inspector").inner_text()
        assert page.locator(".mode-btn.active").inner_text().startswith("02")
        print("[ok] 拆开一层 → 星图 + E126 详情")

        # 星图拾取并点击另一个专家
        xy = scan_hover(page, 520, 900, 480, 840, 26, "路由专家")
        assert xy, "未能在星图拾取到专家"
        before = page.evaluate("window.__atlas.getState().expert")
        page.mouse.click(*xy)
        page.wait_for_timeout(450)
        after = page.evaluate("window.__atlas.getState().expert")
        assert after != before, (xy, before, after)
        print(f"[ok] 星图真实指针拾取/点击：{xy} → E{after:03d}")

        # 切换到 down 为 IQ4_XS 的 L13，确认量化类型展示正确
        page.select_option("#layer-select", "13")
        page.wait_for_timeout(650)
        text = page.locator("#inspector").inner_text()
        assert "gate/up Q3_K" in text and "down IQ4_XS" in text, text[:600]
        assert page.evaluate("window.__atlas.getState().layer") == 13
        print("[ok] 层选择器切到 L13，正确显示 gate/up Q3_K + down IQ4_XS")

        # 进入地形
        page.locator("[data-action='to-terrain']").click()
        wait_mode(page, "terrain")
        assert page.locator(".mode-btn.active").inner_text().startswith("03")
        assert "看权重地形" not in page.locator("#inspector").inner_text()
        # 地形表面拾取（选一个靠近画面中央的位置）
        xy2 = scan_hover(page, 760, 1180, 470, 680, 30, "GATE 局部能量")
        assert xy2, "未能在地形表面拾取局部能量块"
        tool = page.locator("#tooltip").inner_text()
        assert "局部 RMS" in tool and "相对均值" in tool
        print(f"[ok] 地形真实指针拾取：{xy2} → {tool.splitlines()[1]}")

        # 改选另一层后地形重建
        page.select_option("#layer-select", "39")
        page.wait_for_timeout(700)
        assert page.evaluate("window.__atlas.getState().layer") == 39
        assert "L39" in page.locator("#mode-caption").inner_text()
        assert "E" in page.locator("#mode-caption").inner_text()
        print("[ok] 地形中切到 L39，标题/选中专家/地形同步更新")

        # 指南 dialog
        page.locator("#guide-btn").click()
        assert page.locator("#guide").evaluate("e => e.open")
        assert "读图指南" in page.locator("#guide").inner_text()
        page.locator("#guide-close").click()
        assert not page.locator("#guide").evaluate("e => e.open")
        print("[ok] 读图指南打开/关闭")

        # 键盘返回全景；再次选层
        page.keyboard.press("1")
        wait_mode(page, "atlas")
        assert page.evaluate("window.__atlas.getState().detail") == "layer"
        page.keyboard.press("2")
        wait_mode(page, "star")
        page.keyboard.press("3")
        wait_mode(page, "terrain")
        print("[ok] 1/2/3 键盘切换三视图")

        # 自动环绕按钮
        page.locator("#auto-btn").click()
        assert page.locator("#auto-btn").get_attribute("aria-pressed") == "true"
        page.locator("#auto-btn").click()
        assert page.locator("#auto-btn").get_attribute("aria-pressed") == "false"
        print("[ok] 自动环绕按钮切换 aria-pressed")

        # 重置视角可点击
        page.locator("#reset-btn").click()
        page.wait_for_timeout(1100)
        assert page.evaluate("window.__atlas.getState().transitioning") is False
        print("[ok] 重置视角完成")

        # 手机竖屏：默认收起详情抽屉，按钮可展开，三视图入口仍在
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1)
        mobile.add_init_script("try{localStorage.setItem('qwen4-atlas-tour-v1','1')}catch(e){}")
        mobile.goto(URL, wait_until="load", timeout=120000)
        mobile.wait_for_function("window.__atlasReady === true", timeout=90000)
        assert mobile.evaluate("document.body.classList.contains('sheet-collapsed')")
        assert mobile.locator("#sheet-toggle").get_attribute("aria-expanded") == "false"
        mobile.locator("#sheet-toggle").click()
        assert not mobile.evaluate("document.body.classList.contains('sheet-collapsed')")
        assert mobile.locator("#sheet-toggle").get_attribute("aria-expanded") == "true"
        assert mobile.locator("#inspector").is_visible()
        mobile.close()
        print("[ok] 390×844 手机竖屏：详情抽屉默认收起 / 可展开")

        assert not errors, errors
        print("ALL UI CHECKS PASSED; warnings:", len(warnings))
        browser.close()


if __name__ == "__main__":
    main()
