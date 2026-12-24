"""把三张 1920×1080 成品图拼成一张便于分享的三视图总览。"""
from pathlib import Path
import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
OUT = ASSETS / "overview.png"
W, H = 2640, 910
M, GAP = 44, 24
BG = "#050a12"
INK = "#edf7f6"
MUTED = "#88a6b1"
ACCENT = ["#59e3d6", "#ffd176", "#7fe6ea"]

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
# 背景柔光
glow = Image.new("RGB", (W, H), BG)
gd = ImageDraw.Draw(glow)
gd.ellipse((W * 0.28, 80, W * 0.72, H * 1.1), fill="#0b1d2c")
glow = glow.filter(ImageFilter.GaussianBlur(120))
img = Image.blend(img, glow, 0.55)
d = ImageDraw.Draw(img)

def font(kind, size):
    """优先用环境变量 CJK_FONT；否则寻找常见中文字体，保证中文不出现方框。"""
    env = os.environ.get("CJK_FONT")
    candidates = []
    if env:
        candidates.append(env)
    win = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if kind == "bold":
        candidates += [win / "msyhbd.ttc", "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]
    elif kind == "mono":
        candidates += [win / "bahnschrift.ttf", "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    else:
        candidates += [win / "msyh.ttc", "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]
    for f in candidates:
        try:
            return ImageFont.truetype(str(f), size)
        except Exception:
            pass
    return ImageFont.load_default()

f_kicker = font("mono", 20)
f_title = font("bold", 46)
f_sub = font("regular", 22)
f_num = font("mono", 24)
f_cap = font("bold", 29)
f_desc = font("regular", 18)
f_foot = font("regular", 18)

d.text((M, 26), "QWEN4  /  WEIGHT ATLAS  /  THREE VIEWS", font=f_kicker, fill="#57dfd4")
d.text((M, 54), "一座模型，三种尺度：从 40 层全景到单个专家的权重地形", font=f_title, fill=INK)
sub = "本地 Qwen4-35B-A3B-Heretic-SMX3_XL.gguf 实测   ·   55.52B 张量元素   ·   30.89 GB   ·   40 层 × 256 路由专家"
d.text((M, 116), sub, font=f_sub, fill=MUTED)
badge = "离线交互式 3D · 数据直接取自权重"
tw = d.textlength(badge, font=f_desc)
d.rounded_rectangle((W - M - tw - 30, 58, W - M, 94), radius=18, fill="#102b35", outline="#2c6771", width=1)
d.text((W - M - tw - 15, 64), badge, font=f_desc, fill="#c7f6ef")

cards = [
    ("01", "全景 · 四十层环形工厂", "atlas.png", "每层 256 根专家柱 · 内环是稠密骨干 · 底部粉环是 14.08 GB 的 Engram 查表", "专家柱高 / 外移 / 亮度 = 层内综合 RMS · 青蓝 GDN / 暖金 QSA"),
    ("02", "专家 · 256 个路由专家", "experts.png", "把 L20 拆成 4 环 × 64 颗晶体 · 每 token 只选 Top-8 个路由专家", "柱高与亮度 = gate / up / down 综合 RMS · 点击晶体看三个矩阵"),
    ("03", "地形 · 单个专家的权重微地形", "terrain.png", "L30 / E104 的 gate 矩阵 512×2048 → 16×32 个 32×64 局部 RMS 块", "山峰 = 权重幅值较大 · 谷地较平缓 · 颜色由青蓝过渡到金橙"),
]
cw = (W - 2 * M - 2 * GAP) // 3
ch = round(cw * 9 / 16)
y_img = 268
for i, (num, title, fn, desc, desc2) in enumerate(cards):
    x = M + i * (cw + GAP)
    d.rounded_rectangle((x, 164, x + cw, 196), radius=8, fill="#0a1723")
    d.text((x + 10, 166), num, font=f_num, fill=ACCENT[i])
    d.text((x + 52, 164), title, font=f_cap, fill=INK)
    shot = Image.open(ASSETS / fn).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw - 1, ch - 1), radius=20, fill=255)
    img.paste(shot, (x, y_img), mask)
    d.rounded_rectangle((x, y_img, x + cw - 1, y_img + ch - 1), radius=20, outline="#27404f", width=2)
    d.text((x + 4, y_img + ch + 16), desc, font=f_desc, fill="#c8dce1")
    d.text((x + 4, y_img + ch + 45), desc2, font=f_desc, fill=MUTED)

d.line((M, H - 66, W - M, H - 66), fill="#1e3442", width=1)
d.text((M, H - 49), "打开在线演示或 docs/index.html：拖拽旋转 · 滚轮缩放 · 点击下钻 · 1 / 2 / 3 切换三视图", font=f_foot, fill="#9bb9c3")
d.text((W - M - 500, H - 49), "所有数值来自本地 GGUF 反量化统计 · 高度与颜色做拉伸显示", font=f_foot, fill="#64818e")

img.save(OUT, optimize=True)
print("saved", OUT, img.size)
