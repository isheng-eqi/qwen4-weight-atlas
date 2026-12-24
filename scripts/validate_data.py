"""独立抽检：重新反量化 L30 的 gate 专家矩阵，与 JSON / terrain.bin 交叉核对。"""
from pathlib import Path
import os
import sys
import json
import numpy as np
from gguf import GGUFReader, quants

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("QWEN4_GGUF", "models/Qwen4-35B-A3B-Heretic-SMX3_XL.gguf"))
if not MODEL.exists():
    print("找不到本地 GGUF。设置 QWEN4_GGUF 指向文件后，再运行原始权重抽检。", file=sys.stderr)
    sys.exit(2)
data = json.loads((ROOT / "data" / "model_data.json").read_text(encoding="utf-8"))
terrain = np.fromfile(ROOT / "data" / "terrain.bin", dtype="<u2").reshape(40, 256, 16, 32)

assert data["totals"]["layers"] == 40 and data["totals"]["tensors"] == 882
assert 0 <= MODEL.stat().st_size - data["totals"]["bytes"] < 20_000_000
assert data["totals"]["bytes"] == sum(t["bytes"] for t in data["tensors"])
assert data["totals"]["elements"] == sum(t["elements"] for t in data["tensors"])
assert abs(data["totals"]["bytes"] / 1e9 - 30.891770368) < 1e-9
assert sum(l["bytes"] for l in data["layers"]) + sum(t["bytes"] for t in data["tensors"] if t["layer"] is None) == data["totals"]["bytes"]
assert sum(g["bytes"] for g in data["groups"]) == data["totals"]["bytes"]
print("[ok] 882 张量、40 层与分组字节完全闭合")

r = GGUFReader(str(MODEL))
for l, e, part in [(30, 104, "gate"), (39, 182, "gate"), (13, 25, "down")]:
    t = next(t for t in r.tensors if t.name == f"blk.{l}.ffn_{part}_exps.weight")
    a = quants.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
    ex = a[e].reshape(-1)
    rms = float(np.sqrt(np.mean(ex.astype(np.float64) ** 2)))
    reported = data["layers"][l]["expert"][f"{part}_rms"][e]
    assert abs(rms - reported) < 2e-7, (l, e, part, rms, reported)
    print(f"[ok] L{l:02d}/E{e:03d} {part} RMS 独立复算 {rms:.7f} == JSON {reported:.7f}")
    if part == "gate":
        blocks = a[e].reshape(16, 32, 32, 64).astype(np.float64)
        block_rms = np.sqrt(np.mean(blocks * blocks, axis=(1, 3)))
        lo = data["layers"][l]["expert"]["energy_lo"][e]
        hi = data["layers"][l]["expert"]["energy_hi"][e]
        assert abs(block_rms.min() - lo) < 2e-6 and abs(block_rms.max() - hi) < 2e-6, (block_rms.min(), lo, block_rms.max(), hi)
        restored = lo + terrain[l, e].astype(np.float64) / 65535.0 * (hi - lo)
        err = float(np.max(np.abs(restored - block_rms)))
        assert err < (hi - lo) / 65535.0 + 1e-6, err
        print(f"     gate 局部 RMS：{lo:.5f}–{hi:.5f}，地形 uint16 最大误差 {err:.2e}")
    del a

l = 20
top = max(range(256), key=lambda e: data["layers"][l]["expert"]["rms"][e])
assert top == 126
print(f"[ok] L20 综合 RMS 最大专家 E{top:03d}，RMS={data['layers'][l]['expert']['rms'][top]:.5f}")
print("DATA VALIDATION PASSED")
