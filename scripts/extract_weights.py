"""从本地 GGUF 直接提取 3D 权重图谱数据。

只读取 GGUF 元数据、张量表与必要的反量化数据；不会修改模型文件。
输出:
  data/model_data.json  — 结构、量化类型、逐专家统计
  data/terrain.bin      — 40×256 个门控专家的 16×32 局部 RMS 能量地形 (uint16)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from gguf import GGUFReader, quants

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(os.environ.get("QWEN4_GGUF", "models/Qwen4-35B-A3B-Heretic-SMX3_XL.gguf"))
R = None  # 每个工作进程自己的只读 GGUFReader

COMPONENTS = {
    "mixer": lambda n: any(k in n for k in (
        "attn_qkv_gate", "ssm_out", "ssm_beta_alpha", "ssm_conv1d", "ssm_a", "ssm_dt.bias", "ssm_norm",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm", "attn_k_norm", "indexer.",
    )),
    "shared": lambda n: "shexp" in n,
    "router": lambda n: n.endswith("ffn_gate_inp.weight"),
    "hyper": lambda n: ".hc_" in n,
    "engram": lambda n: ".ple_" in n,
}


def component_of(name: str) -> str:
    for key, pred in COMPONENTS.items():
        if pred(name):
            return key
    return "other"


def tensor_family(name: str) -> str:
    if name.startswith("blk."):
        rest = name.split(".", 2)[2]
        if "_exps." in rest:
            return "expert_" + rest.replace("ffn_", "").replace("_exps.weight", "")
        rest = rest.replace(".weight", "")
        if "shexp" in rest:
            return "shared_expert"
        if rest.startswith("attn_qkv") or rest.startswith("ssm_") or rest.startswith("attn_") or rest.startswith("indexer."):
            return "mixer"
        if rest.startswith("hc_"):
            return "hyper_connection"
        if rest.startswith("ffn_gate_inp"):
            return "router"
        if rest.startswith("ple_"):
            return "engram"
        return "other"
    if name == "per_layer_token_embd.weight":
        return "engram_table"
    if name in ("token_embd.weight", "output.weight"):
        return "vocabulary"
    if name.startswith("output_hc"):
        return "hyper_connection"
    return "other"


def full_stats(arr: np.ndarray) -> tuple[float, float, float]:
    a = arr.reshape(-1)
    sumsq = float(np.einsum("i,i->", a, a, dtype=np.float64))
    n = int(a.size)
    return math.sqrt(sumsq / n), float(np.abs(a).mean(dtype=np.float64)), float(np.abs(a).max())


def init_worker(path: str):
    global R
    R = GGUFReader(path)


def analyze_layer(layer: int) -> dict:
    """反量化一层专家，得到每个专家的范数与门控矩阵局部能量。"""
    t0 = time.time()
    out = {"layer": layer, "tensors": []}
    parts = {}
    energy_raw = None
    for part in ("gate", "up", "down"):
        t = next(t for t in R.tensors if t.name == f"blk.{layer}.ffn_{part}_exps.weight")
        a = quants.dequantize(t.data, t.tensor_type)
        flat = a.reshape(a.shape[0], -1)
        sumsq = np.einsum("ij,ij->i", flat, flat, dtype=np.float64)
        parts[part] = np.sqrt(sumsq / flat.shape[1])
        if part == "gate":
            # gate: [256 专家, 512 行, 2048 列] → 16×32 个 32×64 小块，逐块求 RMS。
            g = a.reshape(256, 16, 32, 32, 64)
            sq = g * g
            energy_raw = np.sqrt(np.mean(sq, axis=(2, 4), dtype=np.float32))
            del sq
        del a, flat, sumsq
    g2, u2, d2 = parts["gate"] ** 2, parts["up"] ** 2, parts["down"] ** 2
    combined = np.sqrt((g2 + u2 + d2) / 3.0)

    rt = next(t for t in R.tensors if t.name == f"blk.{layer}.ffn_gate_inp.weight")
    router = quants.dequantize(rt.data, rt.tensor_type).astype(np.float32, copy=False)
    router_rms = np.sqrt(np.mean(router * router, axis=1, dtype=np.float64))

    lo = energy_raw.reshape(256, -1).min(axis=1).astype(np.float64)
    hi = energy_raw.reshape(256, -1).max(axis=1).astype(np.float64)
    # 每个专家独立归一化，保留原始 lo/hi；高度与颜色都使用这个真实范围。
    norm = (energy_raw - lo[:, None, None].astype(np.float32)) / (hi - lo + 1e-12)[:, None, None].astype(np.float32)
    q = np.clip(np.rint(norm * 65535.0), 0, 65535).astype("<u2")
    out["terrain"] = q.tobytes()
    out["expert"] = {
        "quant": next(t.tensor_type.name for t in R.tensors if t.name == f"blk.{layer}.ffn_gate_exps.weight"),
        "gate_rms": np.round(parts["gate"], 7).tolist(),
        "up_rms": np.round(parts["up"], 7).tolist(),
        "down_rms": np.round(parts["down"], 7).tolist(),
        "rms": np.round(combined, 7).tolist(),
        "router_rms": np.round(router_rms, 7).tolist(),
        "energy_lo": np.round(lo, 7).tolist(),
        "energy_hi": np.round(hi, 7).tolist(),
    }

    for t in R.tensors:
        if not t.name.startswith(f"blk.{layer}.") or "_exps." in t.name:
            continue
        a = quants.dequantize(t.data, t.tensor_type)
        rms, mean_abs, max_abs = full_stats(a)
        out["tensors"].append({"name": t.name, "rms": rms, "mean_abs": mean_abs, "max_abs": max_abs})
        del a
    out["seconds"] = round(time.time() - t0, 2)
    return out


def metadata_value(field):
    v = field.contents()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, bytes):
        return f"<{len(v)} bytes>"
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="只处理前 2 层，用于调试")
    args = ap.parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        ap.error("找不到 GGUF。请用 --model 指向本地文件，或设置环境变量 QWEN4_GGUF。")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    print("读取 GGUF 元数据…", flush=True)
    reader = GGUFReader(str(model_path))
    file_size = model_path.stat().st_size
    tensors = []
    for t in reader.tensors:
        m = re.match(r"blk\.(\d+)\.", t.name)
        tensors.append({
            "name": t.name,
            "layer": int(m.group(1)) if m else None,
            "family": tensor_family(t.name),
            "component": component_of(t.name) if m else ("engram" if t.name == "per_layer_token_embd.weight" else ("vocab" if t.name in ("token_embd.weight", "output.weight") else "output")),
            "qtype": t.tensor_type.name,
            "shape": [int(x) for x in t.shape],
            "elements": int(t.n_elements),
            "bytes": int(t.n_bytes),
            "bpw": round(t.n_bytes * 8.0 / t.n_elements, 4),
        })
    total_elements = sum(t["elements"] for t in tensors)
    total_bytes = sum(t["bytes"] for t in tensors)

    wanted_prefixes = (
        "general.architecture", "general.name", "general.base_model.0", "general.tags", "general.file_type",
        "qwen4exp.block_count", "qwen4exp.context_length", "qwen4exp.embedding_length", "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv", "qwen4exp.expert_count", "qwen4exp.expert_used_count",
        "qwen4exp.expert_feed_forward_length", "qwen4exp.expert_shared_feed_forward_length", "qwen4exp.ssm.inner_size",
        "qwen4exp.ssm.state_size", "qwen4exp.ssm.conv_kernel", "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank", "qwen4exp.attention.indexer.top_k", "qwen4exp.full_attention_interval",
        "qwen4exp.ple.layers", "qwen4exp.ple.ngram_size", "qwen4exp.embedding_length_per_layer_input",
        "qwen4exp.rope.freq_base", "qwen4exp.attention.layer_norm_rms_epsilon", "quantize.imatrix.file",
    )
    meta = {}
    for k, f in reader.fields.items():
        if k.startswith(wanted_prefixes):
            v = metadata_value(f)
            if isinstance(v, (str, int, float, bool, list)):
                meta[k] = v

    # 全模型量化类型分布
    type_mix = defaultdict(lambda: {"count": 0, "elements": 0, "bytes": 0})
    for t in tensors:
        z = type_mix[t["qtype"]]
        z["count"] += 1; z["elements"] += t["elements"]; z["bytes"] += t["bytes"]
    type_mix = [{"type": k, **v} for k, v in sorted(type_mix.items(), key=lambda kv: -kv[1]["bytes"])]

    # 全局张量统计（巨量 PLE 表采用均匀抽样，避免无谓的反量化 20B 个值）。
    print("统计全局张量（词表、输出头、Engram 表抽样）…", flush=True)
    global_stats = {}
    for t in reader.tensors:
        if t.name.startswith("blk.") or "_exps." in t.name:
            continue
        if t.name == "per_layer_token_embd.weight":
            # 仅对有效查表区间均匀抽样 128 段 × 256 行。
            valid_rows = 160_003_086
            rows = []
            for j in range(128):
                st = int((valid_rows - 256) * j / 127) // 8 * 8
                rows.append(quants.dequantize(t.data[st:st + 256], t.tensor_type))
            a = np.concatenate(rows, axis=0)
            rms, mean_abs, max_abs = full_stats(a)
            global_stats[t.name] = {"rms": rms, "mean_abs": mean_abs, "max_abs": max_abs, "sampled": True, "sample_rows": int(a.shape[0])}
            del a, rows
        else:
            a = quants.dequantize(t.data, t.tensor_type)
            rms, mean_abs, max_abs = full_stats(a)
            global_stats[t.name] = {"rms": rms, "mean_abs": mean_abs, "max_abs": max_abs, "sampled": False}
            del a

    print(f"并行反量化逐层专家（{args.workers} 进程）…", flush=True)
    layers_n = 2 if args.quick else 40
    layer_results = {}
    terrain = bytearray()
    with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(str(model_path),)) as ex:
        futs = {ex.submit(analyze_layer, l): l for l in range(layers_n)}
        for fut in cf.as_completed(futs):
            res = fut.result()
            l = res["layer"]
            layer_results[l] = res
            print(f"  layer {l:02d} 完成 ({res['seconds']} s)", flush=True)
    for l in range(layers_n):
        terrain.extend(layer_results[l]["terrain"])

    all_tensor_stats = dict(global_stats)
    for l in range(layers_n):
        for s in layer_results[l]["tensors"]:
            all_tensor_stats[s["name"]] = {k: s[k] for k in ("rms", "mean_abs", "max_abs")} | {"sampled": False}
    for t in tensors:
        s = all_tensor_stats.get(t["name"])
        if s:
            t.update(s)
        elif "_exps." in t["name"]:
            t["aggregate"] = True

    layers = []
    for l in range(layers_n):
        ts = [t for t in tensors if t["layer"] == l]
        exts = [t for t in ts if "_exps." in t["name"]]
        dense = [t for t in ts if "_exps." not in t["name"]]
        er = layer_results[l]["expert"]
        comp = {}
        for c in ("mixer", "shared", "router", "hyper", "engram"):
            cts = [t for t in dense if t["component"] == c]
            if not cts:
                continue
            el = sum(t["elements"] for t in cts)
            ss = sum(all_tensor_stats[t["name"]]["rms"] ** 2 * t["elements"] for t in cts)
            comp[c] = {"elements": el, "bytes": sum(t["bytes"] for t in cts), "rms": math.sqrt(ss / el), "count": len(cts)}
        ss = sum(all_tensor_stats[t["name"]]["rms"] ** 2 * t["elements"] for t in dense)
        el = sum(t["elements"] for t in dense)
        qmix = defaultdict(int)
        for t in ts:
            qmix[t["qtype"]] += t["bytes"]
        layers.append({
            "i": l,
            "kind": "QSA" if any(t["name"].endswith("attn_q.weight") for t in dense) else "GDN",
            "kind_zh": "稀疏注意力" if any(t["name"].endswith("attn_q.weight") for t in dense) else "门控线性注意力",
            "elements": sum(t["elements"] for t in ts),
            "bytes": sum(t["bytes"] for t in ts),
            "expert_bytes": sum(t["bytes"] for t in exts),
            "expert_elements": sum(t["elements"] for t in exts),
            "dense_bytes": sum(t["bytes"] for t in dense),
            "dense_elements": el,
            "dense_rms": math.sqrt(ss / el),
            "components": comp,
            "quant_bytes": dict(qmix),
            "expert": er,
        })

    # 文件中的实际分组占比
    group = defaultdict(lambda: {"elements": 0, "bytes": 0, "tensors": 0})
    for t in tensors:
        if "_exps." in t["name"]:
            g = "routed_experts"
        elif t["name"] == "per_layer_token_embd.weight":
            g = "engram_table"
        elif t["name"] in ("token_embd.weight", "output.weight"):
            g = "vocabulary"
        elif t["layer"] is not None:
            g = "layer_dense"
        else:
            g = "output_mix"
        group[g]["elements"] += t["elements"]; group[g]["bytes"] += t["bytes"]; group[g]["tensors"] += 1
    group = [{"id": k, **v} for k, v in group.items()]

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": model_path.name, "filename": model_path.name, "size_bytes": file_size,
            "header_bytes": total_bytes, "model_family": "Qwen4-35B-A3B-Heretic",
            "quant": "SMX3_XL", "note": "GGUF 为只读来源；全部统计直接取自本地文件。",
        },
        "meta": meta,
        "totals": {"tensors": len(tensors), "elements": total_elements, "bytes": total_bytes, "layers": layers_n,
                   "routed_experts": layers_n * 256 if not args.quick else layers_n * 256},
        "type_mix": type_mix, "groups": group,
        "layers": layers,
        "tensors": tensors,
        "terrain": {"layout": [layers_n, 256, 16, 32], "encoding": "uint16_le, per-expert min-max normalized",
                    "raw_unit": "RMS of dequantized gate weight", "file": "terrain.bin"},
        "notes": {
            "rms": "反量化后的均方根，衡量典型权重幅值，不等于重要性或激活频率。",
            "router_rms": "路由器 ffn_gate_inp 每一列（专家）的均方根；只是门控权重幅值，不代表路由命中率。",
            "energy": "每个专家 gate 矩阵按 32×64 权重块求 RMS，共 16×32 块；保存原始 min/max。",
            "engram": "per_layer_token_embd 的 RMS 为 128 段 × 256 行的均匀抽样。",
        },
    }
    (outdir / "terrain.bin").write_bytes(bytes(terrain))
    (outdir / "model_data.json").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"完成: {outdir/'model_data.json'} ({(outdir/'model_data.json').stat().st_size/1e6:.2f} MB), terrain.bin ({len(terrain)/1e6:.2f} MB)")
    print(f"总计: {total_elements:,} 元素, {total_bytes:,} 字节, {len(tensors)} 张量")


if __name__ == "__main__":
    main()
