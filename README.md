# Qwen4 Weight Atlas · 权重星图

> 把本地 30.89 GB 的 Qwen4-35B-A3B-Heretic GGUF 权重，变成一座可以旋转、下钻、逐块查看的立体星图。
>
> **第一次看不懂？** 打开页面会自动进入 6 步“人话导览”：不讲公式，先用“40 层楼、256 个小组、底部大字典”带你走一遍。

[**在线体验 →**](https://isheng-eqi.github.io/qwen4-weight-atlas/) · [离线单文件](docs/index.html) · [三视图总览](docs/assets/overview.png)

![Qwen4 权重星图三视图总览](docs/assets/overview.png)

这不是架构示意图。图里的每一根专家晶体、每一条内环弧线、每一块地形，都是从本地 `Qwen4-35B-A3B-Heretic-SMX3_XL.gguf` 直接读取、反量化并统计出来的。仓库不包含模型权重，只包含可视化源码、离线成品与聚合统计结果。

## 🧑‍🏫 看不懂？先看 6 步人话导览

![6 步人话导览首屏](docs/assets/tour.png)

第一次打开在线版或离线版，会自动弹出**新手导览**。它会暂时收起两边密密麻麻的数字面板，只留下 3D 场景和一张讲解卡，并自动把镜头移到对应位置：

1. **先记住一句话**：这是模型“数字体重”的立体地图，不是大脑扫描；位置、高度/亮度、颜色分别告诉你“在哪、数值多大、哪一类”。
2. **楼层、专家和柱高**：40 层楼、每层 256 个专家、每 token 只叫醒 8 个；只点亮 L20 这一圈，其余 39 层压暗；柱高不是“能力值”。
3. **颜色与内圈**：青蓝 GDN 30 层、暖金 QSA 10 层，颜色不是好坏；内圈粗弧线是公共部分，四条细丝是超连接主干道。
4. **底部粉环**：镜头拉到模型底部，看占全盘 45.6% 的 Engram“大字典”；解释为什么名字叫 35B-A3B、文件里却有 55.52B 个数字。
5. **拆开一层**：切到 L20 的 256 专家星图，看 E126 为什么被白色高亮。
6. **权重地形**：切到 L30/E104 的 gate 局部能量地形，山高只是局部权重幅值更大，不是模型的想法。

每一步都有一句“**一句话记住**”。可以点圆点跳步、按 `←` / `→` 翻页、按 `Esc` 或“跳过导览，直接看”退出；退出后回到完整全景。之后想重看，点右上角 **“带你读懂”**，或在“读图指南”里点“打开 6 步人话导览”。

## ✨ 三种尺度

| 视图 | 看什么 | 怎么读 |
|---|---|---|
| **01 全景 · Atlas** | 40 层环形工厂 | 每层 256 根专家柱，共 10,240 个路由专家；柱高、外移与亮度表示层内综合 RMS；青蓝 GDN 层，暖金 QSA 层；内圈弧线是稠密骨干，粉环是 Engram 查表，四条细丝是超连接残差流 |
| **02 专家 · Star Map** | 拆开任意一层 | 4 环 × 64 颗晶体；柱高与亮度来自该专家 `gate / up / down` 的真实反量化 RMS；右侧给出层内排名、三矩阵 RMS、路由列 RMS 与量化类型 |
| **03 地形 · Terrain** | 单个专家的 gate 矩阵 | 512×2048 权重切成 16×32 个 32×64 小块，逐块求 RMS；峰为高能区，谷为低能区，悬停可看每一块的真实数值 |

在线版和离线版功能完全相同：

- 拖拽旋转、滚轮缩放、悬停提示、点击选择
- 首次访问自动进入 6 步人话导览，随时可从右上角“带你读懂”重看
- 点击“拆开这一层”进入 256 专家星图，**双击专家柱**也可直接下钻
- 任意选择层 / 专家，查看 `gate`、`up`、`down`、`router_rms`、量化类型
- 内嵌中文“读图指南”，说明编码、口径与边界
- 手机竖屏自动拉远相机，详情放入可收起的底部抽屉
- 单文件 HTML 约 15.6 MB，Three.js 与数据全部内嵌，断网可用

## 🔎 从文件里量出来的发现

本地权重来源：`Qwen4-35B-A3B-Heretic-SMX3_XL.gguf`，GGUF v3，30,902,775,424 字节（30.90 GB）。图内统计覆盖 882 个张量、55,518,065,792 个张量元素、40 层与 10,240 个路由专家。

| 部分 | 张量元素 | 字节 | 占 30.89 GB |
|---|---:|---:|---:|
| Engram 查表 `per_layer_token_embd` | 20.480B | 14.080 GB | 45.58% |
| 路由专家（40 层 × 256 × gate/up/down） | 32.212B | 14.032 GB | 45.42% |
| 层内稠密骨干（40 层非专家张量） | 1.804B | 1.813 GB | 5.87% |
| 词嵌入 + 输出头 | 1.017B | 0.958 GB | 3.10% |
| 输出混合 | 0.004B | 0.008 GB | 0.03% |

- **最大的两块几乎平分**：Engram 表 45.6%，路由专家 45.4%，稠密骨干只占 5.9%。
- **文件里的张量元素有 55.52B，不是 35B**：多出来的主要不是每 token 活跃计算，而是 20.48B 元素的 Engram 查表；每个 token 只按 n-gram 哈希取 16×128 个元素。本项目的 KPI 一律按文件实际张量统计。
- **每层 256 个专家，每 token 只选 Top-8**：另有 1 个始终工作的共享专家；40 层共 10,240 个路由专家。
- **每 4 层出现一次 QSA**：L03、07…39 共 10 层 QSA，其余 30 层是 GDN 门控线性注意力。
- **量化以 Q3_K 为主**：L13、17、21、22、23、36、38 的 `down` 专家矩阵使用 IQ4_XS；右侧面板按实际层显示。
- **示例读数**：L20 综合 RMS 最大的专家是 E126（0.02898，gate 0.02662 / up 0.03037 / down 0.02981）；预览地形 L30/E104 的 gate 局部 RMS 为 0.02477–0.06552。

> **口径提醒**：RMS 是反量化权重的典型幅值，不是重要性、质量、贡献度或激活频率。全景、星图和地形的高度/颜色都做了拉伸显示，真实数值始终在右侧与悬停提示里。`router_rms` 只是路由器列权重幅值，也不是路由命中率。

## 🚀 快速开始

### 直接看

- 在线版：<https://isheng-eqi.github.io/qwen4-weight-atlas/>
- 离线版：克隆后双击 [`docs/index.html`](docs/index.html)，用 Chrome / Edge 打开即可，不需要服务器或联网。

```bash
git clone https://github.com/isheng-eqi/qwen4-weight-atlas.git
cd qwen4-weight-atlas
# 双击 docs/index.html，或：
python -m http.server 8000 --directory docs
```

### 从本地 GGUF 重新提取

需要 Python 3.11+、Node.js 20+，以及约 32 GB 内存（提取脚本用 4 个工作进程逐层反量化；磁盘空间只需放权重与约 12 MB 的派生数据）。

```bash
python -m pip install -r requirements.txt
npm ci
# 先把 QWEN4_GGUF 设为你的 GGUF 路径（Windows PowerShell 示例）
$env:QWEN4_GGUF = "X:\models\qwen4\Qwen4-35B-A3B-Heretic-SMX3_XL.gguf"   # 换成你的真实路径
python scripts/extract_weights.py --workers 4 --out data   # 只读 GGUF，约 3 分钟
node scripts/build.mjs                                   # 重新打包 docs/index.html
python scripts/validate_data.py                           # 原始权重抽检
python scripts/test_ui.py                                # Playwright 真实浏览器回归
```

生成截图（可选，需要 Chrome / Edge；也可用 `CHROME_PATH` 指定浏览器）：

```bash
python scripts/capture.py
python scripts/make_overview.py
```

`extract_weights.py` 支持 `--model` 覆盖 `QWEN4_GGUF`；仓库已提交提取结果 [`data/model_data.json`](data/model_data.json) 与 [`data/terrain.bin`](data/terrain.bin)，所以不下载权重也能直接改界面并 `npm run build`。

## 🧬 数据到底是怎么来的

1. **目录统计**：读 GGUF v3 头、元数据与 882 个张量描述符，得到每个张量的形状、量化类型、精确元素数与字节数。
2. **逐专家反量化**：对 40 层 × 256 个专家的 `gate`、`up`、`down` 全部反量化（不是抽样替代逐专家统计），计算 `sqrt(mean(w²))`；综合 RMS = `sqrt((gate²+up²+down²)/3)`。
3. **局部能量地形**：对每个专家的 gate 矩阵（512×2048）按 32×64 分块，共 16×32=512 块，每块 2048 个权重求 RMS；每专家独立按原始 min/max 归一化为 uint16 存入 `data/terrain.bin`，原始 min/max 存在 JSON 中。
4. **稠密部分**：对每层所有非专家张量也做反量化统计，用于层内构成弧线与稠密 RMS。
5. **路由列 RMS**：来自 F32 的 `ffn_gate_inp` 每列均方根。
6. **Engram 表 RMS**：20.48B 元素整表统计代价高，仅用有效查表区间内 128 段 × 256 行 = 32,768 行均匀抽样估计；该值不参与任何 3D 柱高或地形。
7. **独立抽检**：重新反量化 L30/E104、L39/E182 的 gate 与 L13/E025 的 down，与 JSON 和地形二进制逐项核对；地形 uint16 最大还原误差 3.32×10⁻⁷。

## ✅ 验证

- 882 张量、40 层、分组字节完全闭合；文件大小与张量字节总和相差约 11 MB，为 GGUF 头、元数据与对齐开销。
- `scripts/validate_data.py` 原始权重抽检通过。
- `scripts/test_ui.py` 用真实无头 Chrome 跑通：初始全景、拆层进入星图、真实指针拾取/点击晶体、切换到 IQ4_XS 层、进入地形、悬停局部块、下拉换层、读图指南、键盘 1/2/3、自动环绕按钮、重置视角，以及 390×844 手机竖屏详情抽屉。无页面错误。
- `scripts/test_tour.py` 覆盖首次自动导览、6 步场景/镜头/文字、圆点与方向键、跳过、重开、读图指南入口，以及手机竖屏不溢出。
- 已在 1920×1080、1440×900、1366×768、1024×768、390×844 视口检查渲染。

## 📁 仓库结构

```text
qwen4-weight-atlas/
├─ docs/                    # GitHub Pages 站点：单文件 3D 应用 + 成品预览图
│  ├─ index.html            # 离线可用，Three.js 与数据内嵌
│  └─ assets/               # overview / atlas / experts / terrain / guide PNG
├─ data/
│  ├─ model_data.json       # 元数据、882 张量目录、逐层/逐专家统计
│  └─ terrain.bin           # 40×256×16×32 uint16 局部能量地形
├─ src/
│  ├─ main.js               # Three.js 场景、拾取、相机、面板与交互
│  ├─ style.css             # 桌面 / 手机响应式视觉
│  └─ template.html         # 单文件打包模板
├─ scripts/
│  ├─ extract_weights.py    # GGUF → 统计与地形（只读）
│  ├─ build.mjs             # esbuild 打包为 docs/index.html
│  ├─ validate_data.py      # 原始权重独立抽检
│  ├─ test_ui.py            # Playwright 交互回归
│  ├─ test_tour.py          # 6 步人话导览回归
│  ├─ capture.py            # 1920×1080 截图
│  └─ make_overview.py      # 三视图总览拼图
├─ package.json / package-lock.json
├─ requirements.txt
└─ LICENSE (MIT)
```

## 🧭 读图指南与边界

- **全景**：柱高、向外移动距离、亮度都映射该专家的综合 RMS，在层内按 min/max 拉伸；颜色只区分 GDN / QSA。内圈弧线长度按稠密部分元素数占比分配，粗细随对应部分 RMS 变化。Engram 粉环与顶部/底部圆盘是示意形状，大小主要用来提示其体量与位置；Engram 环的大小不代表 RMS。
- **人话导览**：第 1 步只点亮 L20、压暗其余层，是临时聚焦效果；退出导览会恢复完整 40 层，不改变任何统计数据。导览里的“楼层 / 小组 / 大字典 / 数字体重”都是帮助入门的类比，不是模型的字面结构。
- **星图**：4 环 × 64 顺序排列，柱高与亮度按层内 min/max 拉伸。中心 8 颗金色小珠只是“每 token 选 Top-8”的符号，不是某次真实推理的路由结果。
- **地形**：高度、颜色使用同一局部 RMS，按该专家自身 min/max 归一化；真实范围在右侧显示。地形高度做了视觉拉伸。
- **活跃参数与文件元素数不同**：本仓库不把 55.52B 文件元素数称为每 token 计算量，也不根据 RMS 推断专家质量或行为。
- **隐私**：源码、README、数据与打包产物不包含本机用户名、绝对模型路径或模型权重文件。

## 📚 参考资料

- 模型卡：[synthetic0x/Qwen4-35B-A3B-Heretic-GGUF](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF)（源模型卡标识权重为 Apache-2.0）
- 前向结构术语核对：[FlashQwen · Qwen4-35B-A3B: the forward pass](https://github.com/ManyGlue0/FlashQwen/blob/main/docs/MODEL.md)
- 架构名词仅用于解释 GDN / QSA / 超连接 / Engram 注入 / MoE；图中所有数字来自本地 GGUF 实测。

## 📄 License

代码、可视化与文档采用 [MIT License](LICENSE)。模型权重未包含在本仓库中；模型及其衍生统计的来源与许可说明见 [NOTICE.md](NOTICE.md) 与模型卡。
