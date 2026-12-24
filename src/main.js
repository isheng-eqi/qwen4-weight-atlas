import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const DATA = window.__MODEL__;
const layers = DATA.layers;
const TAU = Math.PI * 2;
const $ = (id) => document.getElementById(id);
const pad2 = (n) => String(n).padStart(2, '0');
const pad3 = (n) => String(n).padStart(3, '0');
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

function fmtGB(bytes) { return (bytes / 1e9).toFixed(2); }
function fmtMB(bytes) { const v = bytes / 1e6; return v >= 100 ? v.toFixed(1) : v >= 10 ? v.toFixed(2) : v.toFixed(3); }
function fmtM(elements) { return (elements / 1e6).toFixed(1); }
function fmtPct(v, d = 1) { return `${(v * 100).toFixed(d)}%`; }
function mean(a) { let s = 0; for (const v of a) s += v; return s / a.length; }

const GROUPS = {
  engram_table: { label: 'Engram 表', color: '#ff6a9f' },
  routed_experts: { label: '路由专家', color: '#42d7ca' },
  layer_dense: { label: '层内稠密骨干', color: '#5b95ff' },
  vocabulary: { label: '词嵌入 + 输出头', color: '#a493ff' },
  output_mix: { label: '输出混合', color: '#c8d8e8' },
};
const COMPONENTS = {
  mixer: { label: '混合器', full: '门控/注意力投影', color: '#45c9ff' },
  hyper: { label: '超连接', full: 'HC 混合与注入', color: '#9b8cff' },
  shared: { label: '共享专家', full: '始终工作的共享 FFN', color: '#ffd166' },
  engram: { label: 'Engram 注入', full: 'PLE 查表注入（仅 L01）', color: '#ff6a9f' },
  router: { label: '路由器', full: '256 专家的门控权重', color: '#b8f57a' },
};
const COMP_ORDER = ['mixer', 'hyper', 'shared', 'engram', 'router'];
const KIND_LABEL = { GDN: '门控线性注意力', QSA: 'Qwen 稀疏注意力' };
const KIND_DESC = {
  GDN: '门控线性注意力（Gated DeltaNet）层：用递推状态处理序列，不保存不断增长的 KV 缓存。同层的 256 个专家只激活 Top-8。',
  QSA: 'Qwen 稀疏注意力（QSA）层：每 4 层出现一次，用索引器在长上下文中选块。同层的 256 个专家只激活 Top-8。',
};

const C = {
  gdnStops: ['#10374e', '#126b88', '#21bfc0', '#8cf7df'].map((h) => new THREE.Color(h)),
  qsaStops: ['#4d2a3d', '#9d5146', '#e9945a', '#ffe5a5'].map((h) => new THREE.Color(h)),
  terrainStops: ['#0d2e49', '#136c87', '#1eb9bd', '#8de5c4', '#ffe59c', '#ffc56c'].map((h) => new THREE.Color(h)),
  teal: new THREE.Color('#52e4d5'),
  gold: new THREE.Color('#ffd176'),
  white: new THREE.Color('#fff2d4'),
};

// ---------- 数据派生 ----------
const cache = layers.map((L, l) => {
  const rms = L.expert.rms;
  let mn = Infinity, mx = -Infinity, sum = 0;
  for (const v of rms) { mn = Math.min(mn, v); mx = Math.max(mx, v); sum += v; }
  const router = L.expert.router_rms;
  let rmn = Infinity, rmx = -Infinity;
  for (const v of router) { rmn = Math.min(rmn, v); rmx = Math.max(rmx, v); }
  const top = Array.from({ length: rms.length }, (_, i) => i).sort((a, b) => rms[b] - rms[a]);
  const routerTop = Array.from({ length: rms.length }, (_, i) => i).sort((a, b) => router[b] - router[a]);
  const rank = new Array(rms.length);
  top.forEach((e, i) => { rank[e] = i + 1; });
  const tensor = DATA.tensors.find((t) => t.name === `blk.${l}.ffn_gate_exps.weight`);
  return { min: mn, max: mx, mean: sum / rms.length, routerMin: rmn, routerMax: rmx, top, routerTop, rank, bpw: tensor ? tensor.bpw : 0 };
});
const expertQuant = layers.map((L, l) => {
  const q = {};
  for (const part of ['gate', 'up', 'down']) {
    const t = DATA.tensors.find((x) => x.name === `blk.${l}.ffn_${part}_exps.weight`);
    q[part] = t ? t.qtype : L.expert.quant;
  }
  return q;
});
const normExpert = (l, e) => (layers[l].expert.rms[e] - cache[l].min) / (cache[l].max - cache[l].min || 1);
const topExpert = (l) => cache[l].top[0];

function sampleColor(stops, t, out = new THREE.Color()) {
  t = clamp(t, 0, 1);
  const f = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(f));
  return out.copy(stops[i]).lerp(stops[i + 1], f - i);
}

// ---------- 状态 ----------
const defaultLayer = Math.min(20, layers.length - 1);
const state = {
  mode: null, layer: defaultLayer, expert: topExpert(defaultLayer), detail: 'layer',
  autoRotate: !window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  hover: null, hoverKey: '', transitioning: false,
};

// ---------- 渲染器 / 场景 ----------
const canvas = $('scene');
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
} catch (err) {
  showFatal('当前浏览器无法启动 WebGL。请用较新的 Chrome / Edge 打开，并确认硬件加速已开启。');
  throw err;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.13;

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x07101a, 0.0065);
const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.1, 260);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.enablePan = false;
controls.rotateSpeed = 0.55;
controls.zoomSpeed = 0.75;
controls.autoRotateSpeed = 0.55;

const POSES = {
  atlas: { pos: new THREE.Vector3(34.1, 16.1, 57.2), target: new THREE.Vector3(0, -0.8, 0), minDist: 17, maxDist: 120, minPolar: 0.25, maxPolar: 1.68 },
  star: { pos: new THREE.Vector3(14, 13, 28), target: new THREE.Vector3(0, -0.1, 0), minDist: 11, maxDist: 62, minPolar: 0.22, maxPolar: 1.48 },
  terrain: { pos: new THREE.Vector3(17.2, 12.8, 26.2), target: new THREE.Vector3(0, 0.15, 0), minDist: 10, maxDist: 55, minPolar: 0.25, maxPolar: 1.46 },
};
function getPose(mode) {
  const base = POSES[mode], aspect = window.innerWidth / window.innerHeight;
  // 竖屏 / 窄屏时把相机拉远，保证整个立体图不被裁切。
  const scale = aspect < 1.25 ? Math.pow(1.25 / aspect, mode === 'atlas' ? 0.65 : 0.95) : 1;
  const target = base.target.clone();
  const pos = target.clone().add(base.pos.clone().sub(base.target).multiplyScalar(scale));
  return { pos, target, minDist: base.minDist * Math.max(1, scale * 0.72), maxDist: base.maxDist * Math.max(1, scale), minPolar: base.minPolar, maxPolar: base.maxPolar };
}
camera.position.copy(getPose('atlas').pos);
controls.target.copy(getPose('atlas').target);
controls.update();

scene.add(new THREE.HemisphereLight(0x9bd9ff, 0x090b15, 2.15));
const keyLight = new THREE.DirectionalLight(0xd8efff, 3.0);
keyLight.position.set(14, 26, 22);
scene.add(keyLight);
const warmLight = new THREE.PointLight(0xffae6a, 95, 70, 1.7);
warmLight.position.set(18, 3, 16);
scene.add(warmLight);
const coolLight = new THREE.PointLight(0x44d7ff, 115, 70, 1.7);
coolLight.position.set(-19, -4, 11);
scene.add(coolLight);
const backLight = new THREE.DirectionalLight(0x6075ff, 1.35);
backLight.position.set(-18, 12, -18);
scene.add(backLight);

// 背景星尘
function addStarfield() {
  const N = 760;
  const pos = new Float32Array(N * 3), col = new Float32Array(N * 3);
  let seed = 9217;
  const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
  const palette = ['#8eeeff', '#75a9ff', '#ffe1a4', '#bbbcff', '#d9f8ff'].map((h) => new THREE.Color(h));
  for (let i = 0; i < N; i++) {
    const r = 28 + rand() * 56;
    const theta = rand() * TAU;
    const u = rand() * 2 - 1;
    const s = Math.sqrt(1 - u * u);
    pos[i * 3] = r * s * Math.cos(theta);
    pos[i * 3 + 1] = r * u * 0.8;
    pos[i * 3 + 2] = r * s * Math.sin(theta);
    const c = palette[Math.floor(rand() * palette.length)];
    const b = 0.35 + rand() * 0.65;
    col[i * 3] = c.r * b; col[i * 3 + 1] = c.g * b; col[i * 3 + 2] = c.b * b;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const mat = new THREE.PointsMaterial({ size: 0.085, vertexColors: true, transparent: true, opacity: 0.7, depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true, fog: false, toneMapped: false });
  scene.add(new THREE.Points(geo, mat));

  // 靠近主塔的细尘
  const M = 520;
  const p2 = new Float32Array(M * 3), c2 = new Float32Array(M * 3);
  for (let i = 0; i < M; i++) {
    const r = 11.5 + rand() * 10;
    const theta = rand() * TAU;
    p2[i * 3] = r * Math.cos(theta);
    p2[i * 3 + 1] = -16 + rand() * 34;
    p2[i * 3 + 2] = r * Math.sin(theta);
    const c = palette[Math.floor(rand() * palette.length)];
    const b = 0.22 + rand() * 0.38;
    c2[i * 3] = c.r * b; c2[i * 3 + 1] = c.g * b; c2[i * 3 + 2] = c.b * b;
  }
  const g2 = new THREE.BufferGeometry();
  g2.setAttribute('position', new THREE.BufferAttribute(p2, 3));
  g2.setAttribute('color', new THREE.BufferAttribute(c2, 3));
  scene.add(new THREE.Points(g2, new THREE.PointsMaterial({ size: 0.05, vertexColors: true, transparent: true, opacity: 0.55, depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true, fog: false, toneMapped: false })));
}
addStarfield();

function makeGlowTexture(inner, outer) {
  const cv = document.createElement('canvas'); cv.width = cv.height = 512;
  const ctx = cv.getContext('2d');
  const g = ctx.createRadialGradient(256, 256, 0, 256, 256, 256);
  g.addColorStop(0, inner); g.addColorStop(0.38, outer); g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 512, 512);
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}

// ============================================================
// 01 · 全景塔
// ============================================================
const LAYER_SPACING = 0.62;
const layerY = (l) => (l - (layers.length - 1) / 2) * LAYER_SPACING;
const R_EXPERT = 9.35;
const R_RING = 10.5;
const R_CORE = 5.85;
const ENG_Y = -14.0;
const TOKEN_Y = -15.55;
const OUT_Y = layerY(layers.length - 1) + 1.15;
const atlasGroup = new THREE.Group();
scene.add(atlasGroup);

const atlasMeta = { ringMeshes: [], layerHits: [], arcHits: [], baseExpertColors: new Float32Array(layers.length * 256 * 3), focusLayer: null };

function atlasExpertPos(l, e) {
  const n = normExpert(l, e);
  const r = R_EXPERT + 0.58 * n;
  const theta = (e / 256) * TAU + l * 0.035;
  return { x: r * Math.cos(theta), z: r * Math.sin(theta), y: layerY(l), n };
}

function buildAtlas() {
  // 10,240 根专家晶体
  const geom = new THREE.CylinderGeometry(0.035, 0.064, 1, 6, 1);
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.26, metalness: 0.2, emissive: 0x0a1720, emissiveIntensity: 0.42 });
  const mesh = new THREE.InstancedMesh(geom, mat, layers.length * 256);
  mesh.frustumCulled = false;
  mesh.userData = { kind: 'atlas-experts' };
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  for (let l = 0; l < layers.length; l++) {
    const stops = layers[l].kind === 'QSA' ? C.qsaStops : C.gdnStops;
    for (let e = 0; e < 256; e++) {
      const p = atlasExpertPos(l, e);
      const h = 0.18 + 0.50 * p.n;
      dummy.position.set(p.x, p.y, p.z);
      dummy.scale.set(1, h, 1);
      dummy.updateMatrix();
      mesh.setMatrixAt(l * 256 + e, dummy.matrix);
      sampleColor(stops, p.n, color);
      // 轻微提亮，让高 RMS 的柱子更醒目
      color.multiplyScalar(0.9 + p.n * 0.28);
      mesh.setColorAt(l * 256 + e, color);
      color.toArray(atlasMeta.baseExpertColors, (l * 256 + e) * 3);
    }
  }
  mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  atlasGroup.add(mesh);
  atlasMeta.experts = mesh;

  // 每层外环、不可见点击环、稠密弧段
  for (let l = 0; l < layers.length; l++) {
    const isQsa = layers[l].kind === 'QSA';
    const baseColor = isQsa ? C.gold : C.teal;
    const ringMat = new THREE.MeshBasicMaterial({ color: baseColor.clone(), transparent: true, opacity: isQsa ? 0.58 : 0.31, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false });
    const ring = new THREE.Mesh(new THREE.TorusGeometry(R_RING, 0.018, 5, 180), ringMat);
    ring.rotation.x = Math.PI / 2; ring.position.y = layerY(l);
    ring.userData = { kind: 'layer', layer: l, baseOpacity: ringMat.opacity, baseColor: baseColor.clone() };
    atlasGroup.add(ring);
    atlasMeta.ringMeshes.push(ring);

    const hit = new THREE.Mesh(new THREE.TorusGeometry(R_RING, 0.16, 4, 100), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, colorWrite: false }));
    hit.rotation.x = Math.PI / 2; hit.position.y = layerY(l); hit.userData = { kind: 'layer', layer: l };
    atlasGroup.add(hit); atlasMeta.layerHits.push(hit);

    const comps = COMP_ORDER.filter((c) => layers[l].components[c]);
    const totalDense = comps.reduce((s, c) => s + layers[l].components[c].elements, 0);
    const gap = 0.075;
    const avail = TAU - gap * (comps.length - 1);
    let start = -Math.PI / 2 + gap * 0.4;
    for (const c of comps) {
      const d = layers[l].components[c];
      const arc = avail * (d.elements / totalDense);
      const tube = 0.10 + 0.115 * clamp((d.rms - 0.02) / 0.08, 0, 1);
      const ag = new THREE.TorusGeometry(R_CORE, tube, 6, Math.max(4, Math.round(arc * 26)), arc);
      ag.rotateZ(start + arc / 2);
      ag.rotateX(Math.PI / 2);
      const am = new THREE.MeshBasicMaterial({ color: new THREE.Color(COMPONENTS[c].color), transparent: true, opacity: 0.9, depthWrite: false, toneMapped: false });
      const arcMesh = new THREE.Mesh(ag, am);
      arcMesh.position.y = layerY(l);
      arcMesh.userData = { kind: 'layer', layer: l, component: c, baseOpacity: 0.9 };
      atlasGroup.add(arcMesh); atlasMeta.arcHits.push(arcMesh);
      start += arc + gap;
    }
  }

  // 4 条超连接残差流
  const helixColors = ['#a493ff', '#6a9bff', '#58e1d6', '#eadcff'];
  for (let s = 0; s < 4; s++) {
    const pts = [];
    for (let j = 0; j <= 100; j++) {
      const t = j / 100;
      const ang = t * TAU * 1.32 + s * Math.PI / 2;
      const rad = 2.05 + 0.11 * Math.sin(t * 17 + s);
      pts.push(new THREE.Vector3(rad * Math.cos(ang), lerp(layerY(0) - 1.45, layerY(layers.length - 1) + 1.35, t), rad * Math.sin(ang)));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    const strand = new THREE.Mesh(new THREE.TubeGeometry(curve, 170, 0.027, 5, false), new THREE.MeshBasicMaterial({ color: helixColors[s], transparent: true, opacity: 0.6, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
    atlasGroup.add(strand);
  }

  // 顶部输出头（示意圆盘）
  const capRing = new THREE.Mesh(new THREE.TorusGeometry(7.15, 0.095, 8, 128), new THREE.MeshBasicMaterial({ color: '#9eb2ff', transparent: true, opacity: 0.9, toneMapped: false }));
  capRing.rotation.x = Math.PI / 2; capRing.position.y = OUT_Y; atlasGroup.add(capRing);
  const capThin = new THREE.Mesh(new THREE.TorusGeometry(5.55, 0.035, 5, 128), new THREE.MeshBasicMaterial({ color: '#b9c8ff', transparent: true, opacity: 0.42, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  capThin.rotation.x = Math.PI / 2; capThin.position.y = OUT_Y + 0.01; atlasGroup.add(capThin);
  const capDisc = new THREE.Mesh(new THREE.RingGeometry(2.9, 7.1, 96), new THREE.MeshBasicMaterial({ color: '#748dff', transparent: true, opacity: 0.065, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  capDisc.rotation.x = -Math.PI / 2; capDisc.position.y = OUT_Y; atlasGroup.add(capDisc);
  const capCore = new THREE.Mesh(new THREE.SphereGeometry(0.22, 18, 12), new THREE.MeshBasicMaterial({ color: '#d7e1ff', toneMapped: false }));
  capCore.position.y = OUT_Y; atlasGroup.add(capCore);

  // 底部词嵌入环
  const tokRing = new THREE.Mesh(new THREE.TorusGeometry(8.7, 0.095, 8, 144), new THREE.MeshBasicMaterial({ color: '#7a9dff', transparent: true, opacity: 0.82, toneMapped: false }));
  tokRing.rotation.x = Math.PI / 2; tokRing.position.y = TOKEN_Y; atlasGroup.add(tokRing);
  const tokThin = new THREE.Mesh(new THREE.TorusGeometry(6.1, 0.032, 5, 128), new THREE.MeshBasicMaterial({ color: '#9b8cff', transparent: true, opacity: 0.4, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  tokThin.rotation.x = Math.PI / 2; tokThin.position.y = TOKEN_Y + 0.01; atlasGroup.add(tokThin);
  const tokDisc = new THREE.Mesh(new THREE.RingGeometry(2.7, 8.65, 96), new THREE.MeshBasicMaterial({ color: '#577cf0', transparent: true, opacity: 0.055, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  tokDisc.rotation.x = -Math.PI / 2; tokDisc.position.y = TOKEN_Y; atlasGroup.add(tokDisc);

  // Engram 巨环：45.6% 字节的主角
  const engMat = new THREE.MeshStandardMaterial({ color: 0xd9438f, emissive: 0x8f235f, emissiveIntensity: 0.62, roughness: 0.28, metalness: 0.34 });
  const engRing = new THREE.Mesh(new THREE.TorusGeometry(11.35, 0.34, 12, 200), engMat);
  engRing.rotation.x = Math.PI / 2; engRing.position.y = ENG_Y; atlasGroup.add(engRing);
  const engOuter = new THREE.Mesh(new THREE.TorusGeometry(12.05, 0.038, 5, 180), new THREE.MeshBasicMaterial({ color: '#ff84b7', transparent: true, opacity: 0.62, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  engOuter.rotation.x = Math.PI / 2; engOuter.position.y = ENG_Y; atlasGroup.add(engOuter);
  const engInner = new THREE.Mesh(new THREE.TorusGeometry(10.55, 0.026, 5, 180), new THREE.MeshBasicMaterial({ color: '#ff7fb4', transparent: true, opacity: 0.44, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  engInner.rotation.x = Math.PI / 2; engInner.position.y = ENG_Y; atlasGroup.add(engInner);
  // 128 个均匀的小格，仅象征“查表单元”，不编码数值
  const cells = new THREE.InstancedMesh(new THREE.BoxGeometry(0.24, 0.14, 0.42), new THREE.MeshStandardMaterial({ color: 0xff8cbd, emissive: 0x9b2e68, emissiveIntensity: 0.55, roughness: 0.3, metalness: 0.2 }), 128);
  cells.frustumCulled = false;
  for (let i = 0; i < 128; i++) {
    const a = (i / 128) * TAU;
    dummy.position.set(11.35 * Math.cos(a), ENG_Y + 0.36, 11.35 * Math.sin(a));
    dummy.rotation.set(0, -a, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix();
    cells.setMatrixAt(i, dummy.matrix);
  }
  cells.instanceMatrix.needsUpdate = true; cells.computeBoundingSphere();
  atlasGroup.add(cells);

  // 选中层的光环
  const haloMat = new THREE.MeshBasicMaterial({ color: '#fff0c7', transparent: true, opacity: 0.9, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false });
  const halo = new THREE.Mesh(new THREE.TorusGeometry(R_RING + 0.12, 0.052, 6, 180), haloMat);
  halo.rotation.x = Math.PI / 2; atlasGroup.add(halo); atlasMeta.halo = halo;
  const haloGlow = new THREE.Mesh(new THREE.TorusGeometry(R_RING + 0.12, 0.17, 6, 180), new THREE.MeshBasicMaterial({ color: '#ffd991', transparent: true, opacity: 0.105, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  haloGlow.rotation.x = Math.PI / 2; atlasGroup.add(haloGlow); atlasMeta.haloGlow = haloGlow;

  // 选中专家的小环
  const exMark = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.026, 6, 28), new THREE.MeshBasicMaterial({ color: '#fff4d4', transparent: true, opacity: 0.95, toneMapped: false, depthWrite: false }));
  exMark.rotation.x = Math.PI / 2; atlasGroup.add(exMark); atlasMeta.expertMark = exMark;

  // 悬停层环
  const hover = new THREE.Mesh(new THREE.TorusGeometry(R_RING + 0.03, 0.042, 5, 160), new THREE.MeshBasicMaterial({ color: '#e9fbff', transparent: true, opacity: 0.45, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  hover.rotation.x = Math.PI / 2; hover.visible = false; atlasGroup.add(hover); atlasMeta.hoverRing = hover;
}
buildAtlas();

// ============================================================
// 02 · 专家星图
// ============================================================
const STAR_RADII = [4.1, 5.9, 7.7, 9.5];
const STAR_BASE_Y = -2.3;
const starGroup = new THREE.Group();
starGroup.visible = false;
scene.add(starGroup);
const starMeta = { rows: [], baseColors: [], mesh: null, marker: null, hoverRing: null };

function starExpertPos(e, h) {
  const ring = Math.floor(e / 64);
  const slot = e % 64;
  const theta = (slot / 64) * TAU + ring * 0.12;
  const r = STAR_RADII[ring];
  return { x: r * Math.cos(theta), z: r * Math.sin(theta), theta, r, h };
}

function buildStar() {
  // 底盘环与辐条
  const baseDisc = new THREE.Mesh(new THREE.RingGeometry(2.15, 10.55, 128), new THREE.MeshBasicMaterial({ color: '#247c93', transparent: true, opacity: 0.055, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  baseDisc.rotation.x = -Math.PI / 2; baseDisc.position.y = STAR_BASE_Y - 0.03; starGroup.add(baseDisc);
  for (const r of STAR_RADII) {
    const t = new THREE.Mesh(new THREE.TorusGeometry(r, 0.016, 5, 180), new THREE.MeshBasicMaterial({ color: '#77cfdb', transparent: true, opacity: 0.28, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
    t.rotation.x = Math.PI / 2; t.position.y = STAR_BASE_Y - 0.025; starGroup.add(t);
  }
  const outer = new THREE.Mesh(new THREE.TorusGeometry(10.65, 0.022, 5, 200), new THREE.MeshBasicMaterial({ color: '#b9dce4', transparent: true, opacity: 0.25, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  outer.rotation.x = Math.PI / 2; outer.position.y = STAR_BASE_Y - 0.025; starGroup.add(outer);
  const spokes = [];
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * TAU;
    spokes.push(2.0 * Math.cos(a), STAR_BASE_Y - 0.02, 2.0 * Math.sin(a), 10.65 * Math.cos(a), STAR_BASE_Y - 0.02, 10.65 * Math.sin(a));
  }
  const sg = new THREE.BufferGeometry(); sg.setAttribute('position', new THREE.Float32BufferAttribute(spokes, 3));
  starGroup.add(new THREE.LineSegments(sg, new THREE.LineBasicMaterial({ color: '#79b4c4', transparent: true, opacity: 0.11, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false })));

  // 中央路由核心：8 颗小珠仅象征 Top-8
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(1.58, 1.9, 0.42, 48), new THREE.MeshStandardMaterial({ color: 0x0e2639, emissive: 0x0c3448, emissiveIntensity: 0.72, roughness: 0.3, metalness: 0.65 }));
  hub.position.y = STAR_BASE_Y + 0.21; starGroup.add(hub);
  const hubRing = new THREE.Mesh(new THREE.TorusGeometry(1.68, 0.045, 8, 96), new THREE.MeshBasicMaterial({ color: '#ffd88e', transparent: true, opacity: 0.92, toneMapped: false }));
  hubRing.rotation.x = Math.PI / 2; hubRing.position.y = STAR_BASE_Y + 0.44; starGroup.add(hubRing);
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * TAU + Math.PI / 8;
    const bead = new THREE.Mesh(new THREE.SphereGeometry(0.085, 14, 10), new THREE.MeshBasicMaterial({ color: i < 4 ? '#ffe5a6' : '#ffd076', toneMapped: false }));
    bead.position.set(1.68 * Math.cos(a), STAR_BASE_Y + 0.49, 1.68 * Math.sin(a)); starGroup.add(bead);
  }
  const hubCore = new THREE.Mesh(new THREE.SphereGeometry(0.18, 20, 14), new THREE.MeshBasicMaterial({ color: '#fff1c6', toneMapped: false }));
  hubCore.position.y = STAR_BASE_Y + 0.49; starGroup.add(hubCore);

  const geom = new THREE.CylinderGeometry(0.032, 0.20, 1, 6, 1);
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.24, metalness: 0.22, emissive: 0x0a1720, emissiveIntensity: 0.42 });
  const mesh = new THREE.InstancedMesh(geom, mat, 256);
  mesh.frustumCulled = false; mesh.userData = { kind: 'star-experts' };
  starGroup.add(mesh); starMeta.mesh = mesh;

  const mark = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.035, 7, 40), new THREE.MeshBasicMaterial({ color: '#fff2d0', transparent: true, opacity: 0.95, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  mark.rotation.x = Math.PI / 2; starGroup.add(mark); starMeta.marker = mark;
  const hover = new THREE.Mesh(new THREE.TorusGeometry(0.30, 0.025, 6, 32), new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.5, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  hover.rotation.x = Math.PI / 2; hover.visible = false; starGroup.add(hover); starMeta.hoverRing = hover;
}

function updateStarLayer() {
  const l = state.layer;
  const stops = layers[l].kind === 'QSA' ? C.qsaStops : C.gdnStops;
  const mesh = starMeta.mesh;
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  starMeta.rows.length = 0; starMeta.baseColors.length = 0;
  for (let e = 0; e < 256; e++) {
    const n = normExpert(l, e);
    const h = 0.42 + 3.12 * Math.pow(n, 1.12);
    const p = starExpertPos(e, h);
    dummy.position.set(p.x, STAR_BASE_Y + h / 2, p.z);
    dummy.scale.set(1, h, 1); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
    mesh.setMatrixAt(e, dummy.matrix);
    sampleColor(stops, n, color);
    color.multiplyScalar(0.9 + n * 0.3);
    const bc = color.clone();
    starMeta.baseColors.push(bc); mesh.setColorAt(e, bc);
    starMeta.rows.push({ x: p.x, z: p.z, h, n });
  }
  mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
}
buildStar();

// ============================================================
// 03 · 权重地形
// ============================================================
const TERRAIN_BASE_Y = -1.75;
const TERRAIN_HEIGHT = 4.75;
const terrainGroup = new THREE.Group();
terrainGroup.visible = false;
scene.add(terrainGroup);
const terrainMeta = { surface: null, values: null, raw: null, lo: 0, hi: 0, mean: 0 };
let terrainBytes = null;
try {
  const raw = atob(window.__TERRAIN_B64__ || '');
  terrainBytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) terrainBytes[i] = raw.charCodeAt(i);
  if (terrainBytes.length !== layers.length * 256 * 512 * 2) throw new Error(`terrain size mismatch: ${terrainBytes.length}`);
} catch (err) {
  showFatal(`地形数据解码失败：${err.message}`);
  throw err;
}
const terrainU16 = new Uint16Array(terrainBytes.buffer);

function clearTerrain() {
  for (const obj of [...terrainGroup.children]) {
    terrainGroup.remove(obj);
    if (obj.geometry) obj.geometry.dispose();
    if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose()); else if (obj.material) obj.material.dispose();
  }
}

function buildTerrain() {
  clearTerrain();
  const l = state.layer, e = state.expert;
  const offset = (l * 256 + e) * 512;
  const raw = terrainU16.subarray(offset, offset + 512);
  const lo = layers[l].expert.energy_lo[e], hi = layers[l].expert.energy_hi[e];
  const values = new Float32Array(512);
  let sum = 0;
  for (let i = 0; i < 512; i++) { values[i] = lo + (raw[i] / 65535) * (hi - lo); sum += values[i]; }
  terrainMeta.values = values; terrainMeta.raw = raw; terrainMeta.lo = lo; terrainMeta.hi = hi; terrainMeta.mean = sum / 512;

  const pos = new Float32Array(512 * 3), col = new Float32Array(512 * 3);
  const c = new THREE.Color();
  let peakI = 0;
  for (let r = 0; r < 16; r++) {
    for (let k = 0; k < 32; k++) {
      const i = r * 32 + k;
      const n = raw[i] / 65535;
      if (raw[i] > raw[peakI]) peakI = i;
      pos[i * 3] = ((k - 15.5) / 15.5) * 8.2;
      pos[i * 3 + 1] = TERRAIN_BASE_Y + n * TERRAIN_HEIGHT;
      pos[i * 3 + 2] = ((r - 7.5) / 7.5) * 4.0;
      sampleColor(C.terrainStops, n, c);
      col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
    }
  }
  const indices = [];
  for (let r = 0; r < 15; r++) {
    for (let k = 0; k < 31; k++) {
      const a = r * 32 + k, b = a + 1, d = a + 32, f = d + 1;
      indices.push(a, d, b, b, d, f);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  // 自算柔和侧光：保留青蓝→金橙的真实能量梯度，不被场景强光洗白。
  const normalAttr = geo.attributes.normal;
  for (let i = 0; i < 512; i++) {
    const nx = normalAttr.getX(i), ny = normalAttr.getY(i), nz = normalAttr.getZ(i);
    const lambert = Math.max(0, nx * -0.32 + ny * 0.82 + nz * 0.47);
    const shade = 0.62 + 0.52 * lambert;
    col[i * 3] *= shade; col[i * 3 + 1] *= shade; col[i * 3 + 2] *= shade;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const surfaceMat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, toneMapped: false });
  const surface = new THREE.Mesh(geo, surfaceMat);
  surface.userData = { kind: 'terrain-surface' };
  terrainGroup.add(surface); terrainMeta.surface = surface;

  // 网格线（规则的行列线，不画三角对角线）
  const linePos = [];
  const yAt = (i) => pos[i * 3 + 1] + 0.018;
  for (let r = 0; r < 16; r++) for (let k = 0; k < 31; k++) { const a = r * 32 + k, b = a + 1; linePos.push(pos[a * 3], yAt(a), pos[a * 3 + 2], pos[b * 3], yAt(b), pos[b * 3 + 2]); }
  for (let k = 0; k < 32; k++) for (let r = 0; r < 15; r++) { const a = r * 32 + k, b = a + 32; linePos.push(pos[a * 3], yAt(a), pos[a * 3 + 2], pos[b * 3], yAt(b), pos[b * 3 + 2]); }
  const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.Float32BufferAttribute(linePos, 3));
  terrainGroup.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: '#c7f3ff', transparent: true, opacity: 0.14, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false })));

  // 顶点微光
  const pcol = new Float32Array(512 * 3);
  for (let i = 0; i < 512; i++) { pcol[i * 3] = Math.min(1, col[i * 3] * 1.12 + 0.06); pcol[i * 3 + 1] = Math.min(1, col[i * 3 + 1] * 1.12 + 0.06); pcol[i * 3 + 2] = Math.min(1, col[i * 3 + 2] * 1.12 + 0.06); }
  const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(pos.slice(), 3)); pg.setAttribute('color', new THREE.BufferAttribute(pcol, 3));
  terrainGroup.add(new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.046, vertexColors: true, transparent: true, opacity: 0.62, depthWrite: false, sizeAttenuation: true, toneMapped: false })));

  // 基座与边框
  const base = new THREE.Mesh(new THREE.BoxGeometry(17.9, 0.2, 9.3), new THREE.MeshStandardMaterial({ color: 0x0b2233, roughness: 0.34, metalness: 0.55, transparent: true, opacity: 0.94 }));
  base.position.y = TERRAIN_BASE_Y - 0.39; terrainGroup.add(base);
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(17.9, 0.2, 9.3)), new THREE.LineBasicMaterial({ color: '#62c7d4', transparent: true, opacity: 0.48, toneMapped: false }));
  edges.position.y = TERRAIN_BASE_Y - 0.39; terrainGroup.add(edges);
  const rim = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(18.45, 0.035, 9.85)), new THREE.LineBasicMaterial({ color: '#ffd176', transparent: true, opacity: 0.44, toneMapped: false }));
  rim.position.y = TERRAIN_BASE_Y - 0.5; terrainGroup.add(rim);

  // 峰值标记
  const peak = new THREE.Mesh(new THREE.OctahedronGeometry(0.115, 0), new THREE.MeshBasicMaterial({ color: '#fff3c8', toneMapped: false }));
  peak.position.set(pos[peakI * 3], pos[peakI * 3 + 1] + 0.18, pos[peakI * 3 + 2]); terrainGroup.add(peak);
  terrainMeta.peakIndex = peakI;
}

// ---------- 每帧相机、标签、高亮 ----------
const tempRight = new THREE.Vector3();
const tempVec = new THREE.Vector3();
function getRightHorizontal() {
  tempRight.setFromMatrixColumn(camera.matrixWorld, 0);
  tempRight.y = 0;
  if (tempRight.lengthSq() < 1e-6) tempRight.set(1, 0, 0);
  return tempRight.normalize();
}

const labelRecords = {};
const labelRoot = $('scene-labels');
function defineLabel(id, cls) {
  const el = document.createElement('div'); el.className = `scene-label ${cls}`;
  el.innerHTML = '<span class="sl-pin"></span><span class="sl-text"><b></b><span></span></span>';
  labelRoot.appendChild(el);
  labelRecords[id] = { el, title: el.querySelector('b'), sub: el.querySelector('.sl-text span'), active: false, cls: '', anchor: null };
}
['output', 'engram', 'token', 'selLayer', 'selStar', 'terrainTitle'].forEach((id) => defineLabel(id, ''));

function setSceneLabel(id, title, sub, cls, anchorFn) {
  const r = labelRecords[id]; r.active = true; r.title.textContent = title; r.sub.textContent = sub; r.anchor = anchorFn;
  const full = `scene-label ${cls}`; if (r.el.className !== full) r.el.className = full;
}
function hideSceneLabels() { for (const r of Object.values(labelRecords)) { r.active = false; r.el.classList.remove('visible'); } }
function updateSceneLabelsContent() {
  hideSceneLabels();
  if (state.mode === 'atlas') {
    setSceneLabel('output', '输出头 · 词表投影', '0.54 GB · 508.6M 元素', 'white', () => { const r = getRightHorizontal(); return new THREE.Vector3(r.x * 7.65, OUT_Y + 0.1, r.z * 7.65); });
    setSceneLabel('engram', 'Engram 记忆库', '20.48B 元素 · 14.08 GB · 占全盘 45.6%', 'pink left', () => { const r = getRightHorizontal(); return new THREE.Vector3(-r.x * 12.0, ENG_Y, -r.z * 12.0); });
    setSceneLabel('token', '词嵌入 token_embd', '508.6M 元素 · 0.42 GB', 'violet', () => { const r = getRightHorizontal(); return new THREE.Vector3(r.x * 9.05, TOKEN_Y, r.z * 9.05); });
    const L = layers[state.layer];
    setSceneLabel('selLayer', `L${pad2(state.layer)} · ${KIND_LABEL[L.kind]}`, '已选中 · 点击外层光柱查看专家', `selected ${L.kind === 'QSA' ? 'gold' : ''}`, () => { const r = getRightHorizontal(); const d = R_RING + 0.72; return new THREE.Vector3(r.x * d, layerY(state.layer), r.z * d); });
  } else if (state.mode === 'star') {
    const e = state.expert, row = starMeta.rows[e];
    setSceneLabel('selStar', `E${pad3(e)} · 综合 RMS ${layers[state.layer].expert.rms[e].toFixed(5)}`, `L${pad2(state.layer)} / 256 个路由专家 · 点击右侧查看权重地形`, 'selected gold', () => new THREE.Vector3(row.x, STAR_BASE_Y + row.h + 0.3, row.z));
  } else if (state.mode === 'terrain') {
    const lo = layers[state.layer].expert.energy_lo[state.expert], hi = layers[state.layer].expert.energy_hi[state.expert];
    setSceneLabel('terrainTitle', `L${pad2(state.layer)} · E${pad3(state.expert)} 的门控权重地形`, `16×32 块 · 每块 32×64 权重 · 真实 RMS ${lo.toFixed(5)}–${hi.toFixed(5)}`, 'white left', () => { const r = getRightHorizontal(); return new THREE.Vector3(-r.x * 7.4, 3.25, -r.z * 5.0); });
  }
}
function updateSceneLabelsPositions() {
  for (const r of Object.values(labelRecords)) {
    if (!r.active || !r.anchor) { r.el.classList.remove('visible'); continue; }
    tempVec.copy(r.anchor()).project(camera);
    const x = (tempVec.x * 0.5 + 0.5) * window.innerWidth;
    const y = (-tempVec.y * 0.5 + 0.5) * window.innerHeight;
    let on = tempVec.z < 1 && x > 10 && x < window.innerWidth - 10 && y > 8 && y < window.innerHeight - 8;
    const w = r.el.offsetWidth || 0, h = r.el.offsetHeight || 0;
    const mobile = window.innerWidth <= 900;
    const leftEl = $('left-panel'), rightEl = $('inspector');
    const leftBound = (!mobile && leftEl && getComputedStyle(leftEl).display !== 'none') ? leftEl.getBoundingClientRect().right + 10 : 8;
    const rightBound = (!mobile && rightEl && getComputedStyle(rightEl).display !== 'none') ? rightEl.getBoundingClientRect().left - 10 : window.innerWidth - 8;
    const isLeft = r.el.classList.contains('left');
    let drawX = x;
    if (on && rightBound - leftBound > w + 8) {
      if (isLeft) { if (x - w < leftBound) drawX = leftBound + w; }
      else if (x + w > rightBound) drawX = rightBound - w;
      if (isLeft) on = drawX - w >= leftBound - 1 && drawX <= window.innerWidth - 8;
      else on = drawX >= leftBound - 1 && drawX + w <= rightBound + 1;
    } else if (on) on = false;
    r.el.style.left = `${drawX.toFixed(1)}px`; r.el.style.top = `${y.toFixed(1)}px`;
    r.el.classList.toggle('visible', on);
  }
}

// 左侧的层号标尺
const axisRail = $('axis-rail');
const axisEls = [];
for (let l = 0; l < layers.length; l++) {
  const el = document.createElement('div');
  const labeled = l === 0 || l === layers.length - 1 || l % 4 === 0 || layers[l].kind === 'QSA';
  el.className = `axis-tick ${labeled ? 'major' : 'minor'} ${layers[l].kind === 'QSA' ? 'qsa' : ''}`;
  if (labeled) el.innerHTML = `<span>L${pad2(l)}</span>`; else el.innerHTML = '<i class="tick-dot"></i>';
  axisRail.appendChild(el); axisEls.push(el);
}
function updateAxisPositions() {
  const active = state.mode === 'atlas';
  axisRail.classList.toggle('hidden', !active);
  if (!active) return;
  const r = getRightHorizontal();
  const bx = -r.x * 12.25, bz = -r.z * 12.25;
  for (let l = 0; l < layers.length; l++) {
    tempVec.set(bx, layerY(l), bz).project(camera);
    const x = (tempVec.x * 0.5 + 0.5) * window.innerWidth;
    const y = (-tempVec.y * 0.5 + 0.5) * window.innerHeight;
    axisEls[l].style.left = `${x.toFixed(1)}px`; axisEls[l].style.top = `${y.toFixed(1)}px`;
  }
}

function updateSelectionVisuals() {
  // 全景：层环、层光晕、专家标记
  const inAtlas = state.mode === 'atlas';
  const focus = atlasMeta.focusLayer;
  for (let l = 0; l < atlasMeta.ringMeshes.length; l++) {
    const ring = atlasMeta.ringMeshes[l]; const selected = inAtlas && l === state.layer;
    let opacity = selected ? 0.96 : ring.userData.baseOpacity;
    if (focus !== null && l !== focus) opacity *= 0.12;
    ring.material.opacity = opacity;
    ring.material.color.copy(selected ? (layers[l].kind === 'QSA' ? C.white : new THREE.Color('#b7fff5')) : ring.userData.baseColor);
  }
  for (const arc of atlasMeta.arcHits) {
    arc.material.opacity = (focus !== null && arc.userData.layer !== focus) ? arc.userData.baseOpacity * 0.08 : arc.userData.baseOpacity;
  }
  atlasMeta.halo.visible = inAtlas; atlasMeta.haloGlow.visible = inAtlas;
  atlasMeta.halo.position.y = layerY(state.layer); atlasMeta.haloGlow.position.y = layerY(state.layer);
  atlasMeta.halo.material.color.set(layers[state.layer].kind === 'QSA' ? '#ffe8b6' : '#c9fff5');
  const showEx = inAtlas && state.detail === 'expert';
  atlasMeta.expertMark.visible = showEx;
  if (showEx) { const p = atlasExpertPos(state.layer, state.expert); atlasMeta.expertMark.position.set(p.x, p.y, p.z); }

  // 星图：选中专家提亮 + 底座光环
  const inStar = state.mode === 'star';
  if (starMeta.mesh) {
    if (inStar) {
      const sel = state.expert;
      for (let e = 0; e < 256; e++) starMeta.mesh.setColorAt(e, e === sel ? C.white : starMeta.baseColors[e]);
      starMeta.mesh.instanceColor.needsUpdate = true;
      const row = starMeta.rows[sel]; starMeta.marker.position.set(row.x, STAR_BASE_Y + 0.04, row.z);
    }
    starMeta.marker.visible = inStar;
  }
  // 清理悬停标记
  atlasMeta.hoverRing.visible = false; starMeta.hoverRing.visible = false;
}

// 导览聚焦某一层时，把其余 39 层压暗；退出后完整恢复。
function setAtlasTourFocus(layer) {
  if (atlasMeta.focusLayer === layer) return;
  atlasMeta.focusLayer = layer;
  const mesh = atlasMeta.experts, base = atlasMeta.baseExpertColors, color = new THREE.Color();
  for (let i = 0; i < layers.length * 256; i++) {
    color.fromArray(base, i * 3);
    if (layer !== null) color.multiplyScalar(Math.floor(i / 256) === layer ? 1.1 : 0.13);
    mesh.setColorAt(i, color);
  }
  mesh.instanceColor.needsUpdate = true;
  updateSelectionVisuals();
}

// ============================================================
// 相机补间与模式切换
// ============================================================
let cameraTween = null;
function tweenCamera(toPos, toTarget, dur = 850) {
  cameraTween = { fromPos: camera.position.clone(), fromTarget: controls.target.clone(), toPos: toPos.clone(), toTarget: toTarget.clone(), t0: performance.now(), dur };
  controls.enabled = false; state.transitioning = true; state.hoverDirty = true;
}
function setAutoRotate(v, announce = true) {
  state.autoRotate = !!v; controls.autoRotate = state.autoRotate;
  const btn = $('auto-btn'); btn.classList.toggle('is-on', state.autoRotate); btn.setAttribute('aria-pressed', String(state.autoRotate));
  if (announce) btn.querySelector('.label').textContent = state.autoRotate ? '自动环绕' : '已暂停';
}
function resetView() { const pose = getPose(state.mode); tweenCamera(pose.pos, pose.target, 700); }

function updateCaption() {
  const cap = $('mode-caption'); let kicker, title, sub;
  if (state.mode === 'atlas') {
    kicker = '01 / ATLAS · 全景'; title = '四十层，一座环形的专家之城';
    sub = '外层光柱 = 256 个路由专家 · 内环 = 稠密骨干 · 底部粉环 = Engram 记忆库';
  } else if (state.mode === 'star') {
    const L = layers[state.layer];
    kicker = `02 / STAR MAP · LAYER ${pad2(state.layer)}`;
    title = `拆开 L${pad2(state.layer)}：256 个专家，每 token 只看 8 个`;
    sub = `${KIND_LABEL[L.kind]} · 柱高与亮度按层内 RMS 拉伸 · 点击晶体查看 gate / up / down`;
  } else {
    kicker = `03 / TERRAIN · L${pad2(state.layer)} / E${pad3(state.expert)}`;
    title = '权重不是噪声，而是一片有峰谷的地形';
    sub = '门控专家 gate 矩阵 · 512×2048 权重 → 16×32 个局部 RMS 块 · 高度已拉伸显示';
  }
  cap.innerHTML = `<span class="cap-kicker">${kicker}</span><span class="cap-title">${title}</span><span class="cap-sub">${sub}</span>`;
}

function activateMode(mode, { instant = false } = {}) {
  const prev = state.mode;
  state.mode = mode;
  if (mode === 'atlas') state.detail = 'layer';
  else { state.detail = 'expert'; if (!Number.isInteger(state.expert)) state.expert = topExpert(state.layer); }
  document.body.classList.remove('mode-atlas', 'mode-star', 'mode-terrain');
  document.body.classList.add(`mode-${mode}`);
  atlasGroup.visible = mode === 'atlas'; starGroup.visible = mode === 'star'; terrainGroup.visible = mode === 'terrain';
  $('atlas-legend').classList.toggle('hidden', mode !== 'atlas');
  $('star-legend').classList.toggle('hidden', mode !== 'star');
  $('terrain-legend').classList.toggle('hidden', mode !== 'terrain');
  document.querySelectorAll('.mode-btn').forEach((b) => { const on = b.dataset.mode === mode; b.classList.toggle('active', on); b.setAttribute('aria-current', on ? 'page' : 'false'); });
  const pose = getPose(mode);
  controls.minDistance = pose.minDist; controls.maxDistance = pose.maxDist; controls.minPolarAngle = pose.minPolar; controls.maxPolarAngle = pose.maxPolar;
  if (mode === 'star') updateStarLayer();
  if (mode === 'terrain') buildTerrain();
  updateSelectionVisuals(); updateCaption(); updateSceneLabelsContent(); renderInspector(); state.hoverDirty = true;
  if (instant) {
    cameraTween = null; state.transitioning = false; controls.enabled = true;
    camera.position.copy(pose.pos); controls.target.copy(pose.target); camera.lookAt(pose.target); controls.update();
  } else if (prev !== mode || !cameraTween) tweenCamera(pose.pos, pose.target, 880);
}

function setMode(mode) { if (!POSES[mode]) return; if (state.mode === mode) return; activateMode(mode); }

// ============================================================
// 选择与面板
// ============================================================
function afterSelectionChange({ rebuildStar = true, rebuildTerrain = true } = {}) {
  if (state.mode === 'star' && rebuildStar) updateStarLayer();
  if (state.mode === 'terrain' && rebuildTerrain) buildTerrain();
  updateSelectionVisuals(); updateCaption(); updateSceneLabelsContent(); renderInspector(); state.hoverDirty = true;
}
function selectLayer(l) {
  l = clamp(Number(l), 0, layers.length - 1);
  state.layer = l;
  const top = topExpert(l);
  if (state.detail === 'expert' || state.mode !== 'atlas') { state.expert = top; state.detail = 'expert'; }
  else state.expert = top;
  afterSelectionChange();
}
function selectExpert(e, l = state.layer) {
  state.layer = clamp(Number(l), 0, layers.length - 1); state.expert = clamp(Number(e), 0, 255); state.detail = 'expert';
  afterSelectionChange();
}

function layerOptions(selected) {
  return layers.map((L) => `<option value="${L.i}" ${L.i === selected ? 'selected' : ''}>L${pad2(L.i)} · ${L.kind}</option>`).join('');
}
function expertOptions(l, selected) {
  return Array.from({ length: 256 }, (_, e) => `<option value="${e}" ${e === selected ? 'selected' : ''}>E${pad3(e)} · RMS ${layers[l].expert.rms[e].toFixed(5)}</option>`).join('');
}
function locatorHtml(withExpert) {
  return `<div class="locator">
    <label class="${withExpert ? '' : 'full'}">快速定位 · LAYER<select id="layer-select" aria-label="选择层">${layerOptions(state.layer)}</select></label>
    ${withExpert ? `<label>EXPERT<select id="expert-select" aria-label="选择专家">${expertOptions(state.layer, state.expert)}</select></label>` : ''}
  </div>`;
}

function renderLayerInspector() {
  const l = state.layer, L = layers[l], c = cache[l];
  const comps = COMP_ORDER.filter((k) => L.components[k]);
  const totalDense = comps.reduce((s, k) => s + L.components[k].elements, 0);
  const top5 = c.top.slice(0, 5);
  const minE = c.top[255];
  const bars = comps.map((k) => `<div class="comp-seg" style="width:${(L.components[k].elements / totalDense * 100).toFixed(2)}%;background:${COMPONENTS[k].color}" title="${COMPONENTS[k].label}"></div>`).join('');
  const compRows = comps.map((k) => `<div class="comp-row"><i class="dot" style="background:${COMPONENTS[k].color}"></i><span>${COMPONENTS[k].full}</span><span class="pct">${fmtPct(L.components[k].elements / totalDense)}</span><span class="rms">RMS ${L.components[k].rms.toFixed(4)}</span></div>`).join('');
  const topRows = top5.map((e, i) => {
    const w = 25 + 75 * normExpert(l, e);
    return `<button class="rank-row ${L.kind === 'QSA' ? 'qsa' : ''}" data-expert="${e}" title="查看专家 E${pad3(e)}"><span class="eid">${String(i + 1).padStart(2, '0')} · E${pad3(e)}</span><span class="rbar"><i style="width:${w.toFixed(1)}%"></i></span><span class="rval">${L.expert.rms[e].toFixed(5)}</span></button>`;
  }).join('');
  $('inspector').innerHTML = `
    ${locatorHtml(false)}
    <div class="eyebrow"><span>LAYER ${pad2(l)} / ${pad2(layers.length - 1)}</span><span class="eyebrow-r">当前选中 · 层</span></div>
    <div class="inspect-head"><h2>L${pad2(l)} · ${KIND_LABEL[L.kind]}</h2><span class="badge ${L.kind === 'QSA' ? 'qsa' : 'gdn'}">${L.kind}</span></div>
    <p class="lead">${KIND_DESC[L.kind]}</p>
    <div class="hero-metric"><div class="hero-main"><span class="num">${fmtMB(L.bytes)}</span><span class="unit">MB</span></div><div class="hero-side"><b>${fmtPct(L.bytes / DATA.totals.bytes, 2)}</b>占整个文件体积</div></div>
    <div class="stat-grid">
      <div class="stat-box"><div class="lbl">路由专家 · 3 矩阵</div><div class="val">${fmtMB(L.expert_bytes)}<small>MB</small></div></div>
      <div class="stat-box"><div class="lbl">稠密骨干 · ${Object.values(L.components).reduce((s, v) => s + v.count, 0)} 张量</div><div class="val">${fmtMB(L.dense_bytes)}<small>MB</small></div></div>
      <div class="stat-box"><div class="lbl">稠密权重 RMS</div><div class="val">${L.dense_rms.toFixed(4)}</div></div>
    </div>
    <div class="ins-section">
      <div class="ins-section-head"><span>层内稠密部分 · 谁占多少</span><small>弧长按元素数</small></div>
      <div class="comp-bar">${bars}</div>
      <div class="comp-list">${compRows}</div>
    </div>
    <div class="ins-section">
      <div class="ins-section-head"><span>专家权重幅值 · Top 5</span><small>点击查看专家</small></div>
      <div class="rank-list">${topRows}</div>
    </div>
    <div class="callout"><b>怎么读：</b>本层 256 个路由专家的综合 RMS 介于 <b>${c.min.toFixed(5)}–${c.max.toFixed(5)}</b>（极差 ${fmtPct((c.max - c.min) / c.mean, 1)}）。塔上的柱高、外移与亮度做了层内拉伸，只表示相对幅值；不代表质量或使用频率。</div>
    <div class="actions"><button class="btn primary" data-action="to-star">拆开这一层 · 256 个专家 →</button></div>`;
}

function renderExpertInspector() {
  const l = state.layer, e = state.expert, L = layers[l], c = cache[l], X = L.expert;
  const q = expertQuant[l];
  const qsum = q.gate === q.up && q.up === q.down ? `全为 ${q.gate}` : `gate/up ${q.gate} · down ${q.down}`;
  const gate = X.gate_rms[e], up = X.up_rms[e], down = X.down_rms[e];
  const maxPart = Math.max(gate, up, down);
  const delta = (X.rms[e] / c.mean - 1) * 100;
  const routerPct = X.router_rms.filter((v) => v <= X.router_rms[e]).length / 256 * 100;
  const terrainMode = state.mode === 'terrain';
  const actionPrimary = terrainMode
    ? `<button class="btn primary" data-action="to-star">← 回到专家星图</button><button class="btn ghost" data-action="back-layer">全景看本层</button>`
    : `<button class="btn primary" data-action="to-terrain">看权重地形 →</button><button class="btn ghost" data-action="back-layer">← ${state.mode === 'star' ? '返回本层' : '返回本层'}</button>`;
  $('inspector').innerHTML = `
    ${locatorHtml(true)}
    <div class="eyebrow"><span>LAYER ${pad2(l)} / EXPERT ${pad3(e)}</span><span class="eyebrow-r">${e + 1} / 256 · 路由专家</span></div>
    <div class="inspect-head"><h2>专家 E${pad3(e)}</h2><span class="badge quant">gate/up ${q.gate}</span>${q.down !== q.gate ? `<span class="badge quant">down ${q.down}</span>` : ''}<span class="badge ${L.kind === 'QSA' ? 'qsa' : 'gdn'}">L${pad2(l)} ${L.kind}</span></div>
    <p class="lead">一个前馈专家：<strong>gate</strong> 与 <strong>up</strong> 把 2048 维投影到 512 维，<strong>down</strong> 再投回 2048 维。是否工作由路由器和当前 token 决定。</p>
    <div class="hero-metric"><div class="hero-main"><span class="num">${X.rms[e].toFixed(5)}</span><span class="unit">综合 RMS</span></div><div class="hero-side"><b>#${c.rank[e]} / 256</b>本层幅值排名</div></div>
    <div class="triple">
      <div class="triple-row gate"><span class="tname">gate</span><span class="ttrack"><i style="width:${(gate / maxPart * 100).toFixed(1)}%"></i></span><span class="tval">${gate.toFixed(5)}</span></div>
      <div class="triple-row up"><span class="tname">up</span><span class="ttrack"><i style="width:${(up / maxPart * 100).toFixed(1)}%"></i></span><span class="tval">${up.toFixed(5)}</span></div>
      <div class="triple-row down"><span class="tname">down</span><span class="ttrack"><i style="width:${(down / maxPart * 100).toFixed(1)}%"></i></span><span class="tval">${down.toFixed(5)}</span></div>
    </div>
    <div class="stat-grid" style="margin-top:15px">
      <div class="stat-box"><div class="lbl">相对本层均值</div><div class="val">${delta >= 0 ? '+' : ''}${delta.toFixed(2)}%</div></div>
      <div class="stat-box"><div class="lbl">路由列 RMS</div><div class="val">${X.router_rms[e].toFixed(4)}</div></div>
      <div class="stat-box"><div class="lbl">gate 局部能量</div><div class="val">${X.energy_lo[e].toFixed(4)}–${X.energy_hi[e].toFixed(4)}</div></div>
    </div>
    <div class="ins-section">
      <div class="ins-section-head"><span>路由列权重的相对位置</span><small>256 个专家中的幅值分位</small></div>
      <div class="comp-bar"><div class="comp-seg" style="width:${Math.max(2, routerPct).toFixed(1)}%;background:linear-gradient(90deg,#6f8eff,#b8f57a)"></div><div class="comp-seg" style="flex:1;background:rgba(119,164,177,.16)"></div></div>
      <div class="mini-kv"><span>router_rms · 幅值分位</span><b>${X.router_rms[e].toFixed(5)} · P${Math.round(routerPct)}</b><span>三矩阵合计元素</span><b>${fmtM(3 * 268435456)}M · gate ${c.bpw.toFixed(2)} bit/权重</b><span>专家量化类型</span><b>${qsum}</b></div>
    </div>
    <div class="callout"><b>综合 RMS</b> = √[(gate² + up² + down²) ÷ 3]，三个矩阵元素数相同。路由列 RMS 来自 <code>ffn_gate_inp</code>，只是路由器权重的幅值，<b>不是</b>实际命中率或激活频率。</div>
    <div class="actions">${actionPrimary}</div>`;
}

function renderInspector() {
  if (state.detail === 'layer' && state.mode === 'atlas') renderLayerInspector(); else renderExpertInspector();
}

$('inspector').addEventListener('click', (ev) => {
  const act = ev.target.closest('[data-action]');
  if (act) {
    const a = act.dataset.action;
    if (a === 'to-star') { if (state.mode === 'atlas' && state.detail === 'layer') state.expert = topExpert(state.layer); setMode('star'); }
    else if (a === 'to-terrain') { state.detail = 'expert'; setMode('terrain'); }
    else if (a === 'back-layer') { if (state.mode === 'atlas') { state.detail = 'layer'; afterSelectionChange(); } else { setMode('atlas'); } }
    return;
  }
  const row = ev.target.closest('[data-expert]');
  if (row) selectExpert(Number(row.dataset.expert), state.layer);
});
$('inspector').addEventListener('change', (ev) => {
  if (ev.target.id === 'layer-select') selectLayer(Number(ev.target.value));
  else if (ev.target.id === 'expert-select') selectExpert(Number(ev.target.value), state.layer);
});

// ---------- 左侧面板 ----------
function initLeftPanel() {
  const t = DATA.totals;
  $('kpi-elements').textContent = (t.elements / 1e9).toFixed(2);
  $('kpi-size').textContent = fmtGB(t.bytes);
  $('kpi-layers').textContent = String(t.layers);
  $('kpi-experts').textContent = String(DATA.meta['qwen4exp.expert_used_count'] || 8);
  $('prov-tensors').textContent = String(t.tensors);
  $('source-filename').textContent = DATA.source.filename;
  const byId = Object.fromEntries(DATA.groups.map((g) => [g.id, g]));
  const order = ['engram_table', 'routed_experts', 'layer_dense', 'vocabulary', 'output_mix'];
  const bar = $('storage-bar'), legend = $('storage-legend');
  for (const id of order) {
    const g = byId[id], m = GROUPS[id]; if (!g) continue;
    const pct = g.bytes / t.bytes * 100;
    const seg = document.createElement('div'); seg.className = 'storage-seg'; seg.style.width = `${pct}%`; seg.style.background = m.color;
    seg.title = `${m.label} · ${fmtGB(g.bytes)} GB · ${pct.toFixed(2)}%`; bar.appendChild(seg);
    const item = document.createElement('div'); item.className = 'storage-item';
    item.innerHTML = `<i style="background:${m.color}"></i><span>${m.label}</span><b>${pct.toFixed(1)}%</b>`;
    item.title = `${m.label}：${g.elements.toLocaleString()} 个元素，${fmtGB(g.bytes)} GB`;
    legend.appendChild(item);
  }
}
initLeftPanel();

// ============================================================
// 拾取、悬停与提示
// ============================================================
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const tooltip = $('tooltip');
const pointerState = { x: 0, y: 0, inside: false, down: false, downX: 0, downY: 0, moved: false };

function setPointerFromEvent(ev) {
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  pointerState.x = ev.clientX; pointerState.y = ev.clientY;
}

function pickAt(ev) {
  setPointerFromEvent(ev);
  raycaster.setFromCamera(pointer, camera);
  if (state.mode === 'atlas') {
    const ex = raycaster.intersectObject(atlasMeta.experts, false);
    if (ex.length) { const id = ex[0].instanceId; return { kind: 'expert', layer: Math.floor(id / 256), expert: id % 256 }; }
    const hits = raycaster.intersectObjects(atlasMeta.layerHits, false);
    if (hits.length) return { kind: 'layer', layer: hits[0].object.userData.layer };
    const arcs = raycaster.intersectObjects(atlasMeta.arcHits, false);
    if (arcs.length) return { kind: 'layer', layer: arcs[0].object.userData.layer, component: arcs[0].object.userData.component };
    return null;
  }
  if (state.mode === 'star') {
    const hit = raycaster.intersectObject(starMeta.mesh, false);
    if (hit.length) return { kind: 'star-expert', expert: hit[0].instanceId };
    return null;
  }
  if (state.mode === 'terrain' && terrainMeta.surface) {
    const hit = raycaster.intersectObject(terrainMeta.surface, false);
    if (hit.length) {
      const p = hit[0].point;
      const k = clamp(Math.round((p.x / 8.2) * 15.5 + 15.5), 0, 31);
      const r = clamp(Math.round((p.z / 4.0) * 7.5 + 7.5), 0, 15);
      const i = r * 32 + k;
      return { kind: 'terrain-block', r, c: k, i, energy: terrainMeta.values[i] };
    }
  }
  return null;
}

function tooltipHtml(hit) {
  const L = layers[state.layer];
  if (hit.kind === 'expert' || hit.kind === 'star-expert') {
    const l = hit.layer ?? state.layer, e = hit.expert, X = layers[l].expert;
    return `<div class="tt-kicker">LAYER ${pad2(l)} · EXPERT ${pad3(e)}</div>
      <div class="tt-title">路由专家 E${pad3(e)}</div>
      <div class="tt-sub">${KIND_LABEL[layers[l].kind]} · ${X.quant} · 综合 RMS ${X.rms[e].toFixed(5)}</div>
      <div class="tt-rows"><span>gate RMS</span><b>${X.gate_rms[e].toFixed(5)}</b><span>up RMS</span><b>${X.up_rms[e].toFixed(5)}</b><span>down RMS</span><b>${X.down_rms[e].toFixed(5)}</b><span>router_rms</span><b>${X.router_rms[e].toFixed(5)}</b></div>`;
  }
  if (hit.kind === 'layer') {
    const l = hit.layer, LL = layers[l], c = cache[l];
    const extra = hit.component ? `<div class="tt-sub">${COMPONENTS[hit.component].full} · ${fmtPct(LL.components[hit.component].elements / LL.dense_elements)} 稠密元素</div>` : '';
    return `<div class="tt-kicker">LAYER ${pad2(l)} · ${LL.kind}</div><div class="tt-title">${KIND_LABEL[LL.kind]}</div>${extra}
      <div class="tt-rows"><span>本层字节</span><b>${fmtMB(LL.bytes)} MB</b><span>专家 RMS 范围</span><b>${c.min.toFixed(5)}–${c.max.toFixed(5)}</b><span>稠密 RMS</span><b>${LL.dense_rms.toFixed(4)}</b></div>`;
  }
  if (hit.kind === 'terrain-block') {
    return `<div class="tt-kicker">GATE 局部能量 · BLOCK</div><div class="tt-title">行块 ${pad2(hit.r)} · 列块 ${pad2(hit.c)}</div>
      <div class="tt-sub">32×64 个反量化 gate 权重的均方根</div>
      <div class="tt-rows"><span>局部 RMS</span><b>${hit.energy.toFixed(5)}</b><span>本专家均值</span><b>${terrainMeta.mean.toFixed(5)}</b><span>相对均值</span><b>${((hit.energy / terrainMeta.mean - 1) * 100 >= 0 ? '+' : '')}${((hit.energy / terrainMeta.mean - 1) * 100).toFixed(1)}%</b></div>`;
  }
  return '';
}

function setHover(hit) {
  const key = hit ? JSON.stringify(hit) : '';
  state.hover = hit;
  if (key !== state.hoverKey) {
    state.hoverKey = key;
    if (hit) { tooltip.innerHTML = tooltipHtml(hit); tooltip.classList.add('visible'); }
    else tooltip.classList.remove('visible');
  }
  atlasMeta.hoverRing.visible = false; starMeta.hoverRing.visible = false;
  if (hit) {
    if (state.mode === 'atlas' && (hit.kind === 'layer' || hit.kind === 'expert')) {
      atlasMeta.hoverRing.visible = true; atlasMeta.hoverRing.position.y = layerY(hit.layer);
    } else if (state.mode === 'star' && hit.kind === 'star-expert') {
      const row = starMeta.rows[hit.expert]; starMeta.hoverRing.visible = true; starMeta.hoverRing.position.set(row.x, STAR_BASE_Y + 0.04, row.z);
    }
  }
  if (hit) {
    const pad = 16; const tw = tooltip.offsetWidth || 210, th = tooltip.offsetHeight || 130;
    let tx = pointerState.x + pad, ty = pointerState.y + pad;
    if (tx + tw > window.innerWidth - 8) tx = pointerState.x - tw - pad;
    if (ty + th > window.innerHeight - 8) ty = pointerState.y - th - pad;
    tooltip.style.transform = `translate(${Math.max(8, tx).toFixed(0)}px, ${Math.max(8, ty).toFixed(0)}px)`;
  }
}

let lastClick = { key: '', t: 0 };
function handleHit(hit) {
  if (!hit || state.transitioning) return;
  if (window.innerWidth <= 900) setSheetCollapsed(false);
  if (hit.kind === 'expert') {
    const key = `expert-${hit.layer}-${hit.expert}`, now = performance.now();
    if (lastClick.key === key && now - lastClick.t < 340) { selectExpert(hit.expert, hit.layer); setMode('star'); lastClick = { key: '', t: 0 }; return; }
    lastClick = { key, t: now };
    selectExpert(hit.expert, hit.layer);
  } else if (hit.kind === 'layer') {
    state.detail = 'layer'; state.layer = hit.layer; state.expert = topExpert(hit.layer);
    afterSelectionChange({ rebuildStar: false, rebuildTerrain: false });
  } else if (hit.kind === 'star-expert') {
    selectExpert(hit.expert, state.layer);
  }
}

canvas.addEventListener('pointermove', (ev) => { setPointerFromEvent(ev); pointerState.inside = true; state.hoverDirty = true; if (pointerState.down && Math.hypot(ev.clientX - pointerState.downX, ev.clientY - pointerState.downY) > 5) pointerState.moved = true; });
canvas.addEventListener('pointerleave', () => { pointerState.inside = false; state.hoverDirty = true; });
canvas.addEventListener('pointerdown', (ev) => { setPointerFromEvent(ev); pointerState.down = true; pointerState.moved = false; pointerState.downX = ev.clientX; pointerState.downY = ev.clientY; state.hoverDirty = true; });
window.addEventListener('pointerup', (ev) => {
  if (!pointerState.down) return;
  pointerState.down = false;
  if (!pointerState.moved && ev.target === canvas) {
    // 用抬起时的坐标重新拾取，避免把拖拽当成点击。
    const hit = pickAt(ev); handleHit(hit);
  }
  state.hoverDirty = true;
});
canvas.addEventListener('dblclick', () => {});

controls.addEventListener('start', () => {
  if (state.autoRotate) setAutoRotate(false);
});

// ---------- 顶栏 / 底栏 / 键盘 ----------
$('tour-btn').addEventListener('click', () => openTour(0));
$('auto-btn').addEventListener('click', () => setAutoRotate(!state.autoRotate));
$('reset-btn').addEventListener('click', resetView);
$('guide-btn').addEventListener('click', () => $('guide').showModal());
$('guide-close').addEventListener('click', () => $('guide').close());
$('guide').addEventListener('click', (ev) => { if (ev.target === $('guide')) $('guide').close(); });
$('guide-tour-btn').addEventListener('click', () => { $('guide').close(); openTour(0); });
document.querySelectorAll('.mode-btn').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
window.addEventListener('keydown', (ev) => {
  if ($('guide').open) return;
  if (tour.active) {
    if (ev.key === 'ArrowRight') { ev.preventDefault(); $('tour-next').click(); }
    else if (ev.key === 'ArrowLeft') { ev.preventDefault(); $('tour-prev').click(); }
    else if (ev.key === 'Escape') { ev.preventDefault(); closeTour(true); }
    return;
  }
  if (ev.key === '1') setMode('atlas'); else if (ev.key === '2') setMode('star'); else if (ev.key === '3') setMode('terrain');
  else if (ev.code === 'Space') { ev.preventDefault(); setAutoRotate(!state.autoRotate); }
  else if (ev.key === 'Escape') { if (state.mode !== 'atlas') setMode('atlas'); else { state.detail = 'layer'; afterSelectionChange({ rebuildStar: false, rebuildTerrain: false }); } }
});
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false); state.hoverDirty = true;
  if (tour.active) {
    applyTourScene(tour.step);
  } else if (state.mode) {
    const pose = getPose(state.mode);
    cameraTween = null; state.transitioning = false; controls.enabled = true;
    camera.position.copy(pose.pos); controls.target.copy(pose.target); camera.lookAt(pose.target);
    controls.minDistance = pose.minDist; controls.maxDistance = pose.maxDist; controls.update();
  }
});

// 手机竖屏：详情放在可收起的底部抽屉里，默认收起，先把整座立体图留给画面。
function setSheetCollapsed(collapsed) {
  document.body.classList.toggle('sheet-collapsed', !!collapsed);
  const btn = $('sheet-toggle'); if (!btn) return;
  btn.setAttribute('aria-expanded', String(!collapsed));
  btn.querySelector('span').textContent = collapsed ? '模型详情' : '收起详情';
  btn.querySelector('b').textContent = collapsed ? '▲' : '▼';
}
$('sheet-toggle').addEventListener('click', () => setSheetCollapsed(!document.body.classList.contains('sheet-collapsed')));
if (window.innerWidth <= 900) setSheetCollapsed(true);

// ============================================================
// 新手导览 · 6 步人话版
// ============================================================
const TOUR_KEY = 'qwen4-atlas-tour-v1';
const tour = { active: false, step: 0, savedAuto: true, dotsBuilt: false };
const TOUR_STEPS = [
  {
    scene: 'atlasFull', tag: '先记住一句话',
    title: '这不是模型的大脑，而是它“数字体重”的立体地图',
    body: '模型里的几十亿个权重数字，被我们按“住在哪一层、属于哪个专家、整体有多大”摆进了 3D 空间。你不需要看懂公式，只要会看三件事：<b>位置</b>告诉你它在哪里，<b>高度和亮度</b>告诉你数字整体有多大，<b>颜色</b>告诉你它是哪一类。',
    take: '它是一张统计地图：看的是权重的“体格”，不是模型正在想什么。',
  },
  {
    scene: 'atlasRing', tag: '第 1 步 · 楼层、专家和柱高',
    title: '40 层楼，每层 256 个专家；柱高不是“能力值”',
    body: '从下到上是 L00 到 L39，共 40 层。每一圈有 256 根发光柱子，每根柱子代表这一层里的一个路由专家——你可以把它想成一个各有所长的小组。每来一个 token（可以粗略理解为“一个字或一小段词”），每层只会叫醒其中 8 个专家。<br>柱子的高矮、向外伸出的距离和亮度，都来自同一个数：这个专家三组权重（gate、up、down）的平均大小。为了看清差异，我们按层做了拉伸。<b>数值大不等于更聪明、更重要或更常用</b>；退出导览后点柱子，右边有真实数值。',
    take: '一根柱子 = 一个专家；每层 256 选 8；高 / 亮 = 权重幅值更大，不是能力值。',
  },
  {
    scene: 'atlasFull', tag: '第 2 步 · 颜色与内圈',
    title: '青蓝和金色不是好坏，是两种不同的工作方式',
    body: '40 层里有 30 层是青蓝色的 GDN，10 层是金色的 QSA，每 4 层出现一次金色——像两种工种交替值班。圈内的粗弧线，是每层都工作的公共部分（混合器、共享专家、路由器等）；中间四根细丝，是贯穿 40 层的 4 条超连接主干道。',
    take: '颜色只分类型：青蓝 GDN 30 层，暖金 QSA 10 层。',
  },
  {
    scene: 'atlasEngram', tag: '第 3 步 · 底部粉环',
    title: '最粗的粉色圆环，是模型最大的一本“字典”',
    body: '底部粉环叫 Engram，是一张按词序查表的记忆库：20.48B 个元素，14.08 GB，占了整个文件的 45.6%。它像一本超大字典，每次只查其中很小的一条，不会整本读完。这也解释了一个容易困惑的地方：模型名字叫 35B-A3B，但文件里实际有 55.52B 个数字——多出来的主要是这本“字典”。',
    take: '文件里的数字多 ≠ 每次都要算；查表只取一小条。',
  },
  {
    scene: 'star', tag: '第 4 步 · 拆开一层',
    title: '点开一层：256 个专家排成一座星图',
    body: '现在把 L20 单独拆出来：256 个专家按 4 圈排开，每圈 64 个。柱子更高、更亮，仍然是“这三组权重的平均数值更大”的意思。白色高亮的那根，是本层这个数值最大的专家 E126。退出导览后点任意一颗晶体，就能看它自己的 gate、up、down 数值。',
    take: '星图只是换一种排法，比较的还是同一个“权重体格”。',
  },
  {
    scene: 'terrain', tag: '第 5 步 · 再看细一点',
    title: '把一位专家的一组权重，摊成一片“地形”',
    body: '最后看 L30 的专家 E104：它有一组叫 gate 的权重，共 512×2048 个数。我们把它切成 16×32 个小块，每块算一个“平均大小”，再把大小画成山的高度。山越高，说明这一小块权重的数值整体越大；颜色也跟着从青蓝变成金色。',
    take: '山高 = 局部权重幅值更大；这是数字体检，不是模型的想法。',
  },
];

function renderTourDots() {
  if (tour.dotsBuilt) return;
  $('tour-dots').innerHTML = TOUR_STEPS.map((_, i) => `<button type="button" class="tour-dot" data-step="${i}" aria-label="跳到第 ${i + 1} 步"></button>`).join('');
  tour.dotsBuilt = true;
}

function tourPoseForPoint(point, distance, direction, diameter = 0, widthFraction = 0.82) {
  const W = window.innerWidth, H = window.innerHeight;
  const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
  if (diameter > 0) distance = Math.max(distance, diameter * H / (2 * t * widthFraction * W));
  const rect = $('tour').getBoundingClientRect();
  const topMargin = W <= 900 ? 78 : 106;
  const bottomLimit = Math.max(topMargin + 140, Math.min(H - 12, rect.top - 14));
  const centerY = (topMargin + bottomLimit) / 2;
  const shift = (H / 2 - centerY) * (2 * distance * t) / H;
  const target = point.clone();
  target.y -= shift;
  const pos = target.clone().add(direction.clone().normalize().multiplyScalar(distance));
  return { pos, target };
}

function tourAtlasFullPose() {
  const W = window.innerWidth, H = window.innerHeight;
  const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
  const rect = $('tour').getBoundingClientRect();
  const topMargin = W <= 900 ? 78 : 106;
  const bottomLimit = Math.max(topMargin + 140, Math.min(H - 12, rect.top - 14));
  const available = bottomLimit - topMargin;
  // 让整座塔（含输出头、Engram 环、词嵌入环）完整落在卡片上方。
  const distance = Math.max(68.2, 30.0 * H / (2 * t * 0.86 * available));
  return tourPoseForPoint(new THREE.Vector3(0, -1.0, 0), distance, new THREE.Vector3(34.1, 16.9, 57.2), 24.2, 0.84);
}

function applyTourScene(i) {
  const step = TOUR_STEPS[i];
  setAtlasTourFocus(step.scene === 'atlasRing' ? 20 : null);
  if (step.scene.startsWith('atlas')) {
    if (state.mode !== 'atlas') activateMode('atlas', { instant: true });
    state.layer = 20;
    state.expert = topExpert(20);
    state.detail = step.scene === 'atlasRing' ? 'expert' : 'layer';
    afterSelectionChange({ rebuildStar: false, rebuildTerrain: false });
    let pose;
    if (step.scene === 'atlasRing') {
      pose = tourPoseForPoint(new THREE.Vector3(0, layerY(20), 0), 38, new THREE.Vector3(16, 5.8, 25.5), 21.2, 0.70);
    } else if (step.scene === 'atlasEngram') {
      pose = tourPoseForPoint(new THREE.Vector3(0, ENG_Y, 0), 52, new THREE.Vector3(18, 6.7, 31), 24.2, 0.82);
    } else {
      pose = tourAtlasFullPose();
    }
    tweenCamera(pose.pos, pose.target, 1000);
  } else if (step.scene === 'star') {
    state.layer = 20; state.expert = topExpert(20); state.detail = 'expert';
    if (state.mode !== 'star') activateMode('star', { instant: false });
    else { updateStarLayer(); afterSelectionChange(); }
    const pose = tourPoseForPoint(new THREE.Vector3(0, 0.2, 0), 42.5, new THREE.Vector3(14, 13.1, 28), 21.2, 0.86);
    tweenCamera(pose.pos, pose.target, 1000);
  } else {
    state.layer = 30; state.expert = 104; state.detail = 'expert';
    if (state.mode !== 'terrain') activateMode('terrain', { instant: false });
    else afterSelectionChange();
    const pose = tourPoseForPoint(new THREE.Vector3(0, 0.3, 0), 36.5, new THREE.Vector3(17.2, 12.65, 26.2), 18.8, 0.78);
    tweenCamera(pose.pos, pose.target, 1000);
  }
}

function goTour(i) {
  if (!tour.active) return;
  i = Math.round(clamp(Number(i), 0, TOUR_STEPS.length - 1));
  tour.step = i;
  const s = TOUR_STEPS[i];
  $('tour-stepno').textContent = pad2(i + 1);
  $('tour-tag').textContent = s.tag;
  $('tour-title').textContent = s.title;
  $('tour-body').innerHTML = s.body;
  $('tour-take').textContent = s.take;
  $('tour-count').textContent = `${i + 1} / ${TOUR_STEPS.length}`;
  document.querySelectorAll('.tour-dot').forEach((d, j) => {
    d.classList.toggle('active', j === i);
    d.classList.toggle('done', j < i);
    d.setAttribute('aria-current', j === i ? 'step' : 'false');
  });
  $('tour-prev').disabled = i === 0;
  $('tour-next').textContent = i === TOUR_STEPS.length - 1 ? '开始探索 →' : '下一步 →';
  applyTourScene(i);
  state.hoverDirty = true;
}

function openTour(step = 0) {
  if (!tour.active) {
    tour.savedAuto = state.autoRotate;
    tour.active = true;
    setAutoRotate(false, false);
    document.body.classList.add('tour-open');
    $('tour').hidden = false;
    renderTourDots();
  }
  goTour(step);
}

function closeTour(markSeen = true) {
  if (!tour.active) return;
  tour.active = false;
  $('tour').hidden = true;
  document.body.classList.remove('tour-open');
  setAtlasTourFocus(null);
  if (markSeen) { try { localStorage.setItem(TOUR_KEY, '1'); } catch (err) { /* file:// 或隐私模式可能禁用存储 */ } }
  state.layer = 20; state.expert = topExpert(20); state.detail = 'layer';
  if (state.mode !== 'atlas') activateMode('atlas', { instant: false });
  else {
    afterSelectionChange({ rebuildStar: false, rebuildTerrain: false });
    const pose = getPose('atlas');
    tweenCamera(pose.pos, pose.target, 950);
  }
  if (tour.savedAuto) setAutoRotate(true, false);
  state.hoverDirty = true;
}

$('tour-skip').addEventListener('click', () => closeTour(true));
$('tour-prev').addEventListener('click', () => goTour(tour.step - 1));
$('tour-next').addEventListener('click', () => {
  if (tour.step >= TOUR_STEPS.length - 1) closeTour(true);
  else goTour(tour.step + 1);
});
$('tour-dots').addEventListener('click', (ev) => {
  const dot = ev.target.closest('.tour-dot');
  if (dot) goTour(Number(dot.dataset.step));
});

// ============================================================
// 主循环与启动
// ============================================================
function animate(now) {
  requestAnimationFrame(animate);
  if (cameraTween) {
    const p = clamp((now - cameraTween.t0) / cameraTween.dur, 0, 1), e = easeInOut(p);
    camera.position.lerpVectors(cameraTween.fromPos, cameraTween.toPos, e);
    controls.target.lerpVectors(cameraTween.fromTarget, cameraTween.toTarget, e);
    camera.lookAt(controls.target);
    if (p >= 1) { cameraTween = null; controls.enabled = true; state.transitioning = false; controls.update(); state.hoverDirty = true; }
  } else {
    controls.update();
  }
  camera.updateMatrixWorld();

  if (state.mode === 'atlas') {
    const pulse = 0.82 + 0.12 * Math.sin(now * 0.0023);
    atlasMeta.halo.material.opacity = pulse;
    atlasMeta.halo.scale.setScalar(1 + 0.006 * Math.sin(now * 0.0017));
    atlasMeta.haloGlow.material.opacity = 0.085 + 0.035 * Math.sin(now * 0.0017 + 0.7);
  }
  if (starMeta.marker && state.mode === 'star') {
    starMeta.marker.scale.setScalar(1 + 0.055 * Math.sin(now * 0.003));
  }

  if (state.hoverDirty) {
    state.hoverDirty = false;
    if (pointerState.inside && !pointerState.down && !state.transitioning) {
      const rect = canvas.getBoundingClientRect();
      const fake = { clientX: pointerState.x, clientY: pointerState.y };
      // pickAt 只需要坐标与 rect，不依赖事件的其它字段。
      const hit = pickAt(fake);
      setHover(hit);
    } else setHover(null);
  }
  updateAxisPositions();
  updateSceneLabelsPositions();
  renderer.render(scene, camera);
}

function showFatal(message) {
  const el = $('loading'); if (!el) return;
  el.classList.remove('done'); el.classList.add('error');
  const sub = $('loading-sub'); if (sub) sub.textContent = message;
  const title = el.querySelector('.loading-title'); if (title) title.textContent = '星图未能点亮';
}
window.showFatal = showFatal;

function boot() {
  if (!DATA || !Array.isArray(layers) || layers.length < 2) throw new Error('模型数据缺失');
  controls.autoRotate = state.autoRotate;
  setAutoRotate(state.autoRotate, false);
  // 首屏直接落在全景，不做相机补间。
  state.mode = null; activateMode('atlas', { instant: true });
  requestAnimationFrame(animate);
  requestAnimationFrame(() => { $('loading').classList.add('done'); window.__atlasReady = true; });

  window.__atlas = {
    ready: true,
    data: DATA,
    getState: () => ({ mode: state.mode, layer: state.layer, expert: state.expert, detail: state.detail, autoRotate: state.autoRotate, transitioning: state.transitioning, hover: state.hover }),
    setMode, selectLayer, selectExpert, setAutoRotate: (v, announce = true) => setAutoRotate(v, announce), resetView,
    freeze: () => { controls.autoRotate = false; },
    setSheetCollapsed,
    openTour: (step = 0) => openTour(step),
    closeTour: (markSeen = true) => closeTour(markSeen),
    goTour: (step) => goTour(step),
    getTourState: () => ({ active: tour.active, step: tour.step, total: TOUR_STEPS.length }),
    finishTween: () => { if (cameraTween) { camera.position.copy(cameraTween.toPos); controls.target.copy(cameraTween.toTarget); camera.lookAt(controls.target); cameraTween = null; state.transitioning = false; controls.enabled = true; controls.update(); state.hoverDirty = true; } },
    setCamera: (px, py, pz, tx, ty, tz) => { cameraTween = null; state.transitioning = false; controls.enabled = true; camera.position.set(px, py, pz); controls.target.set(tx, ty, tz); camera.lookAt(controls.target); controls.update(); state.hoverDirty = true; },
    openGuide: () => $('guide').showModal(),
  };
  let tourSeen = false;
  try { tourSeen = localStorage.getItem(TOUR_KEY) === '1'; } catch (err) { /* ignore */ }
  if (!tourSeen) setTimeout(() => { if (!tour.active && !$('guide').open) openTour(0); }, 950);
}

try { boot(); } catch (err) { showFatal(`初始化失败：${err.message}`); console.error(err); }
