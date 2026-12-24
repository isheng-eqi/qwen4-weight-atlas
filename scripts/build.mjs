import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = (p) => fs.readFileSync(path.join(root, p), 'utf8');
const readBuf = (p) => fs.readFileSync(path.join(root, p));

const modelText = read('data/model_data.json');
const model = JSON.parse(modelText);
const terrain = readBuf('data/terrain.bin');
const expected = model.layers.length * 256 * 512 * 2;
if (terrain.length !== expected) throw new Error(`terrain.bin length ${terrain.length} != ${expected}`);

const result = await build({
  entryPoints: [path.join(root, 'src/main.js')],
  bundle: true,
  format: 'iife',
  target: ['chrome110', 'edge110'],
  minify: true,
  legalComments: 'none',
  write: false,
  logLevel: 'warning',
});
const js = result.outputFiles[0].text;
const css = read('src/style.css');
const template = read('src/template.html');
const terrainB64 = terrain.toString('base64');
const outDir = path.join(root, 'docs');
fs.mkdirSync(path.join(outDir, 'assets'), { recursive: true });

let html = template;
const replacements = [
  ['/*__CSS__*/', () => css],
  ['/*__MODEL__*/', () => modelText],
  ['/*__TERRAIN__*/', () => terrainB64],
  ['/*__JS__*/', () => js],
];
for (const [marker, value] of replacements) {
  if (!html.includes(marker)) throw new Error(`marker missing: ${marker}`);
  html = html.replace(marker, value);
}
if (/\/\*__(?:CSS|MODEL|TERRAIN|JS)__\*\//.test(html)) throw new Error('unreplaced marker');
const out = path.join(outDir, 'index.html');
fs.writeFileSync(out, html, 'utf8');
console.log(JSON.stringify({
  out,
  htmlMB: +(Buffer.byteLength(html) / 1e6).toFixed(2),
  jsKB: +(Buffer.byteLength(js) / 1024).toFixed(1),
  cssKB: +(Buffer.byteLength(css) / 1024).toFixed(1),
  modelKB: +(Buffer.byteLength(modelText) / 1024).toFixed(1),
  terrainMB: +(terrain.length / 1e6).toFixed(2),
}, null, 2));
