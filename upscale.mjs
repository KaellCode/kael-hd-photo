#!/usr/bin/env node
/**
 * Upscale foto 2x / 4x
 * Instalasi :
 *   npm i onnxruntime-node sharp
 *
 * cara pakai nya lek:
 *   node upscale.mjs foto.jpg                    -> foto_2x.jpg   (default 2x)
 *   node upscale.mjs foto.jpg --scale 4          -> foto_4x.jpg
 *   node upscale.mjs foto.jpg hasil.png -s 4     -> output png (alpha tetap aman)
 *   node upscale.mjs foto.jpg -s 4 -q 95         -> kualitas jpg 95
 *   node upscale.mjs foto.jpg --tile 512         -> ubah ukuran potongan (hemat/percepat memori)
 *   
 */

import { createRequire } from 'module';
import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { Readable } from 'stream';
import { pipeline } from 'stream/promises';

if (process.argv.includes('-h') || process.argv.includes('--help')) {
  console.log('Upscale foto 2x/4x (Real-ESRGAN x4v3), jalan lokal.');
  console.log('Pakai: node upscale.mjs <input> [output] [--scale 2|4] [--quality 1-100] [--format jpg|png] [--tile 64-1024] [--model file.onnx]');
  console.log('Sebelum dipakai: npm i onnxruntime-node sharp');
  process.exit(0);
}

let ort, sharp;
try {
  const require = createRequire(import.meta.url);
  ort = require('onnxruntime-node');
  sharp = require('sharp');
} catch {
  console.error('Dependensi belum terpasang. Jalankan dulu:  npm i onnxruntime-node sharp');
  console.error('lalu ulangi perintahnya. Butuh Node.js >= 18.');
  process.exit(1);
}

const MODEL_NAME = 'realesr-general-x4v3.onnx';
const MODEL_SHA256 = '09b757accd747d7e423c1d352b3e8f23e77cc5742d04bae958d4eb8082b76fa4';
const MODEL_URLS = [
  'https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx',
  'https://raw.githubusercontent.com/Welders-don/image-enhancer-assets/main/models/realesr-general-x4v3.onnx',
];
const CACHE_DIR = path.join(os.homedir(), '.cache', 'upscaler-node');
const MODEL_PATH = path.join(CACHE_DIR, MODEL_NAME);
const TILE_DEFAULT = 256;
const OVERLAP = 16;

function parseArgs(argv) {
  const opts = { scale: 2, quality: 92, tile: TILE_DEFAULT, format: null, model: null };
  const rest = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      i++;
      if (i >= argv.length) throw new Error(`Nilai ${a} kosong`);
      return argv[i];
    };
    if (a === '-s' || a === '--scale') {
      const v = parseInt(next(), 10);
      if (v !== 2 && v !== 4) throw new Error('--scale hanya boleh 2 atau 4');
      opts.scale = v;
    } else if (a === '-q' || a === '--quality') {
      const v = parseInt(next(), 10);
      if (!(v >= 1 && v <= 100)) throw new Error('--quality harus 1..100');
      opts.quality = v;
    } else if (a === '-t' || a === '--tile') {
      const v = parseInt(next(), 10);
      if (!(v >= 64 && v <= 1024)) throw new Error('--tile harus 64..1024');
      opts.tile = v;
    } else if (a === '-f' || a === '--format') {
      const v = next().toLowerCase();
      if (v !== 'jpg' && v !== 'png') throw new Error('--format hanya jpg atau png');
      opts.format = v;
    } else if (a === '-m' || a === '--model') {
      opts.model = next();
    } else if (a === '-h' || a === '--help') {
      console.log('Pakai: node upscale.mjs <input> [output] [--scale 2|4] [--quality 1-100] [--format jpg|png] [--tile 64-1024] [--model file.onnx]');
      process.exit(0);
    } else if (a.startsWith('-')) {
      throw new Error(`Opsi tidak dikenal: ${a} (lihat --help)`);
    } else {
      rest.push(a);
    }
  }
  if (rest.length < 1) {
    console.log('Pakai: node upscale.mjs <input> [output] [--scale 2|4] [--quality 1-100] [--format jpg|png] [--tile 64-1024] [--model file.onnx]');
    process.exit(0);
  }
  opts.input = rest[0];
  opts.output = rest[1] || null;
  return opts;
}

function sha256File(file) {
  return new Promise((resolve, reject) => {
    const h = crypto.createHash('sha256');
    fs.createReadStream(file).on('data', (d) => h.update(d)).on('end', () => resolve(h.digest('hex'))).on('error', reject);
  });
}

async function downloadModel(dest) {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const tmp = dest + '.part';
  for (const url of MODEL_URLS) {
    try {
      process.stderr.write(`Mengunduh model dari ${new URL(url).host} ...\n`);
      const res = await fetch(url, { headers: { 'user-agent': 'upscaler-node/1.0' }, signal: AbortSignal.timeout(120_000) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      let got = 0;
      let last = 0;
      const src = Readable.fromWeb(res.body);
      src.on('data', (c) => {
        got += c.length;
        const mb = got / 1048576;
        if (mb - last >= 0.5) { last = mb; process.stderr.write(`  ${mb.toFixed(1)} MB\n`); }
      });
      await pipeline(src, fs.createWriteStream(tmp));
      const hash = await sha256File(tmp);
      if (hash !== MODEL_SHA256) throw new Error(`SHA-256 tidak cocok (${hash.slice(0, 12)}...)`);
      fs.renameSync(tmp, dest);
      process.stderr.write('Model siap.\n');
      return;
    } catch (e) {
      process.stderr.write(`Gagal: ${e.message}\n`);
      try { fs.unlinkSync(tmp); } catch {}
    }
  }
  throw new Error('Semua sumber model gagal diunduh. Unduh manual realesr-general-x4v3.onnx lalu pakai opsi -m, atau taruh file di ' + CACHE_DIR);
}

async function ensureModel(customPath) {
  if (customPath) {
    if (!fs.existsSync(customPath)) throw new Error(`File model tidak ada: ${customPath}`);
    return customPath;
  }
  if (fs.existsSync(MODEL_PATH)) {
    const hash = await sha256File(MODEL_PATH);
    if (hash === MODEL_SHA256) return MODEL_PATH;
    process.stderr.write('Model di cache tidak valid, mengunduh ulang...\n');
    fs.unlinkSync(MODEL_PATH);
  }
  await downloadModel(MODEL_PATH);
  return MODEL_PATH;
}

function tilePositions(max, tile) {
  const step = tile - OVERLAP;
  const pos = [];
  for (let p = 0; ; p += step) {
    if (p + tile >= max) { pos.push(max >= tile ? max - tile : 0); break; }
    pos.push(p);
  }
  return [...new Set(pos)];
}

async function upscaleBuffer(buf, session, opts) {
  const MS = 4;
  const tile = opts.tile;
  const base = sharp(buf, { limitInputPixels: false }).rotate();
  const hasAlpha = !!(await sharp(buf, { limitInputPixels: false }).metadata()).hasAlpha;
  const { data: rgb, info: rinfo } = await base.flatten({ background: '#ffffff' }).raw().toBuffer({ resolveWithObject: true });
  const W = rinfo.width, H = rinfo.height;
  if (!W || !H) throw new Error('Tidak bisa membaca dimensi gambar');
  if (W * H > 50_000_000) throw new Error('Gambar terlalu besar (maks 50 MP input). Kecilkan dulu atau pecah.');
  process.stderr.write(`Input ${W}x${H}${hasAlpha ? ' (alpha)' : ''} -> target ${W * opts.scale}x${H * opts.scale}\n`);

  const outW = W * MS, outH = H * MS;
  const out = Buffer.alloc(outW * outH * 3);

  const xs = tilePositions(W, tile);
  const ys = tilePositions(H, tile);
  const total = xs.length * ys.length;
  process.stderr.write(`Memproses ${total} tile (${tile}px, overlap ${OVERLAP}px)...\n`);

  let done = 0;
  const t0 = Date.now();
  for (let yi = 0; yi < ys.length; yi++) {
    for (let xi = 0; xi < xs.length; xi++) {
      const x0 = xs[xi], y0 = ys[yi];
      const patch = Buffer.allocUnsafe(tile * tile * 3);
      for (let r = 0; r < tile; r++) {
        const sy = Math.min(y0 + r, H - 1);
        const rowStart = sy * W * 3;
        const dstRow = r * tile * 3;
        for (let c = 0; c < tile; c++) {
          const sx = Math.min(x0 + c, W - 1);
          const si = rowStart + sx * 3, di = dstRow + c * 3;
          patch[di] = rgb[si];
          patch[di + 1] = rgb[si + 1];
          patch[di + 2] = rgb[si + 2];
        }
      }
      const n = tile * tile;
      const f32 = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) {
        f32[i] = patch[i * 3] / 255;
        f32[n + i] = patch[i * 3 + 1] / 255;
        f32[2 * n + i] = patch[i * 3 + 2] / 255;
      }
      const res = await session.run({ input: new ort.Tensor('float32', f32, [1, 3, tile, tile]) });
      const o = res.output.data;
      const OT = tile * MS, oHw = OT * OT;
      const F = OVERLAP * MS;
      const baseX = x0 * MS, baseY = y0 * MS;
      const gx0 = Math.max(baseX, 0), gx1 = Math.min(baseX + OT, outW);
      const gy0 = Math.max(baseY, 0), gy1 = Math.min(baseY + OT, outH);
      const rampL = xi > 0, rampT = yi > 0;
      for (let oy = gy0; oy < gy1; oy++) {
        const tr = oy - baseY;
        const vt = rampT && tr < F ? tr / F : 1;
        const dRow = oy * outW;
        for (let ox = gx0; ox < gx1; ox++) {
          const oc = ox - baseX;
          const wl = rampL && oc < F ? oc / F : 1;
          const w = vt * wl;
          const oi = tr * OT + oc;
          const di = (dRow + ox) * 3;
          let v = o[oi] * 255; v = v < 0 ? 0 : v > 255 ? 255 : v;
          out[di] = w >= 1 ? v : out[di] * (1 - w) + v * w;
          v = o[oHw + oi] * 255; v = v < 0 ? 0 : v > 255 ? 255 : v;
          out[di + 1] = w >= 1 ? v : out[di + 1] * (1 - w) + v * w;
          v = o[2 * oHw + oi] * 255; v = v < 0 ? 0 : v > 255 ? 255 : v;
          out[di + 2] = w >= 1 ? v : out[di + 2] * (1 - w) + v * w;
        }
      }
      done++;
      const pct = ((done / total) * 100).toFixed(0);
      process.stderr.write(`\r  tile ${done}/${total} (${pct}%)`);
    }
  }
  const dt = ((Date.now() - t0) / 1000).toFixed(1);
  process.stderr.write(`\n  inferensi selesai dalam ${dt}s\n`);

  if (opts.scale === 2) {
    const img4x = sharp(out, { raw: { width: outW, height: outH, channels: 3 } });
    const down = await img4x.resize({ width: outW / 2, height: outH / 2, kernel: 'lanczos3' }).raw().toBuffer();
    return { data: down, width: outW / 2, height: outH / 2, hasAlpha };
  }
  return { data: out, width: outW, height: outH, hasAlpha };
}

async function encodeResult(res, opts, inputExt) {
  const fmt = opts.format || (inputExt === 'png' ? 'png' : 'jpg');
  if (fmt === 'png') {
    if (res.hasAlpha) {
      const rgba = Buffer.alloc(res.width * res.height * 4);
      const alpha = await sharp(opts._alphaBuf, { raw: { width: opts._alphaW, height: opts._alphaH, channels: 1 } })
        .resize({ width: res.width, height: res.height, kernel: 'lanczos3' }).raw().toBuffer();
      for (let i = 0, j = 0; i < res.data.length; i += 3, j += 4) {
        rgba[j] = res.data[i]; rgba[j + 1] = res.data[i + 1]; rgba[j + 2] = res.data[i + 2]; rgba[j + 3] = alpha[j / 4];
      }
      return sharp(rgba, { raw: { width: res.width, height: res.height, channels: 4 } }).png().toBuffer();
    }
    return sharp(res.data, { raw: { width: res.width, height: res.height, channels: 3 } }).png().toBuffer();
  }
  return sharp(res.data, { raw: { width: res.width, height: res.height, channels: 3 } })
    .jpeg({ quality: opts.quality, mozjpeg: true }).toBuffer();
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const input = path.resolve(opts.input);
  if (!fs.existsSync(input)) throw new Error(`File tidak ada: ${input}`);

  const inputExt = path.extname(input).replace('.', '').toLowerCase();
  const fmt = opts.format || (inputExt === 'png' ? 'png' : 'jpg');
  const outPath = opts.output
    ? path.resolve(opts.output)
    : path.join(
        path.dirname(input),
        path.basename(input, path.extname(input)) + `_${opts.scale}x.${fmt}`
      );

  const modelPath = await ensureModel(opts.model);
  const session = await ort.InferenceSession.create(modelPath, {
    executionProviders: ['cpu'],
    graphOptimizationLevel: 'all',
    intraOpNumThreads: Math.min(8, Math.max(2, os.cpus().length)),
  });

  const raw = fs.readFileSync(input);
  if (fmt === 'png') {
    const m = await sharp(raw, { limitInputPixels: false }).metadata();
    if (m.hasAlpha) {
      const rot = sharp(raw, { limitInputPixels: false }).rotate();
      const { data: abuf, info: ainfo } = await rot.ensureAlpha().extractChannel(3).raw().toBuffer({ resolveWithObject: true });
      opts._alphaBuf = abuf;
      opts._alphaW = ainfo.width;
      opts._alphaH = ainfo.height;
    }
  }

  const res = await upscaleBuffer(raw, session, opts);
  const out = await encodeResult(res, opts, inputExt);
  fs.writeFileSync(outPath, out);
  const kb = (out.length / 1024).toFixed(0);
  console.log(`Selesai: ${outPath}  ${res.width}x${res.height}  ${kb} KB`);
}

main().catch((e) => {
  console.error('Gagal: ' + e.message);
  process.exit(1);
});
