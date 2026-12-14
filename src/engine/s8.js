// 8mm 效果: the look of a hand-held home-movie camera on Super 8 reversal film, applied to the finished picture
// (after the grade and the other effects, before 抽格拖影). Every part changes with the clip's time t (seconds) and is
// seeded only by it, so a given moment looks the same in the preview, in playback and in every export.
//  - 8mm 調色 (s8 0..1): reversal film (Ektachrome-like), fitted to the user's Super 8 reference ("Goodbye Summer '19"):
//    much richer colour (its chroma 0.068 against 0.039 of the user's clip), greys neutral to slightly cool in the
//    brights (not warm), blacks a little lifted, a gentle S and rolled-off whites (a 3D table, built once per value).
//  - 手持搖晃 (s8Shake 0..1): slow wandering of a hand-held camera (a few slow waves in x, y and a slight roll) plus the
//    small frame-to-frame jump of the film in the gate; the picture is zoomed in just enough to hide the edges.
//  - 顏色變化 (s8Color 0..1): a soft patch near an edge whose colour keeps drifting (warm orange ↔ magenta ↔ yellow, like
//    uneven processing or a light leak) and a slight frame-to-frame wobble of the colour balance of the whole picture.
//  - 污漬 (s8Dirt 0..1): dust specks that last one frame, hairs caught in the gate (they reach in from the picture's edge
//    and stay a few seconds, trembling), and faint brownish smudges that come and go.
//  - 片框 (s8Frame 0 / 1): the scanned film strip as in the reference — the picture (1.375 : 1, Super 8) in a black
//    surround with a hard, slightly uneven edge, and the sprocket hole on its left glowing red-orange and yellow at the
//    rim. The picture is cropped to that shape (the middle of the frame is kept).
//  - 光線變化 (s8Flicker 0..1): exposure breathing slowly with now and then a brighter frame, a centre-weighted uneven light
//    whose strength breathes, and a soft shoulder so brighter frames never cut the whites flat.
import { S2L } from './color.js';
import { srgbToOklab, oklabToSrgb } from './color.js';
import { hash3 } from './film.js';

export const S8_KEYS = ['s8', 's8Shake', 's8Color', 's8Dirt', 's8Flicker', 's8Frame'];
export const S8_DEFAULT = { s8: 0.7, s8Shake: 0.5, s8Color: 0.3, s8Dirt: 0.4, s8Flicker: 0.5, s8Frame: 1 }; // 套用 8mm
// what 套用 8mm also sets elsewhere on the panel (film is grainy, soft and darker at the edges)
export const S8_EXTRA = { filmGrain: 0.25, filmGrainSize: 0.6, filmSoft: 0.45, halation: 0.25, vignette: 0.35, vignetteSize: 0.5 };
const c01 = (v) => Math.min(1, Math.max(0, +v || 0));
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const l2s = (v) => 255 * (v <= 0.0031308 ? 12.92 * Math.max(0, v) : 1.055 * Math.pow(v, 1 / 2.4) - 0.055);

export function s8Plan(fx) {
  if (!fx) return null;
  const p = { look: c01(fx.s8), shake: c01(fx.s8Shake), color: c01(fx.s8Color), dirt: c01(fx.s8Dirt), flicker: c01(fx.s8Flicker), frame: c01(fx.s8Frame) >= 0.5 };
  return p.look || p.shake || p.color || p.dirt || p.flicker || p.frame ? p : null;
}

// smooth pseudo-random wave: a sum of three sines with fixed, unrelated frequencies and phases (seed picks them)
function wave(t, seed, f0) {
  let v = 0;
  for (let k = 0; k < 3; k++) {
    const f = f0 * (0.6 + 1.1 * hash3(seed, k, 11)) * (1 + k * 0.9), ph = 6.2832 * hash3(seed, k, 23);
    v += Math.sin(6.2832 * f * t + ph) / (1 + k * 0.7);
  }
  return v / 1.9; // ≈ −1..1
}
const frameOf = (t) => Math.floor(t * 24 + 1e-6); // film frames (24 a second) for the per-frame parts

/** where the camera points at time t: {dx, dy (fractions of the width), rot (radians)} */
export function shakeAt(t, amt) {
  if (!amt) return { dx: 0, dy: 0, rot: 0 };
  const fr = frameOf(t), jx = (hash3(fr, 3, 71) - 0.5), jy = (hash3(fr, 5, 73) - 0.5); // gate weave: frame to frame
  return {
    // (fitted to the user's 8mm-style reference at 50: a frame-to-frame step of about 0.08 % of the width across and
    // 0.11 % up and down — the picture bobs more vertically — with a jitter of 0.06–0.08 %)
    dx: amt * (0.012 * wave(t, 1, 0.45) + 0.0035 * wave(t, 2, 2.2) + 0.0026 * jx),
    dy: amt * (0.012 * wave(t, 3, 0.5) + 0.0045 * wave(t, 4, 2.6) + 0.0048 * jy),
    rot: amt * 0.006 * wave(t, 5, 0.35),
  };
}
/** exposure gain of the frame at time t (flicker) */
export function flickerAt(t, amt) {
  if (!amt) return 1;
  // mostly a slow breathing (0.5–2 s, like a camera's exposure hunting), a faint frame-to-frame unevenness, and now
  // and then (about 1 frame in 25) one frame that flashes brighter — half the frame-to-frame change of the first
  // version (the user's reference changes about 1 level a frame where that changed 2)
  const fr = frameOf(t), r = hash3(fr, 9, 97) - 0.5, jump = hash3(fr, 9, 101) < 0.04 ? 0.22 + 0.15 * hash3(fr, 9, 103) : 0;
  return Math.pow(2, amt * (0.16 * wave(t, 6, 0.55) + 0.07 * wave(t, 18, 1.3) + 0.05 * r + jump));
}

// ---- 8mm 調色: a 3D table (sRGB in, sRGB out), cached per strength
const LN = 25;
let lutCache = { key: -1, data: null };
function s8Colour(r, g, b, s, out) {
  const lab = srgbToOklab(r, g, b, [0, 0, 0]);
  let [L, A, B] = lab;
  // tone: blacks a little lifted, a gentle S in the middle, whites rolled off (reversal film shown on a screen)
  const Ls = L + 0.14 * Math.sin(Math.PI * (L - 0.5)) * L * (1 - L) * 4 * 0.5;
  const Lc = Math.min(1, Math.max(0, Ls)), Lt = Lc + 0.12 * (1 - Lc) ** 3 - 0.06 * smooth(0.7, 1, L) * (L - 0.7) / 0.3; // (black → 0.12, mid-grey kept, white → 0.94)
  L = L + (Lt - L) * s;
  // colours: richer everywhere (reversal film), very strong colours eased so they do not clip
  const C = Math.hypot(A, B);
  if (C > 1e-5) {
    let Cn = C * (1 + 0.6 * s);
    if (Cn > 0.16) Cn = 0.16 + (Cn - 0.16) * 0.45;
    A *= Cn / C; B *= Cn / C;
  }
  // cast: greys neutral, the brights a touch cool (the reference: OKLab a, b ≈ −0.008, −0.009 in its bright greys)
  const hi = smooth(0.5, 0.95, L);
  A += s * -0.007 * hi; B += s * -0.008 * hi;
  const o = oklabToSrgb(L, A, B, out);
  for (let c = 0; c < 3; c++) o[c] = Math.min(1, Math.max(0, o[c]));
  return o;
}
export function s8Lut(s) {
  const key = Math.round(s * 1000);
  if (lutCache.key === key) return lutCache.data;
  const d = new Float32Array(LN * LN * LN * 3), o = [0, 0, 0];
  for (let b = 0; b < LN; b++) for (let g = 0; g < LN; g++) for (let r = 0; r < LN; r++) {
    s8Colour(r / (LN - 1), g / (LN - 1), b / (LN - 1), s, o);
    const i = 3 * ((b * LN + g) * LN + r); d[i] = o[0] * 255; d[i + 1] = o[1] * 255; d[i + 2] = o[2] * 255;
  }
  lutCache = { key, data: d };
  return d;
}
function lutApply(d, r, g, b, out) { // r, g, b 0..255; trilinear
  const fr = r / 255 * (LN - 1), fg = g / 255 * (LN - 1), fb = b / 255 * (LN - 1);
  const r0 = Math.min(LN - 2, fr | 0), g0 = Math.min(LN - 2, fg | 0), b0 = Math.min(LN - 2, fb | 0), tr = fr - r0, tg = fg - g0, tb = fb - b0;
  const i000 = 3 * ((b0 * LN + g0) * LN + r0), dR = 3, dG = 3 * LN, dB = 3 * LN * LN;
  for (let c = 0; c < 3; c++) {
    const i = i000 + c;
    const c00 = d[i] + (d[i + dR] - d[i]) * tr, c10 = d[i + dG] + (d[i + dG + dR] - d[i + dG]) * tr;
    const c01v = d[i + dB] + (d[i + dB + dR] - d[i + dB]) * tr, c11 = d[i + dB + dG] + (d[i + dB + dG + dR] - d[i + dB + dG]) * tr;
    const e0 = c00 + (c10 - c00) * tg, e1 = c01v + (c11 - c01v) * tg;
    out[c] = e0 + (e1 - e0) * tb;
  }
  return out;
}
// sRGB 0..255 (fractional) → linear, and linear → sRGB 0..255, by tables (the per-pixel pass would spend most of its time in pow)
const LIN = new Float32Array(1021); for (let i = 0; i <= 1020; i++) { const v = i / 1020; LIN[i] = v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }
// brightening with a soft shoulder (film over-exposure): the added light fills the headroom 1 − v gradually, so a
// brighter frame turns whites a brighter cream instead of cutting them flat; darkening is a plain gain
const lift = (v, k) => { if (k <= 1) return v * k; const h = 1 - v; return h <= 0 ? v : v + h * (1 - Math.exp(-(v * k - v) / h)); };
const lin = (v) => LIN[Math.round(v * 4)];
const SR = new Float32Array(4097); for (let i = 0; i <= 4096; i++) SR[i] = l2s((i / 4096) ** 2);
const srgb = (v) => SR[Math.round(Math.sqrt(v < 0 ? 0 : v > 1 ? 1 : v) * 4096)];

// the drifting colour of the 顏色變化 patch at time t (linear-light RGB gains − 1), and where the patch is
function patchAt(t) {
  const ph = 0.5 + 0.5 * wave(t, 7, 0.12), ph2 = 0.5 + 0.5 * wave(t, 8, 0.2);
  // warm orange → magenta → yellow, mixed by two slow waves
  const orange = [0.4, 0.09, -0.18], magenta = [0.26, -0.15, 0.18], yellow = [0.26, 0.22, -0.26];
  const col = orange.map((v, c) => v * (1 - ph) + (magenta[c] * (1 - ph2) + yellow[c] * ph2) * ph);
  // the patch wanders slowly along the edges (an angle round the frame), its size breathes
  const ang = 6.2832 * (0.15 + 0.5 * wave(t, 12, 0.05)), size = 0.32 + 0.1 * wave(t, 13, 0.15), str = 0.6 + 0.4 * wave(t, 14, 0.25);
  return { col, cx: 0.5 + 0.62 * Math.cos(ang), cy: 0.5 + 0.62 * Math.sin(ang), size, str: Math.max(0, str) };
}

/** 8mm 效果 on one frame, in place on RGBA. t: the frame's time in the clip (seconds). Returns true when applied. */
export function apply8mm(img, w, h, fx, t = 0) {
  const P = s8Plan(fx);
  if (!P) return false;
  t = Number.isFinite(+t) ? +t : 0;
  const n = w * h, fr = frameOf(t);
  // 1. 手持搖晃: resample the picture moved, rolled and zoomed in just enough to keep the edges covered
  if (P.shake > 0) {
    const sh = shakeAt(t, P.shake), src = img.slice();
    const maxD = P.shake * 0.0245, zoom = 1 + 2 * maxD + P.shake * 0.006 * (w + h) / Math.min(w, h);
    const cs = Math.cos(sh.rot) / zoom, sn = Math.sin(sh.rot) / zoom, cx = w / 2 + sh.dx * w, cy = h / 2 + sh.dy * w;
    for (let y = 0; y < h; y++) {
      const ry = y + 0.5 - h / 2;
      for (let x = 0; x < w; x++) {
        const rx = x + 0.5 - w / 2;
        let sx = cx + cs * rx - sn * ry - 0.5, sy = cy + sn * rx + cs * ry - 0.5;
        sx = Math.min(w - 1, Math.max(0, sx)); sy = Math.min(h - 1, Math.max(0, sy));
        const x0 = sx | 0, y0 = sy | 0, x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), tx = sx - x0, ty = sy - y0;
        const a = 4 * (y0 * w + x0), b = 4 * (y0 * w + x1), c = 4 * (y1 * w + x0), d = 4 * (y1 * w + x1), p = 4 * (y * w + x);
        for (let k = 0; k < 3; k++) img[p + k] = (src[a + k] * (1 - tx) + src[b + k] * tx) * (1 - ty) + (src[c + k] * (1 - tx) + src[d + k] * tx) * ty;
      }
    }
  }
  // 2. 8mm 調色 (the table), then light and colour changes in linear light, one pass. The uneven light and the patch are
  // Gaussians, separable: exp(−(dx² + dy²)) = exp(−dx²)·exp(−dy²), so they are kept per column and per row
  const lut = P.look > 0 ? s8Lut(P.look) : null, o = [0, 0, 0];
  const gain = flickerAt(t, P.flicker);
  // uneven light: brighter in the middle like an old camera or projector, the hot spot breathing in strength and
  // only nudging about the centre (it no longer wanders across the frame like a searchlight); up to ±14 % at full
  const ux = 0.5 + 0.05 * wave(t, 15, 0.18), uy = 0.47 + 0.04 * wave(t, 16, 0.15), uAmt = P.flicker * 0.14 * (0.55 + 0.45 * wave(t, 17, 0.35));
  // colour balance wobble of the whole frame (frame to frame, ±3 % at full)
  const wob = [0, 1, 2].map((c) => 1 + P.color * 0.06 * (hash3(fr, 20 + c, 31) - 0.5 + 0.5 * wave(t, 21 + c, 0.7)));
  const pt = P.color > 0 ? patchAt(t) : null, inv = 1 / Math.max(w, h);
  const needLight = gain !== 1 || uAmt > 0 || P.color > 0;
  const ex = new Float32Array(w), ey = new Float32Array(h), px = new Float32Array(w), py = new Float32Array(h);
  for (let x = 0; x < w; x++) { const nx = (x + 0.5) / w; ex[x] = Math.exp(-2 * (nx - ux) ** 2 / 0.35); if (pt) { const d = (x - pt.cx * w) * inv; px[x] = Math.exp(-d * d / (pt.size * pt.size * 0.5)); } }
  for (let y = 0; y < h; y++) { const ny = (y + 0.5) / h; ey[y] = Math.exp(-2 * (ny - uy) ** 2 / 0.35); if (pt) { const d = (y - pt.cy * h) * inv; py[y] = P.color * pt.str * Math.exp(-d * d / (pt.size * pt.size * 0.5)); } }
  const c0 = pt ? pt.col[0] : 0, c1 = pt ? pt.col[1] : 0, c2 = pt ? pt.col[2] : 0;
  for (let y = 0; y < h; y++) {
    const eyy = ey[y], pyy = py[y];
    for (let x = 0; x < w; x++) {
      const p = 4 * (y * w + x);
      let r = img[p], g = img[p + 1], b = img[p + 2];
      if (lut) { lutApply(lut, r, g, b, o); r = o[0]; g = o[1]; b = o[2]; }
      if (needLight) {
        let k = gain;
        if (uAmt > 0) k *= 1 + uAmt * (ex[x] * eyy - 0.35);
        let kr = k * wob[0], kg = k * wob[1], kb = k * wob[2];
        if (pt) { const m = px[x] * pyy; if (m > 0.002) { kr *= 1 + m * c0; kg *= 1 + m * c1; kb *= 1 + m * c2; } }
        r = srgb(lift(lin(r), kr)); g = srgb(lift(lin(g), kg)); b = srgb(lift(lin(b), kb));
      }
      img[p] = r; img[p + 1] = g; img[p + 2] = b;
    }
  }
  // 3. 污漬: dust specks (one frame each), a hair now and then, faint smudges that last a little
  if (P.dirt > 0) {
    const s = w / 1280;
    const dark = (x, y, rad, a, col) => { // a soft round spot multiplied in (col: the dirt's colour, 0..1 per channel)
      const R = Math.ceil(rad * 1.6);
      for (let yy = Math.max(0, Math.floor(y - R)); yy <= Math.min(h - 1, Math.ceil(y + R)); yy++) for (let xx = Math.max(0, Math.floor(x - R)); xx <= Math.min(w - 1, Math.ceil(x + R)); xx++) {
        const d = Math.hypot(xx - x, yy - y) / rad, m = a * (1 - smooth(0.55, 1.25, d));
        if (m <= 0) continue;
        const p = 4 * (yy * w + xx);
        for (let c = 0; c < 3; c++) img[p + c] = img[p + c] * (1 - m) + img[p + c] * col[c] * m;
      }
    };
    // dust
    const N = Math.round(P.dirt * 14 * (0.5 + hash3(fr, 40, 3)));
    for (let i = 0; i < N; i++) {
      const x = hash3(fr, i, 41) * w, y = hash3(fr, i, 43) * h, rad = (0.8 + 3.2 * hash3(fr, i, 47) ** 2) * Math.max(0.6, s);
      const light = hash3(fr, i, 53) < 0.2; // most dust prints dark, some light (a scratch in the emulsion)
      if (light) { const R = Math.ceil(rad); for (let yy = Math.max(0, Math.floor(y - R)); yy <= Math.min(h - 1, y + R); yy++) for (let xx = Math.max(0, Math.floor(x - R)); xx <= Math.min(w - 1, x + R); xx++) { const m = 0.6 * (1 - smooth(0.5, 1.2, Math.hypot(xx - x, yy - y) / rad)); if (m > 0) { const p = 4 * ((yy | 0) * w + (xx | 0)); for (let c = 0; c < 3; c++) img[p + c] += (255 - img[p + c]) * m; } } }
      else dark(x, y, rad, 0.85, [0.08, 0.07, 0.06]);
    }
    // hairs caught in the gate: from a point on the picture's edge, reaching inwards, curling; each stays about three
    // seconds (trembling a little from frame to frame); about half the time one is there (more with more dirt)
    const seg3 = Math.floor(t / 3), E = P.frame ? frameCrop(w, h) : { x0: 0, y0: 0, x1: w - 1, y1: h - 1 }; // (with 片框: the part of the picture that stays)
    for (let i = 0; i < 2; i++) {
      if (hash3(seg3, 60 + i, 7) > 0.45 * P.dirt + 0.05 - 0.2 * i) continue;
      const side = Math.floor(hash3(seg3, 61 + i, 7) * 4), u0 = 0.1 + 0.8 * hash3(seg3, 62 + i, 7);
      const x0 = side === 0 ? E.x0 : side === 1 ? E.x1 : E.x0 + u0 * (E.x1 - E.x0), y0 = side === 2 ? E.y0 : side === 3 ? E.y1 : E.y0 + u0 * (E.y1 - E.y0);
      const inward = side === 0 ? 0 : side === 1 ? Math.PI : side === 2 ? Math.PI / 2 : -Math.PI / 2;
      const len = (25 + 70 * hash3(seg3, 63 + i, 7)) * s, a0 = inward + (hash3(seg3, 64 + i, 7) - 0.5) * 1.6, bend = (hash3(seg3, 65 + i, 7) - 0.5) * 5;
      const jx = (hash3(fr, 66 + i, 7) - 0.5) * 1.2 * s, jy = (hash3(fr, 67 + i, 7) - 0.5) * 1.2 * s;
      for (let q = 0; q <= 70; q++) { const u = q / 70, a = a0 + bend * u * u; dark(x0 + jx + Math.cos(a0) * len * u + Math.cos(a) * len * 0.25 * u, y0 + jy + Math.sin(a0) * len * u + Math.sin(a) * len * 0.25 * u, 0.85 * Math.max(0.7, s), 0.8, [0.06, 0.05, 0.05]); }
    }
    // smudges: two faint brownish patches, each lasting about half a second
    const seg = Math.floor(t * 2);
    for (let i = 0; i < 2; i++) {
      if (hash3(seg, 70 + i, 5) > 0.55 * P.dirt + 0.1) continue;
      const x = hash3(seg, 72 + i, 5) * w, y = hash3(seg, 74 + i, 5) * h, rad = (25 + 60 * hash3(seg, 76 + i, 5)) * s;
      dark(x, y, rad, 0.16 * P.dirt, [0.78, 0.66, 0.5]);
    }
  }
  // 4. 片框: the picture into the film frame, the black surround and the sprocket hole
  if (P.frame) applyFrame(img, w, h, t);
  return true;
}

/** the film frame's layout for a w × h output: the picture box and the sprocket hole (pixels) */
export function frameLayout(w, h) {
  const AR = 1.375; // Super 8 picture
  // (the reference, 16 : 9: picture from 10.7 % to 88.3 % of the width, full height; the hole's right edge at 10.3 %,
  // from 38 % to 66 % of the height)
  let bw = Math.min(0.776 * w, AR * h), bh = bw / AR;
  const bx = Math.round(0.107 * w + (0.776 * w - bw) / 2), by = Math.round((h - bh) / 2);
  bw = Math.round(bw); bh = Math.round(bh);
  const ph = 0.283 * bh, pr = bx - 0.004 * w;
  // (the hole runs off the left edge of the strip as scanned: only its right part shows; small rounded corners)
  return { bx, by, bw, bh, hole: { x0: pr - 0.42 * bh, x1: pr, y0: by + 0.38 * bh, y1: by + 0.38 * bh + ph, r: 0.03 * bh } };
}
/** the part of the w × h picture that the film frame shows (source pixels) */
function frameCrop(w, h) {
  const L = frameLayout(w, h), sc = Math.max(L.bw / w, L.bh / h), ox = (w - L.bw / sc) / 2, oy = (h - L.bh / sc) / 2;
  return { x0: ox, y0: oy, x1: w - 1 - ox, y1: h - 1 - oy };
}
function applyFrame(img, w, h, t) {
  const L = frameLayout(w, h), src = img.slice(), fr = frameOf(t), s = h / 720;
  // the source cropped to the picture's shape (cover: the middle kept) and scaled into the box
  const sc = Math.max(L.bw / w, L.bh / h), ox = (w - L.bw / sc) / 2, oy = (h - L.bh / sc) / 2;
  // the edge: hard, a little uneven (a slow wobble along each side, fixed: it is the camera's gate), corners barely rounded
  const nick = (u, side) => 0.9 * s * (Math.sin(u * 37 + side * 2.1) * 0.5 + Math.sin(u * 91 + side * 5.3) * 0.3 + (hash3(Math.floor(u * 160), side, 13) - 0.5) * 0.8);
  const cr = 0.008 * L.bh, H = L.hole, hcx = (H.x0 + H.x1) / 2, hcy = (H.y0 + H.y1) / 2, hw = (H.x1 - H.x0) / 2, hh = (H.y1 - H.y0) / 2;
  const glowW = Math.max(1, 1.6 * s), breathe = 0.9 + 0.1 * Math.sin(t * 2.3) * (hash3(fr, 90, 1) * 0.5 + 0.5);
  // the uneven edge per row (left, right sides) and per column (top, bottom): computed once, not per pixel
  const nL = new Float32Array(h), nR = new Float32Array(h), nT = new Float32Array(w), nB = new Float32Array(w);
  for (let y = 0; y < h; y++) { const v = (y - L.by) / L.bh; nL[y] = nick(v, 0); nR[y] = nick(v, 1); }
  for (let x = 0; x < w; x++) { const u = (x - L.bx) / L.bw; nT[x] = nick(u, 2); nB[x] = nick(u, 3); }
  const reach = glowW * 4, hx0 = H.x0 - reach, hx1 = H.x1 + reach, hy0 = H.y0 - reach, hy1 = H.y1 + reach;
  for (let y = 0; y < h; y++) {
    const nearHoleY = y >= hy0 && y <= hy1;
    for (let x = 0; x < w; x++) {
      const p = 4 * (y * w + x);
      // distance inside the picture box (positive inside), with the uneven edge and rounded corners
      const dl = x - L.bx - nL[y], dr = L.bx + L.bw - x - nR[y], dt = y - L.by - nT[x], db = L.by + L.bh - y - nB[x];
      let din = Math.min(dl, dr, dt, db);
      if (din > cr + 2) { // (well inside the picture: a plain copy of the resampled source)
        const sx = Math.min(w - 1, Math.max(0, ox + (x - L.bx + 0.5) / sc - 0.5)), sy = Math.min(h - 1, Math.max(0, oy + (y - L.by + 0.5) / sc - 0.5));
        const x0 = sx | 0, y0 = sy | 0, x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), tx = sx - x0, ty = sy - y0;
        const a = 4 * (y0 * w + x0), bb = 4 * (y0 * w + x1), c = 4 * (y1 * w + x0), d = 4 * (y1 * w + x1);
        for (let k = 0; k < 3; k++) img[p + k] = (src[a + k] * (1 - tx) + src[bb + k] * tx) * (1 - ty) + (src[c + k] * (1 - tx) + src[d + k] * tx) * ty;
        continue;
      }
      const qx = Math.max(0, cr - Math.min(dl, dr)), qy = Math.max(0, cr - Math.min(dt, db));
      if (qx > 0 && qy > 0) din = cr - Math.hypot(qx, qy);
      const m = Math.min(1, Math.max(0, din + 0.5)); // (anti-aliased edge)
      let r = 3, g = 3, b = 4; // the surround: film base seen black
      // the sprocket hole: a rounded rectangle, deep red inside, its rim glowing (red-orange top / left, yellow right / bottom)
      if (nearHoleY && x >= hx0 && x <= hx1) {
        const ex = Math.abs(x - hcx) - (hw - H.r), ey = Math.abs(y - hcy) - (hh - H.r);
        const sd = Math.hypot(Math.max(ex, 0), Math.max(ey, 0)) + Math.min(Math.max(ex, ey), 0) - H.r;
        const rim = Math.exp(-((sd / glowW) ** 2)) * breathe, inside = sd < 0 ? Math.min(1, -sd / glowW) : 0;
        const k = Math.min(1, Math.max(0, 0.5 + 0.5 * ((x - hcx) / hw + (y - hcy) / hh) * 0.8)); // 0: top-left … 1: bottom-right
        const rc = 225 + 25 * k, gc = 50 + 170 * k * k, bc = 30 + 40 * k;
        r = r * (1 - inside) + 34 * inside + rc * rim; g = g * (1 - inside) + 2 * inside + gc * rim; b = b * (1 - inside) + 6 * inside + bc * rim;
      }
      if (m > 0) {
        const sx = Math.min(w - 1, Math.max(0, ox + (x - L.bx + 0.5) / sc - 0.5)), sy = Math.min(h - 1, Math.max(0, oy + (y - L.by + 0.5) / sc - 0.5));
        const x0 = sx | 0, y0 = sy | 0, x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), tx = sx - x0, ty = sy - y0;
        const a = 4 * (y0 * w + x0), bb = 4 * (y0 * w + x1), c = 4 * (y1 * w + x0), d = 4 * (y1 * w + x1);
        const pr = (src[a] * (1 - tx) + src[bb] * tx) * (1 - ty) + (src[c] * (1 - tx) + src[d] * tx) * ty;
        const pg = (src[a + 1] * (1 - tx) + src[bb + 1] * tx) * (1 - ty) + (src[c + 1] * (1 - tx) + src[d + 1] * tx) * ty;
        const pb = (src[a + 2] * (1 - tx) + src[bb + 2] * tx) * (1 - ty) + (src[c + 2] * (1 - tx) + src[d + 2] * tx) * ty;
        r = r * (1 - m) + pr * m; g = g * (1 - m) + pg * m; b = b * (1 - m) + pb * m;
      }
      img[p] = r; img[p + 1] = g; img[p + 2] = b;
    }
  }
}
