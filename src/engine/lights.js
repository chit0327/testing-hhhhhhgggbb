// 光斑數量: how many bright points open into bokeh lights, for the background blur's 散景 (blur.js) and 對焦（景深）
// (dof.js). Both already decide per cell how much it is a light (base, 0..1: bright enough, and for 景深 much brighter
// than its surroundings). count 0..1 adjusts that, and 0.5 changes nothing (the picture is exactly as before):
//  - above 0.5 MORE lights: dimmer points that stand out from their surroundings on nearly every side (light through leaves,
//    small reflections) are added, fading in with the slider; a large bright area (wall, sky) and its edges are not.
//  - below 0.5 FEWER lights: the lights are found as peaks and ranked by strength (brightness × how much of a light);
//    only the strongest are kept, (count / 0.5)² of them: 0.25 → a quarter, 0 → none.
const sm = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/**
 * Y: linear luminance per cell (w×h), base: the light weight per cell as decided without 光斑數量, lo: the brightness
 * where a light starts (光斑範圍), count 0..1. Returns null at 0.5 (nothing to change), else
 * {extra: Float32Array | null — a weight to take the max with (more lights), keep: Float32Array | null — 0/1 to multiply by (fewer)}.
 */
export function lightCount(Y, w, h, base, lo, count) {
  const c = Number.isFinite(count) ? Math.min(1, Math.max(0, count)) : 0.5;
  if (Math.abs(c - 0.5) < 1e-6) return null;
  const n = w * h;
  if (c > 0.5) {
    // a point stands out on (nearly) every side: brighter than at least 6 of the 8 cells d away (an edge of a wall or the
    // sky is as bright as its neighbours on the inside and along it, so it never counts; a point up to ~d across does)
    const t = Math.sqrt((c - 0.5) / 0.5), d = Math.max(2, Math.round(w / 80)), extra = new Float32Array(n); // (√: the first half of the slider already adds lights, not mostly the last quarter)
    const lo2 = lo * (1 - 0.85 * t), a = 0.4 - 0.37 * t, b = 0.6 - 0.48 * t, nb = new Float32Array(8); // (at the top: from about a sixth of the brightness, standing out by 0.03–0.12)
    const at = (x, y) => Y[Math.min(h - 1, Math.max(0, y)) * w + Math.min(w - 1, Math.max(0, x))];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const q = y * w + x, v = Y[q]; if (v < lo2) continue;
      nb[0] = at(x - d, y); nb[1] = at(x + d, y); nb[2] = at(x, y - d); nb[3] = at(x, y + d); nb[4] = at(x - d, y - d); nb[5] = at(x + d, y - d); nb[6] = at(x - d, y + d); nb[7] = at(x + d, y + d);
      nb.sort(); const around = nb[5]; // (the 3rd brightest of the 8: up to 2 bright neighbours — other gaps in the leaves — are allowed; a straight edge has 5, a patch larger than a point more)
      extra[q] = t * sm(lo2, 1, v) * sm(a, b, v - around);
    }
    return { extra, keep: null };
  }
  // fewer: peaks of strength s, each cell belongs to the strongest peak near it
  const s = new Float32Array(n); for (let q = 0; q < n; q++) s[q] = base[q] * Y[q];
  const r = Math.max(2, Math.round(w / 120)), owner = new Int32Array(n).fill(-1), peaks = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const q = y * w + x; if (s[q] <= 1e-4) continue;
    let best = q;
    for (let dy = -r; dy <= r; dy++) { const yy = y + dy; if (yy < 0 || yy >= h) continue; for (let dx = -r; dx <= r; dx++) { const xx = x + dx; if (xx < 0 || xx >= w) continue; const k = yy * w + xx; if (s[k] > s[best] || (s[k] === s[best] && k < best)) best = k; } }
    owner[q] = best; if (best === q) peaks.push(q);
  }
  peaks.sort((p, q) => s[q] - s[p]);
  const K = Math.round(peaks.length * (c / 0.5) ** 2), kept = new Uint8Array(n);
  for (let i = 0; i < K; i++) kept[peaks[i]] = 1;
  const keep = new Float32Array(n);
  for (let q = 0; q < n; q++) { let o = owner[q]; for (let hop = 0; o >= 0 && owner[o] !== o && hop < 4096; hop++) o = owner[o]; keep[q] = o >= 0 && kept[o] ? 1 : 0; } // (follow to the peak the chain ends at)
  return { extra: null, keep, peaks: peaks.length, kept: K };
}
