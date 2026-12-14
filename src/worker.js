// Processing worker: fits the reference grade, bakes LUTs, builds region masks from the CONFIRMED
// LightingIntent it receives, and renders frames. The page never renders pixels itself, so the dialog
// preview, the result preview and the export all come out of this one code path.
import { fitGrade, bakeLUT, bakeLook, sampleOklab, LUT_SIZE } from './engine/grade.js';
import { fitCandidates, autoSkinFollow, withFollow } from './engine/autofit.js';
import { deserializeIntent, effectiveRegions, hashIntent, MASK_W } from './engine/intent.js';
import { regionMasks } from './engine/regionmasks.js';
import { evField, lightnessGrid } from './engine/masks.js';
import { renderFrame, applyEffects, effectsPlan, FX_KEYS } from './engine/render.js';
import { gpuRenderer } from './engine/gpu.js';
import { gpuEffects } from './engine/gpufx.js';

// ---- the per-pixel grade on the graphics card (engine/gpu.js) where it is measured to be faster AND to give the same
// picture: decided once, on the first frame graded (both are run on it), like the segmentation's CPU / GPU choice. Any
// GPU failure (the browser taking the context back, too many layers) grades that frame on the processor and keeps the
// processor from then on. The effects after it: effectsFrame below (the background blur stays on the processor).
let gpu = null, gpuForce = null; // gpuForce: 'on' | 'off' (tests), else measured
const gradeInfo = { mode: null, renderer: '', cpuMs: null, gpuMs: null, maxDiff: null, why: '' };
function gradeFrame(src, w, h, lut, ev, layers) {
  const cpu = () => renderFrame(src, w, h, lut, ev, undefined, null, layers);
  if (gpuForce === 'off') { gradeInfo.mode = 'cpu'; gradeInfo.why = '已設定使用處理器'; return cpu(); }
  if (gradeInfo.mode === 'cpu' && gpuForce !== 'on') return cpu();
  if (!gpu) {
    try { gpu = gpuRenderer(); } catch (err) { gradeInfo.why = err.message; }
    if (!gpu) { gradeInfo.mode = 'cpu'; gradeInfo.why = gradeInfo.why || '不支援 WebGL2'; return cpu(); }
    gradeInfo.renderer = gpu.info.renderer;
  }
  try {
    if (gradeInfo.mode === null && gpuForce !== 'on') { // decide: the same picture, and faster (both warmed up once)
      cpu(); gpu.render(src, w, h, lut, ev, layers);
      let t = performance.now(); const a = cpu(); gradeInfo.cpuMs = performance.now() - t;
      t = performance.now(); const b = gpu.render(src, w, h, lut, ev, layers); gradeInfo.gpuMs = performance.now() - t;
      let mx = 0; for (let i = 0; i < a.length; i++) { if ((i & 3) === 3) continue; const d = Math.abs(a[i] - b[i]); if (d > mx) mx = d; }
      gradeInfo.maxDiff = mx;
      gradeInfo.mode = mx <= 2 && gradeInfo.gpuMs * 1.2 < gradeInfo.cpuMs ? 'gpu' : 'cpu';
      if (gradeInfo.mode === 'cpu') gradeInfo.why = mx > 2 ? `顯示卡結果不同（差異 ${mx}）` : '顯示卡沒有比處理器快';
      return a;
    }
    const out = gpu.render(src, w, h, lut, ev, layers);
    if (gradeInfo.mode !== 'gpu') gradeInfo.mode = 'gpu';
    return out;
  } catch (err) { // context lost / unsupported case: this frame and the next ones on the processor
    gradeInfo.mode = 'cpu'; gradeInfo.why = err.message;
    return cpu();
  }
}
import { applyFilm, hasFilm } from './engine/film.js';
import { applyFringe, fringePlan } from './engine/fringe.js';
import { applyLensBlur, lensPlan, stepFrame, stepPlan } from './engine/motion.js';
const playStep = {}; // 抽格拖影 during the preview's playback (a job keeps its own in its temporal state)
import { dofPlan, dofScale, depthRange, normaliseDepth, focusDepth, applyDof, tiltDepth } from './engine/dof.js';
import { layerStats, fitLayers, applyLayers, statsBy, fitBy, applyBy } from './engine/layermatch.js';
import { classGrid, classSampler, classShares, CLASSES } from './engine/classes.js';
const segGrid = (seg) => { const mh = seg && seg.person ? seg.person.length / MASK_W : 0; return Number.isInteger(mh) && mh > 0 ? { person: seg.person, mw: MASK_W, mh } : null; };
const rawDepth = (d) => (d && d.data ? { data: d.data instanceof Float32Array ? d.data : new Float32Array(d.data), w: d.w, h: d.h } : null);
/** 依深度分層匹配 for one frame (in place, right after the grade): the depth scale is smoothed over a video's frames */
function layersFrame(out, w, h, lm, depth, seg, temporal) {
  if (!lm || !lm.on || !(((lm.amt > 0) && lm.fit) || lm.bgSat)) return null;
  const raw = rawDepth(depth);
  if (!raw) return null;
  let range = depthRange(raw);
  const prev = temporal && temporal.lm;
  if (prev) range = [0.8 * prev[0] + 0.2 * range[0], 0.8 * prev[1] + 0.2 * range[1]];
  if (temporal) temporal.lm = range;
  applyLayers(out, w, h, normaliseDepth(raw, range), segGrid(seg), lm.fit, Math.min(1.5, lm.amt || 0), lm.bgSat || 0);
  return true;
}
/**
 * 同類別匹配 for one frame (in place, after 依深度分層匹配): sky / plants / rest of THIS frame's source picture (classes.js,
 * with its depth and person mask), each moved by its class's fit. In a video the class masks are smoothed over the frames
 * (half the previous frame's), so a boundary does not flicker. src: the frame before grading (the classes are read from
 * it, as when fitting).
 */
function classFrame(out, src, w, h, cm, depth, seg, temporal) {
  if (!cm || !cm.on || !(cm.amt > 0) || !cm.fit) return null;
  const cg = classGrid(src, w, h, segGrid(seg), rawDepth(depth)), prev = temporal && temporal.cls;
  if (prev && prev.gw === cg.gw && prev.gh === cg.gh) for (const k of ['sky', 'plants', 'rest']) for (let q = 0; q < cg[k].length; q++) cg[k][q] = 0.5 * cg[k][q] + 0.5 * prev[k][q];
  if (temporal) temporal.cls = cg;
  applyBy(out, w, h, classSampler(cg), CLASSES, cm.fit, Math.min(1.5, cm.amt), 0, { keepVivid: true });
  return true;
}
/**
 * 對焦（景深） for one frame (in place, after the background blur, before the effects: a lens effect). depth: the AI depth
 * grid of this frame {data, w, h}; temporal (a video job): the depth scale and the focus depth are smoothed over the
 * frames, so the focus does not pump when the depth model's estimate of one frame wavers.
 */
function dofFrame(out, w, h, dof, depth, seg, temporal, frame = 0) {
  const plan = dofPlan(dof);
  if (plan && plan.mode === 'tilt') { // 移軸: a band across the frame, no depth model
    const r = applyDof(out, w, h, tiltDepth(plan, w, h), 0.5, dofScale(plan, w, h), { glow: plan.glow, range: plan.range, count: plan.count, blades: plan.blades }, null, { grain: plan.grain, frame, refine: false });
    return { focus: 0.5, maxRadius: +r.maxRadius.toFixed(1), tilt: true };
  }
  if (!plan || !depth || !depth.data) return null;
  const raw = { data: depth.data instanceof Float32Array ? depth.data : new Float32Array(depth.data), w: depth.w, h: depth.h };
  let range = depthRange(raw);
  const prev = temporal && temporal.dof;
  if (prev) range = [0.8 * prev.range[0] + 0.2 * range[0], 0.8 * prev.range[1] + 0.2 * range[1]];
  const dn = normaliseDepth(raw, range);
  const mh = seg && seg.person ? seg.person.length / MASK_W : 0;
  // (a video: the tapped figure is followed — where it was in the previous frame is where to look for it now)
  const at = prev && prev.pt ? { x: prev.pt[0], y: prev.pt[1] } : {};
  let df = focusDepth(dn, plan, Number.isInteger(mh) && mh > 0 ? { person: seg.person, mw: MASK_W, mh } : null, at);
  if (prev) df = 0.7 * prev.df + 0.3 * df;
  if (temporal) temporal.dof = { range, df, pt: at.fig ? [at.fig.cx, at.fig.cy] : prev && prev.pt };
  const r = applyDof(out, w, h, dn, df, dofScale(plan, w, h), { glow: plan.glow, range: plan.range, count: plan.count, blades: plan.blades }, plan.person ? null : { x: plan.x, y: plan.y, area: plan.area }, { grain: plan.grain, frame });
  return { focus: +df.toFixed(3), maxRadius: +r.maxRadius.toFixed(1) };
}
// ---- the effects after the grade (朦朧 / 柔光 / 暗角, 膠片 柔化 / 光暈 / 顆粒) on the graphics card (engine/gpufx.js),
// decided as the grade is: measured once on the first frame with effects (both run, the same picture within rounding
// and faster), else the processor; any GPU failure moves this frame and the next ones to the processor.
let gfx = null;
const fxInfo = { mode: null, renderer: '', cpuMs: null, gpuMs: null, maxDiff: null, why: '' };
function effectsFrame(out, w, h, fx, hazeMap, frame) {
  const cpu = (img) => { applyFringe(img, w, h, fx); applyEffects(img, w, h, fx, hazeMap); applyFilm(img, w, h, fx, frame); return img; }; // (色散 first: a lens effect)
  if (!effectsPlan(fx, !!hazeMap) && !hasFilm(fx) && !fringePlan(fx)) return out; // (every effect off: nothing to do, nothing to measure on)
  if (gpuForce === 'off') { fxInfo.mode = 'cpu'; fxInfo.why = '已設定使用處理器'; return cpu(out); }
  if (fxInfo.mode === 'cpu' && gpuForce !== 'on') return cpu(out);
  if (!gfx) {
    try { gfx = gpuEffects(); } catch (err) { fxInfo.why = err.message; }
    if (!gfx) { fxInfo.mode = 'cpu'; fxInfo.why = fxInfo.why || '不支援 WebGL2 浮點運算'; return cpu(out); }
    fxInfo.renderer = gfx.info.renderer;
  }
  try {
    if (fxInfo.mode === null && gpuForce !== 'on') {
      const src = out.slice();
      cpu(src.slice()); gfx.apply(src.slice(), w, h, fx, hazeMap, frame); // (warm-up)
      let t = performance.now(); const a = cpu(src.slice()); fxInfo.cpuMs = performance.now() - t;
      t = performance.now(); const b = gfx.apply(src.slice(), w, h, fx, hazeMap, frame); fxInfo.gpuMs = performance.now() - t;
      let mx = 0; for (let i = 0; i < a.length; i++) { if ((i & 3) === 3) continue; const d = Math.abs(a[i] - b[i]); if (d > mx) mx = d; }
      fxInfo.maxDiff = mx;
      fxInfo.mode = mx <= 3 && fxInfo.gpuMs * 1.2 < fxInfo.cpuMs ? 'gpu' : 'cpu';
      if (fxInfo.mode === 'cpu') fxInfo.why = mx > 3 ? `顯示卡結果不同（差異 ${mx}）` : '顯示卡沒有比處理器快';
      out.set(a); return out;
    }
    gfx.apply(out, w, h, fx, hazeMap, frame);
    if (fxInfo.mode !== 'gpu') fxInfo.mode = 'gpu';
    return out;
  } catch (err) {
    fxInfo.mode = 'cpu'; fxInfo.why = err.message;
    return cpu(out);
  }
}
import { apply8mm, s8Plan } from './engine/s8.js';
import { featherCells, combineSelection, lumaSmall, pyramid, estimateMotion, compose, warpLayer, applyBlur, IDENTITY } from './engine/blur.js';
import { feather, guidedFilter, resize } from './engine/masks.js';
import { fitPairLUT } from './engine/pairfit.js';
import { LOCAL_REGIONS, sanitizePrim, neutralPrim } from './engine/primary.js';
import { extractGradient } from './engine/gradmap.js';
import { fitLocal, layerPrim } from './engine/local.js';

let model = null;
let refGrad = null, fitStore = null; // fitStore: the analysed source / reference samples (跟隨參考圖程度 re-solves on them)
const followCache = new Map();
function followed(prim, s) { // 跟隨參考圖程度: the candidate moved towards the reference's full tone and cast (cached)
  const key = JSON.stringify(prim) + '|' + s;
  if (!followCache.has(key)) { if (followCache.size > 12) followCache.delete(followCache.keys().next().value); followCache.set(key, withFollow(fitStore.src, fitStore.ref, prim, s, fitStore.refAll)); }
  return followCache.get(key);
} // 漸層映射: the reference's colour at each lightness (set when the grade is fitted)
const pairs = new Map();       // pairId -> LUT distilled from an AI-graded frame (look.source === 'ai'); a few candidates
const luts = new Map();      // key: look settings + preserve flag -> LUT (bounded cache)
const jobs = new Map();      // jobId -> {intent, regions, hash, look, temporal}
const blurSels = new Map();  // selection id -> {layer: {data, w, h} | null, anchor: luma pyramid of the frame it was painted on}

// the preview's kept stages (see 'render'): one entry, keyed by the frame, the intent and the look without its 對焦 and
// effect settings (those are applied after)
const PVC = { base: {}, dofSrc: null }; // base: one entry per quality (draft / full), each keyed as below
function previewKeys(m, look, draft) {
  const base = look ? { ...look } : null;
  if (base) { delete base.dof; for (const k of FX_KEYS) delete base[k]; delete base.blur; }
  return { base: `${m.cacheKey}|${m.w}x${m.h}|${draft ? 1 : 0}|${JSON.stringify(m.intent || null)}|${JSON.stringify(base)}` };
}
const fxOf = (look) => (look && FX_KEYS.some((k) => look[k] !== undefined) ? Object.fromEntries(FX_KEYS.map((k) => [k, look[k]])) : null);

// the main LUT carries the background's local adjustment; persons get their own layers (layersFor)
const basePrim = (prim) => (prim && prim.local ? { ...prim, local: null, post: scaled(prim, 'background') } : prim);
const scaled = (prim, r) => { const q = prim.local && prim.local[r], k = prim.localAmt ?? 1; return q ? { L: q.L * k, a: q.a * k, b: q.b * k, sat: q.sat * k } : null; };
/**
 * LUT for a look (cached). The grid (and its shaper) follows the look WITHOUT any region adjustment, so the
 * main LUT and every region layer share it. forExport: 65³ uniform grid, for the .cube file (no shaper:
 * every grading application reads a plain 3D table), without the region (local) adjustments.
 */
const DRAFT_N = 17; // interactive preview while a control is being dragged: 17³ bakes ≈ 12× faster than 41³ + shaper
// base-grade memo shared by the main LUT and the region layers of one look (they evaluate the same base grade at
// the same grid nodes); keyed by the canonical base parameters, the last two kept
const baseMemos = new Map(); // the current base grade and the previous one
const memoFor = (base) => {
  const key = JSON.stringify(sanitizePrim({ ...base, local: null, post: null, keep: 0 }));
  if (!baseMemos.has(key)) { if (baseMemos.size > 1) baseMemos.delete(baseMemos.keys().next().value); baseMemos.set(key, new Map()); }
  return baseMemos.get(key);
};
// 設定檔 (.preset): baked LUTs loaded from a file — the main grade and its region layers (skin, hair / clothes) — by id
const presets = new Map();
const PRESET_N = 33;
function lutFor(intent, look, { forExport = false, draft = false, preset = false } = {}) {
  const full = { ...(look || {}), preserveLuminance: intent ? intent.mode === 'preserve' : false };
  // 漸層映射: the reference's gradient, at the look's strength, as the last colour step of the pro stage (inside the
  // region layers too, so protected skin does not receive it)
  if (full.gradMap > 0 && refGrad && full.source === 'reference') full.prim = { ...(full.prim || neutralPrim()), gmap: { ...refGrad, amt: Math.min(1, full.gradMap) } };
  delete full.gradMap;
  if (full.follow > 0 && full.prim && full.source === 'reference' && fitStore) full.prim = followed(full.prim, Math.min(1, full.follow));
  if (full.prim) full.prim = forExport ? { ...full.prim, local: null, post: null } : basePrim(full.prim); // the .cube is the global grade only
  for (const k of FX_KEYS) delete full[k]; // spatial effects are not part of the LUT: changing them needs no re-bake
  delete full.blur; delete full.dof; delete full.layerMatch; delete full.classMatch; delete full.personEv; delete full.bgEv; delete full.skinFollow; delete full.skinSat; delete full.skinWarm; delete full.skinHue; // applied outside the main LUT
  const pair = full.source === 'ai' ? pairs.get(full.pairId) : full.source === 'preset' ? presets.get(full.presetId) : null, m = full.source === 'mood' ? null : pair ? { ...model, pair } : model;
  if (preset) return bakeLUT(m, full, PRESET_N); // (saving a 設定檔: a plain grid, not cached)
  const key = JSON.stringify(full) + (forExport ? '|export' : draft ? '|draft' : '');
  if (!luts.has(key)) {
    if (luts.size > 24) luts.delete(luts.keys().next().value);
    const gridLook = full.prim ? { ...full, prim: sanitizePrim({ ...full.prim, post: null, keep: 0, local: null }) } : full;
    // (a 設定檔's region layers must share the main LUT's grid: a plain grid for all of them, no shaper)
    luts.set(key, forExport ? bakeLUT(m, full, 65) : draft ? bakeLUT(m, full, DRAFT_N, { memo: memoFor }) : full.source === 'preset' ? bakeLUT(m, full, LUT_SIZE, { memo: memoFor }) : bakeLook(m, full, { shaperLook: gridLook, memo: memoFor }));
  }
  return luts.get(key);
}

const aiRegion = (kind, mh) => ({ id: `__${kind}`, kind, enabled: true, status: 'confirmed', edits: { w: MASK_W, h: mh, add: null, erase: null } });
/**
 * 人物亮度 / 背景亮度: exposure (stops) on the AI person and background masks, added to the lighting intent's
 * field (same grid). Follows people from frame to frame like the other AI regions. Returns ev unchanged when
 * both are 0 or the frame has no segmentation.
 */
/**
 * 背景霧更濃: the person's mask when the haze is to thin on the person; else null. The AI mask as it is, smoothed over
 * frames and lightly blurred — haze is soft, so the edge-snapped region mask (≈ 38 ms a frame: lightness grid + guided
 * filter) is not needed here (≈ 1 ms).
 */
function hazePerson(look, seg, temporal) {
  if (!look || !(look.haze > 0) || !(look.hazeDepth > 0 || look.hazeWhere === 1 || look.hazeWhere === 2) || !seg || !seg.person) return null;
  const mh = seg.person.length / MASK_W;
  if (!Number.isInteger(mh)) return null;
  let m = Float32Array.from(seg.person);
  if (temporal) { const prev = temporal.prev && temporal.prev['__haze-person']; if (prev && prev.length === m.length) for (let i = 0; i < m.length; i++) m[i] = 0.5 * prev[i] + 0.5 * m[i]; if (temporal.prev) temporal.prev['__haze-person'] = m; }
  m = feather(m, MASK_W, mh, 0.006 * MASK_W);
  return { data: m, w: MASK_W, h: mh };
}
function subjectEv(ev, look, src, w, h, seg, temporal) {
  const pe = (look && look.personEv) || 0, be = (look && look.bgEv) || 0;
  if ((!pe && !be) || !seg || !seg.person || !seg.background) return ev;
  const mh = seg.person.length / MASK_W;
  if (!Number.isInteger(mh) || (ev && (ev.w !== MASK_W || ev.h !== mh))) return ev;
  const regs = [{ ...aiRegion('ai-person', mh), id: '__subject-person', ev: pe }, { ...aiRegion('ai-background', mh), id: '__subject-background', ev: be }];
  const masks = regionMasks(regs, { seg, L: lightnessGrid(src, w, h, MASK_W, mh) }, MASK_W, mh, 0.01, temporal);
  const add = evField(regs, masks, MASK_W, mh, 2);
  if (ev) for (let i = 0; i < add.data.length; i++) add.data[i] = Math.max(-3, Math.min(3, add.data[i] + ev.data[i]));
  return add;
}
/**
 * Region layers for this frame: skin protection and the automatic local grade. Each AI region (skin, hair,
 * clothes) gets its own LUT — the grade with that region's adjustment — and its temporally smoothed mask;
 * the background's adjustment lives in the main LUT. Returns [] when nothing is local.
 */
/** the look a region layer is baked with (skin protection, 膚色 settings, local grade) — shared by layersFor and the 設定檔 */
function regionLook(look, r) {
  const skinSat = (look && look.skinSat) || 0, skinWarm = (look && look.skinWarm) || 0, skinHue = (look && look.skinHue) || 0, skinOwn = !!(skinSat || skinWarm || skinHue);
  const prim = (look && look.prim) || neutralPrim(), local = !!prim.local && (prim.localAmt ?? 1) > 0;
  const q = local ? scaled(prim, r) : null;
  const post = r !== 'skin' || !skinOwn ? q : { ...(q || { L: 0, a: 0, b: 0, sat: 0 }), sat: ((q && q.sat) || 0) + 0.6 * skinSat, warm: skinWarm, hue: skinHue };
  return { ...look, prim: { ...layerPrim(prim, r), skinFollow: r === 'skin' ? look.skinFollow || 0 : 0, post } };
}
/** which region layers a look has: [] | ['skin'] | ['skin', 'hair'] (hair = hair and clothes) */
function regionsOf(look) {
  const skinOwn = !!(look && (look.skinSat || look.skinWarm || look.skinHue)), prim = (look && look.prim) || (skinOwn ? neutralPrim() : null);
  if (!prim) return [];
  const local = !!prim.local && (prim.localAmt ?? 1) > 0;
  return local ? ['skin', 'hair'] : prim.skin || skinOwn ? ['skin'] : [];
}
function layersFor(intent, look, src, w, h, seg, temporal, draft = false) {
  if (look && look.source === 'preset') { // 設定檔: its own baked region layers on this video's AI masks
    const regs0 = (look.presetLayers || []).filter((r) => presets.has(`${look.presetId}:${r}`));
    if (!regs0.length || !seg) return [];
    const mh = Math.round(MASK_W * h / w);
    if (!seg.skin || seg.skin.length !== MASK_W * mh) return [];
    const regions = regs0.includes('hair') && seg.hair ? ['skin', 'hair', 'clothes'] : ['skin'];
    const masks = regionMasks(regions.map((r) => aiRegion(`ai-${r}`, mh)), { seg, L: lightnessGrid(src, w, h, MASK_W, mh) }, MASK_W, mh, 0.006, temporal);
    const lay = (r, data) => ({ lut: lutFor(intent, { ...look, presetId: `${look.presetId}:${r}` }, { draft }), mask: { data, w: MASK_W, h: mh }, k: 1 });
    const out = regs0.includes('skin') ? [lay('skin', masks['__ai-skin'])] : [];
    if (regions.length > 1 && regs0.includes('hair')) { const hm = masks['__ai-hair'], cm = masks['__ai-clothes'], mm = new Float32Array(hm.length); for (let i = 0; i < mm.length; i++) mm[i] = Math.min(1, hm[i] + cm[i]); out.push(lay('hair', mm)); }
    return out;
  }
  const skinSat = (look && look.skinSat) || 0; // 膚色飽和度 (−1..1): only the AI skin mask, ×2^(0.6·v) chroma
  const skinWarm = (look && look.skinWarm) || 0, skinHue = (look && look.skinHue) || 0; // 膚色冷暖 / 膚色色調 (−1..1), skin mask only
  const skinOwn = !!(skinSat || skinWarm || skinHue);
  const prim = (look && look.prim) || (skinOwn ? neutralPrim() : null);
  if (!prim || !seg) return [];
  const local = !!prim.local && (prim.localAmt ?? 1) > 0;
  if (!local && !prim.skin && !skinOwn) return [];
  const mh = Math.round(MASK_W * h / w);
  if (!seg.skin || seg.skin.length !== MASK_W * mh) return [];
  const regions = local && seg.hair ? ['skin', 'hair', 'clothes'] : ['skin'];
  const regs = regions.map((r) => aiRegion(`ai-${r}`, mh));
  const masks = regionMasks(regs, { seg, L: lightnessGrid(src, w, h, MASK_W, mh) }, MASK_W, mh, 0.006, temporal);
  const postOf = (r) => { // the region's own adjustment, plus 膚色飽和度 on the skin layer
    const q = local ? scaled(prim, r) : null;
    if (r !== 'skin' || !skinOwn) return q;
    const b = q || { L: 0, a: 0, b: 0, sat: 0 };
    return { ...b, sat: (b.sat || 0) + 0.6 * skinSat, warm: skinWarm, hue: skinHue };
  };
  const layer = (r, data) => ({ lut: lutFor(intent, { ...look, prim: { ...layerPrim(prim, r), skinFollow: r === 'skin' ? look.skinFollow || 0 : 0, post: postOf(r) } }, { draft }), mask: { data, w: MASK_W, h: mh }, k: 1 });
  const out = [layer('skin', masks['__ai-skin'])];
  if (regions.length > 1) { // hair and clothes share one layer (same adjustment): one LUT, one lookup per pixel
    const hm = masks['__ai-hair'], cm = masks['__ai-clothes'], m = new Float32Array(hm.length);
    for (let i = 0; i < m.length; i++) m[i] = Math.min(1, hm[i] + cm[i]);
    out.push(layer('hair', m));
  }
  return out;
}

/**
 * Background blur for one frame (in place on the graded RGBA `out`). The painted part of the selection follows the
 * camera: the frame is registered to the anchor (the frame it was painted on), starting from the previous frame's
 * motion; if that fails (e.g. the anchor's content left the picture) the motion is chained through the previous
 * frame. track: per-job state {prevPyr, prevP} or null (one-off render: registered from scratch).
 */
function blurFrame(out, src, w, h, blur, seg, track, noTrack) {
  if (!blur || !blur.on || !(blur.amount > 0)) return null;
  const sel = blur.selId ? blurSels.get(blur.selId) : null, layer = sel && sel.layer;
  if (!layer && !blur.ai) return null;
  const mw = MASK_W, mh = Math.round(MASK_W * h / w);
  let bg = null;
  if (blur.ai && seg && seg.background && seg.background.length === mw * mh) { // AI background, snapped to the frame's edges
    bg = guidedFilter(Float32Array.from(seg.background), lightnessGrid(src, w, h, mw, mh), mw, mh);
    for (let i = 0; i < bg.length; i++) { const t = Math.min(1, Math.max(0, (bg[i] - 0.2) / 0.6)); bg[i] = t * t * (3 - 2 * t); }
  }
  let lay = null, info = { tracked: false };
  if (layer) {
    lay = layer.w === mw && layer.h === mh ? layer.data : resize(layer.data, layer.w, layer.h, mw, mh);
    if (!noTrack && sel.anchor) {
      const cur = pyramid(lumaSmall(src, w, h));
      let r = estimateMotion(sel.anchor, cur, track && track.prevP ? track.prevP : null);
      if (!r.ok && track && track.prevPyr) { // chain through the previous frame
        const step = estimateMotion(track.prevPyr, cur, IDENTITY);
        if (step.ok) r = { ...step, p: compose(track.prevP, step.p), ok: true, chained: true };
      }
      const p = r.ok ? r.p : track && track.prevP ? track.prevP : IDENTITY; // lost: keep the last known placement
      if (track) { track.prevPyr = cur; track.prevP = p; }
      lay = warpLayer(lay, mw, mh, p);
      info = { tracked: true, ok: r.ok, chained: !!r.chained, err: r.err, p };
    }
  }
  if (!bg && blur.ai && !lay) return null;
  const m = feather(combineSelection(lay, bg, { ai: blur.ai, invert: blur.invert }, mw * mh), mw, mh, featherCells(blur.feather));
  applyBlur(out, w, h, { data: m, w: mw, h: mh }, blur);
  return info;
}

function lookHash(look) {
  const s = JSON.stringify(look || {});
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, '0');
}

/**
 * the representative frame graded exactly as the preview grades it (lighting-intent masks, skin protection and local
 * layers, the LUT) — for fitting what comes after the grade (分層匹配, 同類別匹配): fitted on the LUT alone, the fit missed
 * the region layers and the bedroom's background came out brighter, not closer (|ΔL| 1.9 → 3.2).
 */
function gradedLike(src, w, h, seg, intentJson, look) {
  const j = { ...prepare(intentJson), look: look || null, temporal: null };
  let ev = null;
  if (j.regions.length) {
    const mh = j.intent.maskH, mw = MASK_W;
    ev = evField(j.regions, regionMasks(j.regions, { seg: seg || null, L: lightnessGrid(src, w, h, mw, mh) }, mw, mh, j.intent.feather, null), mw, mh);
  }
  ev = subjectEv(ev, j.look, src, w, h, seg, null);
  const layers = layersFor(j.intent, j.look, src, w, h, seg, null);
  return gradeFrame(src, w, h, lutFor(j.intent, j.look), ev, layers);
}
function prepare(intentJson) {
  const intent = intentJson ? deserializeIntent(intentJson) : null;
  return { intent, regions: intent ? effectiveRegions(intent) : [], hash: intent ? hashIntent(intent) : null };
}

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'fit') {
      const t = performance.now();
      model = fitGrade(m.frames, m.reference);
      luts.clear();
      // pro-stage candidates (推斷風格 / 自然 / 忠實 / 濃烈) from the same keyframes and the reference's central 70%
      const unscale = (a) => { const o = new Float64Array(a.length); for (let i = 0; i < a.length; i++) o[i] = i % 3 ? a[i] / 2 : a[i]; return o; };
      const parts = m.frames.map((f, i) => sampleOklab(f.data, f.width, f.height, 2000, { seed: 21 + i }));
      const srcLab = new Float64Array(parts.reduce((n, q) => n + q.length, 0));
      let off = 0; for (const q of parts) { srcLab.set(q, off); off += q.length; }
      const refLab = sampleOklab(m.reference.data, m.reference.width, m.reference.height, 8000, { centre: 0.7, seed: 7 });
      refGrad = extractGradient(unscale(refLab)); fitStore = { src: unscale(srcLab), ref: unscale(refLab), refAll: unscale(sampleOklab(m.reference.data, m.reference.width, m.reference.height, 8000, { seed: 11 })) }; // refAll: the whole reference (跟隨參考圖's tone, light and saturation; the centre-weighted samples over-read a bright centre) followCache.clear();
      const t2 = performance.now();
      const f0 = m.frames[Math.floor(m.frames.length / 2)], k = Math.min(1, 320 / f0.width); // texture-guard thumbnail
      const tw = Math.max(16, Math.round(f0.width * k)), th = Math.max(16, Math.round(f0.height * k)), td = new Uint8ClampedArray(tw * th * 4);
      for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
        const s = (Math.min(f0.height - 1, Math.floor(y / k)) * f0.width + Math.min(f0.width - 1, Math.floor(x / k))) * 4, o = (y * tw + x) * 4;
        td[o] = f0.data[s]; td[o + 1] = f0.data[s + 1]; td[o + 2] = f0.data[s + 2]; td[o + 3] = 255;
      }
      const candidates = fitCandidates(unscale(srcLab), unscale(refLab), { thumb: { data: td, width: tw, height: th }, v2: !!m.v2, v3: !!m.v3, white: !!m.white, balance: !!m.balance })
        .map((c) => ({ mode: c.report.mode, label: c.report.label, prim: c.prim, residual: c.report.residual, norm: c.report.norm }));
      self.postMessage({ type: 'fitted', id: m.id, ms: performance.now() - t, autofitMs: performance.now() - t2, src: model.src, ref: model.ref, palette: model.palette, candidates, refGrad, skinFollow: autoSkinFollow(unscale(refLab)) });
    } else if (m.type === 'blur-selection') { // the painted selection and the frame it was painted on (tracking anchor)
      if (blurSels.size > 6) blurSels.delete(blurSels.keys().next().value);
      blurSels.set(m.selId, { layer: m.layer ? { data: new Float32Array(m.layer), w: m.w, h: m.h } : null, anchor: m.anchor ? pyramid({ w: m.anchor.w, h: m.anchor.h, data: new Float32Array(m.anchor.data) }) : null });
      self.postMessage({ type: 'blur-selection-set', id: m.id });
    } else if (m.type === 'bake') { // the look as a LUT (for .cube export); spatial effects are not part of it
      const intent = m.intent ? deserializeIntent(m.intent) : null, lut = lutFor(intent, m.look, { forExport: true });
      const data = lut.data.slice();
      self.postMessage({ type: 'baked', id: m.id, size: lut.size, data: data.buffer }, [data.buffer]);
    } else if (m.type === 'gpu-mode') { // tests: force the grade onto the graphics card ('on') or the processor ('off'); null = measure
      if (m.mode === 'lose') { if (gpu) gpu.lost = true; if (gfx) gfx.lost = true; gpuForce = null; gradeInfo.mode = 'gpu'; fxInfo.mode = 'gpu'; } // (tests: the browser took the GPU context back)
      else { gpuForce = m.mode || null; if (!gpuForce) { gradeInfo.mode = null; fxInfo.mode = null; } }
      self.postMessage({ type: 'gpu-mode-set', id: m.id });
    } else if (m.type === 'gpu-info') {
      self.postMessage({ type: 'gpu-info', id: m.id, info: { ...gradeInfo, fx: { ...fxInfo } } });
    } else if (m.type === 'gpu-bench') { // 顯示卡測試: the current grade on this frame, processor vs graphics card, 720p and 4K
      const intent = m.intent ? deserializeIntent(m.intent) : null, lut = lutFor(intent, m.look);
      let g = null, why = '';
      try { g = gpuRenderer(); if (!g) why = '這個瀏覽器不支援 WebGL2（或在背景執行緒中不可用）'; } catch (err) { why = err.message; }
      const src = new Uint8ClampedArray(m.data), res = { renderer: g ? g.info.renderer : '', why, sizes: [] };
      const time = (fn, n) => { fn(); const t = performance.now(); for (let i = 0; i < n; i++) fn(); return (performance.now() - t) / n; };
      const at = (W, H) => { // the frame at W×H (scaled with the browser's canvas)
        if (W === m.w && H === m.h) return src;
        const a = new OffscreenCanvas(m.w, m.h); a.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(src), m.w, m.h), 0, 0);
        const c = new OffscreenCanvas(W, H), x = c.getContext('2d'); x.drawImage(a, 0, 0, W, H); return x.getImageData(0, 0, W, H).data;
      };
      for (const [W, H] of [[m.w, m.h], [3840, Math.round(3840 * m.h / m.w)]]) {
        const s = at(W, H), r = { w: W, h: H, cpu: time(() => renderFrame(s, W, H, lut, null), W > 2000 ? 1 : 3) };
        if (g) {
          try {
            r.gpu = time(() => g.render(s, W, H, lut, null), W > 2000 ? 2 : 5);
            const a = renderFrame(s, W, H, lut, null), b2 = g.render(s, W, H, lut, null); let mx = 0, sum = 0;
            for (let i = 0; i < a.length; i++) { if ((i & 3) === 3) continue; const d = Math.abs(a[i] - b2[i]); if (d > mx) mx = d; sum += d; }
            r.maxDiff = mx; r.meanDiff = sum / (a.length * 0.75);
          } catch (err) { r.error = err.message; }
        }
        // the effects of the current look (朦朧, 柔光, 暗角, 膠片), processor vs graphics card, on the graded frame
        const fx = fxOf(m.look);
        if (fx && (effectsPlan(fx, false) || hasFilm(fx) || fringePlan(fx))) {
          const graded = renderFrame(s, W, H, lut, null), cpuFx = () => { const o = graded.slice(); applyFringe(o, W, H, fx); applyEffects(o, W, H, fx); applyFilm(o, W, H, fx, 0); return o; };
          r.fxCpu = time(cpuFx, W > 2000 ? 1 : 3);
          let gx = null; try { gx = gpuEffects(); } catch { /* (none) */ }
          if (gx) {
            try {
              r.fxGpu = time(() => gx.apply(graded.slice(), W, H, fx, null, 0), W > 2000 ? 2 : 5);
              const a = cpuFx(), b2 = gx.apply(graded.slice(), W, H, fx, null, 0); let mx = 0;
              for (let i = 0; i < a.length; i++) { if ((i & 3) === 3) continue; const d = Math.abs(a[i] - b2[i]); if (d > mx) mx = d; }
              r.fxMaxDiff = mx;
            } catch (err) { r.fxError = err.message; }
          }
        }
        res.sizes.push(r);
      }
      self.postMessage({ type: 'gpu-benched', id: m.id, res });
    } else if (m.type === 'fit-layers') { // 依深度分層匹配: the representative frame graded with the current look, then its layers vs the reference's
      const t = performance.now(), src = new Uint8ClampedArray(m.src.data), graded = gradedLike(src, m.src.w, m.src.h, m.src.seg, m.intent, m.look);
      const dS = rawDepth(m.src.depth), dR = rawDepth(m.ref.depth);
      const S = layerStats(graded, m.src.w, m.src.h, normaliseDepth(dS, depthRange(dS)), segGrid(m.src.seg));
      const R = layerStats(new Uint8ClampedArray(m.ref.data), m.ref.w, m.ref.h, normaliseDepth(dR, depthRange(dR)), segGrid(m.ref.seg));
      self.postMessage({ type: 'layers-fitted', id: m.id, fit: fitLayers(S, R), src: S, ref: R, ms: performance.now() - t });
    } else if (m.type === 'fit-classes') { // 同類別匹配: the representative frame graded (and layer-matched) with the current look, then sky / plants / rest vs the reference's
      const t = performance.now(), src = new Uint8ClampedArray(m.src.data), graded = gradedLike(src, m.src.w, m.src.h, m.src.seg, m.intent, m.look);
      if (m.look) layersFrame(graded, m.src.w, m.src.h, m.look.layerMatch, m.src.depth, m.src.seg, null);
      const cS = classGrid(src, m.src.w, m.src.h, segGrid(m.src.seg), rawDepth(m.src.depth));
      const refPx = new Uint8ClampedArray(m.ref.data), cR = classGrid(refPx, m.ref.w, m.ref.h, segGrid(m.ref.seg), rawDepth(m.ref.depth));
      const S = statsBy(graded, m.src.w, m.src.h, classSampler(cS), CLASSES), R = statsBy(refPx, m.ref.w, m.ref.h, classSampler(cR), CLASSES);
      self.postMessage({ type: 'classes-fitted', id: m.id, fit: fitBy(S, R, CLASSES, 0.04), src: S, ref: R, shares: { src: classShares(cS), ref: classShares(cR) }, ms: performance.now() - t });
    } else if (m.type === 'bake-preset') { // 設定檔: the current grade as plain-grid LUTs — the main one and each region layer
      const out = { size: PRESET_N, main: lutFor(m.intent ? deserializeIntent(m.intent) : null, m.look, { preset: true }).data, layers: {} };
      if (m.look && m.look.source === 'preset') { for (const r of m.look.presetLayers || []) if (presets.has(`${m.look.presetId}:${r}`)) out.layers[r] = lutFor(m.intent ? deserializeIntent(m.intent) : null, { ...m.look, presetId: `${m.look.presetId}:${r}` }, { preset: true }).data; } // (a loaded 設定檔, saved again with changes)
      else for (const r of regionsOf(m.look)) out.layers[r] = lutFor(m.intent ? deserializeIntent(m.intent) : null, regionLook(m.look, r), { preset: true }).data;
      const bufs = [out.main.buffer, ...Object.values(out.layers).map((d) => d.buffer)];
      self.postMessage({ type: 'preset-baked', id: m.id, ...out }, bufs);
    } else if (m.type === 'set-preset') { // 設定檔 loaded: its LUTs by id (main, and `${id}:skin` / `${id}:hair`)
      const lut = (d) => ({ size: m.size, data: new Float32Array(d) });
      presets.set(m.presetId, lut(m.main));
      for (const [r, d] of Object.entries(m.layers || {})) presets.set(`${m.presetId}:${r}`, lut(d));
      for (const k of [...luts.keys()]) if (k.includes(`"presetId":"${m.presetId}`)) luts.delete(k);
      self.postMessage({ type: 'preset-set', id: m.id });
    } else if (m.type === 'fit-local') { // per-region adjustments for each candidate (rep frame vs reference)
      const t = performance.now();
      const src = { rgba: new Uint8ClampedArray(m.src.data), w: m.src.w, h: m.src.h, seg: m.src.seg };
      const ref = { rgba: new Uint8ClampedArray(m.ref.data), w: m.ref.w, h: m.ref.h, seg: m.ref.seg };
      const results = m.cands.map((c) => { const r = fitLocal(c.prim, src, ref, c.mode); return { mode: c.mode, local: r.local, report: r.report }; });
      self.postMessage({ type: 'local-fitted', id: m.id, ms: performance.now() - t, results });
    } else if (m.type === 'fit-pair') {
      const t = performance.now();
      const r = fitPairLUT(new Uint8ClampedArray(m.src), new Uint8ClampedArray(m.ai), m.w, m.h);
      const accepted = r.shift.score >= 0.6; // a different composition must not replace a working LUT
      if (accepted) {
        pairs.set(m.pairId, r.lut);
        while (pairs.size > 6) pairs.delete(pairs.keys().next().value);
      }
      self.postMessage({ type: 'pair-fitted', id: m.id, ms: performance.now() - t, accepted, shift: r.shift, meanAbs: r.meanAbs, outlierShare: r.outlierShare });
    } else if (m.type === 'clear-pair') {
      pairs.clear();
      for (const k of [...luts.keys()]) if (k.includes('"source":"ai"')) luts.delete(k);
      self.postMessage({ type: 'pair-cleared', id: m.id });
    } else if (m.type === 'start-job') {
      jobs.set(m.jobId, { ...prepare(m.intent), look: m.look || null, temporal: { prev: {} }, track: {}, noTrack: !!m.noTrack });
      const j = jobs.get(m.jobId);
      self.postMessage({ type: 'job-started', jobId: m.jobId, intentHash: j.hash, lookHash: lookHash(j.look), regions: j.regions.map((r) => ({ id: r.id, kind: r.kind, ev: r.ev })) });
    } else if (m.type === 'end-job') {
      jobs.delete(m.jobId);
    } else if (m.type === 'render') {
      const lk = m.jobId ? jobs.get(m.jobId)?.look : m.look;
      if (!model && m.grade && !(lk && (lk.source === 'mood' || lk.source === 'preset'))) throw new Error('grade model not fitted yet'); // a mood or a 設定檔 needs no reference
      if (m.grade && lk && lk.source === 'preset' && !presets.has(lk.presetId)) throw new Error('設定檔的調色表不在處理引擎中，請重新載入設定檔');
      if (m.grade && lk && lk.source === 'ai' && !pairs.has(lk.pairId)) throw new Error('AI 調色圖的 LUT 與目前設定不一致，請重新上傳');
      // one-off renders (dialog preview) carry their own intent; job renders reuse the job's state
      const j = m.jobId ? jobs.get(m.jobId) : { ...prepare(m.intent), look: m.look || null, temporal: null };
      if (!j) throw new Error(`unknown job ${m.jobId}`);
      const T = {}, t0 = performance.now(); let tt = t0; const lap = (k) => { const x = performance.now(); T[k] = (T[k] || 0) + x - tt; tt = x; };
      const src = new Uint8ClampedArray(m.rgba);
      // preview (one-off render of the representative frame, m.cacheKey names that frame, its masks and depth): the
      // stages before the spatial effects are kept, so moving a 對焦 / effect slider redoes only those (an exact reuse:
      // the same input gives the same graded picture). Processing never uses this.
      const draft = !!m.draft && !m.jobId; // drafts only for one-off previews: processing always uses the full LUT
      const pk = !m.jobId && m.cacheKey && m.grade ? previewKeys(m, j.look, draft) : null;
      let out = null, ev = null, layers = [];
      const kept = pk && PVC.base[draft ? 'draft' : 'full'];
      const hit = !!(kept && kept.key === pk.base);
      // quick preview with 對焦 on and a colour slider moving: 對焦 is applied to the source once (kept while only colours
      // change) and graded after — an approximation (the full-quality frame 250 ms later blurs the graded picture as
      // processing does), but the costly blur is not redone for every slider step
      const dofP = dofPlan(j.look && j.look.dof), dofFirst = !!(!hit && pk && draft && dofP && (m.depth || dofP.mode === 'tilt'));
      if (hit) { out = kept.out.slice(); ev = kept.ev; layers = kept.layers; lap('kept'); } else {
        if (j.regions.length) {
          const mh = j.intent.maskH, mw = MASK_W;
          const evidence = { seg: m.seg || null, L: lightnessGrid(src, m.w, m.h, mw, mh) };
          const masks = regionMasks(j.regions, evidence, mw, mh, j.intent.feather, j.temporal);
          ev = evField(j.regions, masks, mw, mh);
        }
        ev = subjectEv(ev, j.look, src, m.w, m.h, m.seg, j.temporal);
        lap('masks');
        // quick preview drops the region layers (skin protection, local grade) while a control moves, like an
        // editor's fast preview drops costly effects; they return with the full-quality frame
        layers = m.grade && !draft ? layersFor(j.intent, j.look, src, m.w, m.h, m.seg, j.temporal) : [];
        lap('layers');
        const lut = m.grade ? lutFor(j.intent, j.look, { draft }) : null;
        lap('lut');
        let gsrc = src;
        if (dofFirst) {
          const dk = `${m.cacheKey}|${m.w}x${m.h}|${JSON.stringify(j.look.dof)}`;
          if (!PVC.dofSrc || PVC.dofSrc.key !== dk) { const d = src.slice(); dofFrame(d, m.w, m.h, j.look.dof, m.depth, m.seg, null); PVC.dofSrc = { key: dk, out: d }; }
          gsrc = PVC.dofSrc.out; lap('dof');
        }
        out = gradeFrame(gsrc, m.w, m.h, lut, ev, layers);
        lap('grade');
        if (m.grade && j.look) layersFrame(out, m.w, m.h, j.look.layerMatch, m.depth, m.seg, m.jobId ? j.temporal : null);
        lap('layers-depth');
        if (m.grade && j.look) classFrame(out, src, m.w, m.h, j.look.classMatch, m.depth, m.seg, m.jobId ? j.temporal : null);
        lap('classes');
        if (pk && !dofFirst) PVC.base[draft ? 'draft' : 'full'] = { key: pk.base, out: out.slice(), ev, layers };
      }
      const blurInfo = m.grade && j.look ? blurFrame(out, src, m.w, m.h, j.look.blur, m.seg, m.jobId ? j.track : null, m.jobId ? j.noTrack : !!m.noTrack) : null;
      lap('blur');
      const dofInfo = m.grade && j.look && !dofFirst ? dofFrame(out, m.w, m.h, j.look.dof, m.depth, m.seg, m.jobId ? j.temporal : null, m.index || 0) : null;
      const fx = m.grade ? fxOf(j.look) : null;
      lap('dof');
      if (fx && lensPlan(fx)) { applyLensBlur(out, m.w, m.h, fx); lap('lens'); } // 鏡頭邊緣模糊 (a lens effect: before the light effects)
      // after the blur: haze and glow spread over the blurred background too; 膠片質感 last: softness, halation, then grain
      // (its pattern follows the frame number)
      if (fx) effectsFrame(out, m.w, m.h, fx, hazePerson(j.look, m.seg, j.temporal), m.index || 0);
      lap('effects');
      // 8mm 效果: on the finished picture (the camera shakes, the film fades, flickers and gathers dust), by the clip's time
      if (fx && s8Plan(fx)) { apply8mm(out, m.w, m.h, fx, Number.isFinite(m.time) ? m.time : (m.index || 0) / (m.fps || 30)); lap('8mm'); }
      // 抽格拖影: last, on the finished picture (a slow shutter / step printing records everything), over consecutive frames
      if (fx && stepPlan(fx)) {
        const st = m.jobId ? (j.temporal.step = j.temporal.step || {}) : m.stream ? playStep : null;
        if (st && stepFrame(out, m.w, m.h, fx, st, m.jobId ? m.index : m.stream.index)) lap('step');
      }
      const prim = j.look && j.look.prim;
      const localApplied = !!ev;
      self.postMessage({ type: 'rendered', id: m.id, jobId: m.jobId, index: m.index, rgba: out.buffer, w: m.w, h: m.h, intentHash: j.hash, localApplied, blur: blurInfo, dof: dofInfo, timing: T,
        skinProtected: layers.length > 0 && !!(prim && prim.skin), localGraded: layers.length > 1 }, [out.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, jobId: m.jobId, message: String(err && err.message || err) });
  }
};
