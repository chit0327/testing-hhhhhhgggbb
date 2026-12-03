// Mood presets (氛圍): ready-made looks for when there is no reference image. Each is a plain look in the same
// parameter space as the sliders (exposure … vignette, three-way colour), plus a few hue-curve moves where a
// mood needs them (teal greens, mint, olive film greens). Choosing one fills the sliders, so it can be tuned.
// OKLab hues used below: red ≈ 30°, orange ≈ 60°, yellow ≈ 100°, green ≈ 145°, cyan ≈ 195°, blue ≈ 255°,
// magenta ≈ 330° (the hue-curve anchors are primary.js HUE_ANCHORS: 30 70 100 145 195 255 300 340).
import { DEFAULT_LOOK } from './grade.js';
import { neutralPrim, HUE_ANCHORS } from './primary.js';

const ANCHOR = { red: 30, orange: 70, yellow: 100, green: 145, cyan: 195, blue: 255, purple: 300, magenta: 340 };
/** hue curves: {green: [hue shift °, saturation log2, lightness]} → a pro-stage parameter set (or null) */
function hues(spec, extra) {
  if (!spec && !extra) return null;
  const p = { ...neutralPrim(), ...(extra || {}) }; // extra: pro-stage settings of a mood (a tonal-band tint, skin protection)
  if (!spec) return p;
  for (const [name, [shift, sat, lum = 0]] of Object.entries(spec)) {
    const i = HUE_ANCHORS.indexOf(ANCHOR[name]);
    p.hueHue[i] = shift; p.hueSat[i] = sat; p.hueLum[i] = lum;
  }
  return p;
}

export const MOOD_GROUPS = ['日常、清新', '電影感', '懷舊、膠片', '時間、光線', '情緒'];

export const MOODS = [
  { id: 'jp_fresh', group: 0, name: '日系清新', desc: '明亮、低對比、暗部微提亮，帶淡淡青藍',
    look: { exposure: 0.25, contrast: -0.25, highlights: -0.2, shadows: 0.35, saturation: -0.15, temperature: -0.25, tint: -0.04, black: 0.06, shadowHue: 205, shadowAmt: 0.25, hiHue: 200, hiAmt: 0.12 },
    hue: { green: [14, -0.3], orange: [0, -0.1] } },
  { id: 'creamy', group: 0, name: '奶油暖白', desc: '整體偏暖，白色像奶油，柔和',
    look: { exposure: 0.12, contrast: -0.15, highlights: -0.4, shadows: 0.2, saturation: -0.1, temperature: 0.18, black: 0.04, white: 0.95, hiHue: 90, hiAmt: 0.28, shadowHue: 60, shadowAmt: 0.08, glow: 0.1 } },
  { id: 'clear', group: 0, name: '晴朗通透', desc: '天空更藍、綠色更鮮，對比清楚',
    look: { contrast: 0.2, highlights: -0.1, shadows: 0.1, saturation: 0.15, temperature: -0.05 },
    hue: { blue: [0, 0.3], cyan: [0, 0.2], green: [0, 0.2] } },
  // 日劇淡藍: fitted directly to the user's own grade — two of their clips (C179 people on a campus, C059 trees against
  // the sun) graded on this site after Japanese-drama references, with the originals: the sliders, the pale blue (a
  // pro-stage tonal-band tint, the 跟隨參考圖 tint: saturated blues spared) and the haze minimise the per-pixel OKLab
  // difference to their frames over 14 matched frames — ΔE×100 13.6 (original) → 2.7 (the first version of this mood:
  // 4.5). Softness matched to theirs (fine-detail energy 7.7 vs 7.4), no grain (theirs has none). Skin protected by the
  // AI skin mask (it keeps a natural skin tone)
  { id: 'jdrama_blue', group: 0, name: '日劇淡藍', desc: '明亮、空氣感，灰色和陰影帶淡淡藍色，衣服顏色保留、膚色白淨；輕微霧感和柔化，無顆粒',
    look: { exposure: 0.28, contrast: -0.36, highlights: -0.48, shadows: 0.47, saturation: -0.28, temperature: -0.01, tint: 0.07, black: 0.19, white: 0.971,
      haze: 0.12, hazeRadius: 0.5, hazeAir: [0.808, 1.016, 1.409], filmSoft: 0.2 },
    prim: { tint: { lo: [0.009, -0.053], mid: [-0.012, -0.044], hi: [-0.011, -0.036] }, skin: 0.7 } },
  // 青橙電影 (12-03 rework): the old version tinted the brights orange (white tables turned cream) and left blues blue.
  // Now two poles: cool hues (green, cyan, blue, purple) are pulled towards teal (~200°), warm ones (red, yellow) towards
  // orange (~60°) with more colour; the shadow wheel is teal, the highlight wheel only lightly warm, so whites stay clean
  // (OKLab chroma of whites 0.019 → 0.010; blues hue 226° → 204°).
  { id: 'teal_orange', group: 1, name: '青橙電影', desc: '暗部、天空、藍綠色轉青，膚色和暖色偏橙，白色保持乾淨',
    look: { contrast: 0.25, highlights: -0.15, shadows: 0.05, shadowHue: 200, shadowAmt: 0.8, midHue: 200, midAmt: 0.12, hiHue: 60, hiAmt: 0.15, vignette: 0.25 },
    hue: { red: [6, 0], orange: [-4, 0.3], yellow: [-22, -0.1], green: [45, -0.2, -0.03], cyan: [5, 0.25], blue: [-45, 0.1], purple: [-40, -0.5], magenta: [25, -0.4] } },
  { id: 'cool_city', group: 1, name: '冷調都市', desc: '低飽和、偏青灰，帶點疏離感',
    look: { contrast: 0.15, saturation: -0.35, temperature: -0.35, tint: -0.08, black: 0.03, shadowHue: 200, shadowAmt: 0.4, vignette: 0.2 } },
  { id: 'pastel', group: 1, name: '粉彩復古', desc: '粉色、薄荷綠、淡黃，柔和夢幻',
    look: { exposure: 0.1, contrast: -0.25, highlights: -0.15, saturation: -0.05, black: 0.08, white: 0.96, shadowHue: 340, shadowAmt: 0.4, midHue: 350, midAmt: 0.15, hiHue: 95, hiAmt: 0.3 },
    hue: { green: [35, -0.2], red: [-10, -0.15], blue: [-15, -0.2] } },
  { id: 'warm_film', group: 2, name: '暖調膠片', desc: '暖黃、柔和對比，暗部不死黑',
    look: { exposure: -0.05, contrast: 0.05, saturation: -0.05, temperature: 0.3, black: 0.07, white: 0.95, shadowHue: 175, shadowAmt: 0.3, hiHue: 70, hiAmt: 0.35, glow: 0.1 },
    hue: { green: [-18, -0.35], blue: [-10, -0.2] } },
  { id: 'faded', group: 2, name: '褪色懷舊', desc: '顏色變淡、黑位變灰，像舊照片',
    look: { contrast: -0.25, saturation: -0.45, temperature: 0.2, black: 0.15, white: 0.9, hiHue: 90, hiAmt: 0.25, shadowHue: 60, shadowAmt: 0.1, vignette: 0.3 } },
  { id: 'bw', group: 2, name: '黑白經典', desc: '去色，保留豐富的明暗層次',
    look: { contrast: 0.25, saturation: -1, vignette: 0.15 } },
  { id: 'golden', group: 3, name: '黃金時刻', desc: '日落前的金橙色光線，暖、溫柔',
    look: { contrast: 0.05, highlights: -0.35, saturation: 0.1, temperature: 0.5, tint: 0.06, white: 0.96, hiHue: 65, hiAmt: 0.5, shadowHue: 40, shadowAmt: 0.2, glow: 0.12 } },
  // 藍調時刻 — fitted to the user's two blue-hour references (rainy road with sodium lamps, bedroom at dusk): blue cast
  // across all tones, strongest in the bright parts (sky, walls: Oklab b −0.09 to −0.11), darker, no bright whites; a cold periwinkle blue
  // (bedroom reference, hue ~260°) rather than teal; the few warm things (lamps, a yellow mirror) stay warm. A prim tint, not full-strength wheels: those turned everything one flat blue.
  { id: 'blue_hour', group: 3, name: '藍調時刻', desc: '日落後的藍色天光：整體偏暗偏藍，亮部最藍，燈光和黃色物件保留暖色',
    look: { exposure: -0.75, contrast: -0.1, highlights: -0.45, shadows: 0.1, saturation: -0.15, temperature: -0.4, black: 0.04, white: 0.86 },
    prim: { tint: { lo: [-0.008, -0.08], mid: [-0.01, -0.105], hi: [-0.012, -0.125] }, skin: 0.4 },
    hue: { orange: [0, 1, 0.03], yellow: [-8, 1, 0.03], green: [15, -0.45, -0.05], cyan: [25, -0.2], blue: [8, 0], red: [0, -0.1] } },
  { id: 'overcast', group: 3, name: '陰天柔和', desc: '低對比、偏冷灰，安靜帶點憂鬱',
    look: { exposure: -0.15, contrast: -0.4, highlights: -0.4, saturation: -0.45, temperature: -0.25, black: 0.06, white: 0.94, shadowHue: 210, shadowAmt: 0.25, midHue: 220, midAmt: 0.1 } },
  { id: 'memory', group: 4, name: '溫暖回憶', desc: '暖色、柔光、輕微暗角，像回憶片段',
    look: { exposure: -0.1, contrast: -0.25, highlights: -0.3, saturation: -0.25, temperature: 0.45, tint: 0.05, black: 0.1, white: 0.94, shadowHue: 35, shadowAmt: 0.3, hiHue: 70, hiAmt: 0.35, glow: 0.22, glowRadius: 0.6, vignette: 0.4 } },
  { id: 'thriller', group: 4, name: '冷峻懸疑', desc: '暗、偏綠青、高對比',
    look: { exposure: -0.35, contrast: 0.4, highlights: -0.2, saturation: -0.3, temperature: -0.2, tint: -0.3, shadowHue: 165, shadowAmt: 0.6, midHue: 170, midAmt: 0.15, vignette: 0.5 } },
  // 夢幻朦朧: tuned on a backlit portrait in sunset light (the user's example): soft pastel colours, warm peach light,
  // lights blooming, shadows lifted by warm light (chroma ≈ 0.036, darkest 1 % at OKLab L ≈ 0.3, hue 40–55°)
  { id: 'dreamy', group: 4, name: '夢幻朦朧', desc: '暖暖的逆光感，亮部向外發光，暗部被暖光提亮，顏色淡雅柔和',
    look: { exposure: 0.1, contrast: -0.2, highlights: -0.25, saturation: -0.25, temperature: 0.2, tint: 0.1, black: 0.04, shadowHue: 30, shadowAmt: 0.3, hiHue: 75, hiAmt: 0.2, haze: 0.6, hazeRadius: 0.6 } },
  { id: 'vivid', group: 4, name: '高飽和活力', desc: '顏色鮮艷、對比強',
    look: { contrast: 0.3, highlights: -0.1, shadows: 0.1, saturation: 0.45 },
    hue: { orange: [0, 0.1], red: [0, 0.1] } },
];

/** The full look for a mood (no reference: strength / match off, the mood's sliders and hue curves). */
export function moodLook(mood, keep = {}) {
  return { ...DEFAULT_LOOK, strength: 0, match: 0, source: 'mood', mood: mood.id, ...mood.look, prim: hues(mood.hue, mood.prim), ...keep };
}
