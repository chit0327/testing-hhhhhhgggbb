// 光圈葉片: the shape of the lens opening, which is the shape every out-of-focus light takes (bokeh). 0 = round (a
// lens wide open or with rounded blades); 5–9 = a regular polygon with that many blades, as a real lens stopped down
// (6 blades: hexagonal lights). The polygon has the same area as the round opening, so the amount of blur is the
// same and only the shape of the lights changes. One corner points straight up in the picture (the kernel is
// gathered, i.e. mirrored, so it has its corner down). A regular polygon with a corner on the vertical axis is
// mirror-symmetric left–right, so each row of the shape is one centred span: the blur stays a sum of row spans
// (prefix sums), as fast as the round one.

export const BLADES = [0, 5, 6, 7, 8, 9];
export const bladesOf = (v) => (BLADES.includes(Math.round(v)) ? Math.round(v) : 0);

/** rows of the aperture of radius r (cells): [[dy, c], …] — the row dy covers dx = −c … c */
export function apertureRows(r, blades = 0) {
  const n = bladesOf(blades), rows = [];
  if (!n) { // (round: exactly as before)
    for (let dy = -r; dy <= r; dy++) rows.push([dy, Math.floor(Math.sqrt(Math.max(0, (r + 0.5) ** 2 - dy * dy)))]);
    return rows;
  }
  const R = (r + 0.5) * Math.sqrt((2 * Math.PI) / (n * Math.sin((2 * Math.PI) / n))); // circumradius of the equal-area polygon
  const V = []; for (let k = 0; k < n; k++) { const a = Math.PI / 2 + (2 * Math.PI * k) / n; V.push([R * Math.cos(a), R * Math.sin(a)]); } // corner at +y (down in the kernel)
  const top = Math.ceil(R);
  for (let dy = -top; dy <= top; dy++) {
    let xm = -1;
    for (let k = 0; k < n; k++) {
      const [x0, y0] = V[k], [x1, y1] = V[(k + 1) % n];
      if ((dy - y0) * (dy - y1) > 0 || y0 === y1) continue;
      const x = x0 + ((dy - y0) / (y1 - y0)) * (x1 - x0);
      if (x > xm) xm = x;
    }
    if (xm >= 0 || dy === 0) rows.push([dy, Math.max(0, Math.floor(xm + 1e-9))]);
  }
  return rows;
}
