// hsm.js — DNG ProfileHueSatMap, port of hsvmap.py::apply_hue_sat_map (the part between the two ProPhoto conversions).
//
// Python steps mirrored here, per pixel:
//   rgb  = clip(ProPhoto linear, 0, 1).astype(float32)
//   hsv  = cv.cvtColor(rgb, RGB2HSV)            (float32 path: H in [0,360), S,V in [0,1])
//   d    = map_coordinates(table[..., k], coords, order=1, mode='grid-wrap')   (table = g*map1 + (1-g)*map2)
//   hsv' = (h+dh, clip(s*ds), clip(v*dv))        stored as float32
//   rgb' = cv.cvtColor(hsv', HSV2RGB)
// Float32 rounding is emulated with Math.fround where numpy/OpenCV work in float32.

const fr = Math.fround;
const FLT_EPSILON = 1.1920928955078125e-7;
const HSCALE_BACK = fr(6 / 360); // HSV2RGB_f: hscale = 6.f / hrange
const SECTOR = new Int8Array([1, 3, 0, 1, 0, 2, 3, 0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 0]);
const tab = new Float64Array(4);

const flat = (a) => (Array.isArray(a) ? a.flat(Infinity) : a);
const wrap = (i, n) => ((i % n) + n) % n;

/**
 * json: { shape: [V, H, S, 3], map1, map2 } (maps nested or flat, row-major like numpy).
 * Returns null when there is no 4-D map (Python: `ndim != 4` -> image returned untouched).
 */
export function loadHsm(json) {
  if (!json || !Array.isArray(json.shape) || json.shape.length !== 4) return null;
  const [V, H, S, C] = json.shape;
  if (C !== 3) throw new Error(`loadHsm: expected last dim 3, got shape ${json.shape}`);
  const n = V * H * S * 3;
  const map1 = Float64Array.from(flat(json.map1));
  const map2 = Float64Array.from(flat(json.map2));
  if (map1.length !== n || map2.length !== n) {
    throw new Error(`loadHsm: shape ${json.shape} needs ${n} values, got ${map1.length}/${map2.length}`);
  }
  return { V, H, S, map1, map2, table: new Float64Array(n) };
}

/** table = g*map1 + (1-g)*map2, in place into hsm.table (reused between lights/frames). */
export function blendHsm(hsm, g) {
  const { map1, map2, table } = hsm;
  const g1 = 1 - g;
  for (let i = 0; i < table.length; i++) table[i] = g * map1[i] + g1 * map2[i];
  return hsm;
}

/**
 * r,g,b: ProPhoto linear, already clipped to [0,1] and rounded to float32.
 * Writes the adjusted ProPhoto RGB (float32-valued) into out[0..2].
 */
export function hsmApply(hsm, r, g, b, out) {
  // ---- RGB -> HSV (OpenCV RGB2HSV_f) ----
  let v = r;
  let vmin = r;
  if (v < g) v = g;
  if (v < b) v = b;
  if (vmin > g) vmin = g;
  if (vmin > b) vmin = b;
  let diff = fr(v - vmin);
  const s = fr(diff / fr(Math.abs(v) + FLT_EPSILON));
  diff = fr(60 / fr(diff + FLT_EPSILON));
  let h;
  if (v === r) h = fr(fr(g - b) * diff);
  else if (v === g) h = fr(fr(fr(b - r) * diff) + 120);
  else h = fr(fr(fr(r - g) * diff) + 240);
  if (h < 0) h = fr(h + 360);

  // ---- table lookup (scipy map_coordinates, order=1, grid-wrap) ----
  const { V, H, S, table } = hsm;
  const hm = h < 360 ? h : h - 360; // == h % 360 for h in [0, 360]
  const ch = fr(fr(hm / 360) * H);
  const cs = S > 1 ? fr((s < 0 ? 0 : s > 1 ? 1 : s) * (S - 1)) : 0;
  const cv = V > 1 ? fr((v < 0 ? 0 : v > 1 ? 1 : v) * (V - 1)) : 0;

  const v0 = Math.floor(cv), fv = cv - v0;
  const h0 = Math.floor(ch), fh = ch - h0;
  const s0 = Math.floor(cs), fs = cs - s0;
  const iv0 = wrap(v0, V), iv1 = wrap(v0 + 1, V);
  const ih0 = wrap(h0, H), ih1 = wrap(h0 + 1, H);
  const is0 = wrap(s0, S), is1 = wrap(s0 + 1, S);

  let dh = 0, ds = 0, dv = 0;
  for (let a = 0; a < 2; a++) {
    const wa = a ? fv : 1 - fv;
    if (wa === 0) continue;
    const va = a ? iv1 : iv0;
    for (let bb = 0; bb < 2; bb++) {
      const wb = bb ? fh : 1 - fh;
      if (wb === 0) continue;
      const base = (va * H + (bb ? ih1 : ih0)) * S;
      for (let c = 0; c < 2; c++) {
        const wc = c ? fs : 1 - fs;
        if (wc === 0) continue;
        const w = wa * wb * wc;
        const idx = (base + (c ? is1 : is0)) * 3;
        dh += w * table[idx];
        ds += w * table[idx + 1];
        dv += w * table[idx + 2];
      }
    }
  }

  // ---- apply (stored back into float32 arrays in Python) ----
  let h2 = fr(h + dh);
  let s2 = s * ds;
  s2 = fr(s2 < 0 ? 0 : s2 > 1 ? 1 : s2);
  let v2 = v * dv;
  v2 = fr(v2 < 0 ? 0 : v2 > 1 ? 1 : v2);

  // ---- HSV -> RGB (OpenCV HSV2RGB_f) ----
  if (s2 === 0) {
    out[0] = out[1] = out[2] = v2;
    return out;
  }
  h2 = fr(h2 * HSCALE_BACK);
  if (h2 < 0) {
    do h2 = fr(h2 + 6); while (h2 < 0);
  } else if (h2 >= 6) {
    do h2 = fr(h2 - 6); while (h2 >= 6);
  }
  let sector = Math.floor(h2);
  h2 = fr(h2 - sector);
  if (sector < 0 || sector >= 6) {
    sector = 0;
    h2 = 0;
  }
  tab[0] = v2;
  tab[1] = fr(v2 * fr(1 - s2));
  tab[2] = fr(v2 * fr(1 - fr(s2 * h2)));
  tab[3] = fr(v2 * fr(1 - fr(s2 * fr(1 - h2))));
  out[2] = tab[SECTOR[sector * 3]];
  out[1] = tab[SECTOR[sector * 3 + 1]];
  out[0] = tab[SECTOR[sector * 3 + 2]];
  return out;
}
