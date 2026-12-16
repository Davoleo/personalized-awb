// cct.js — port of colour-science 0.4.7 Robertson (1968) + the project's
// approximate_cct / cct_to_illuminant / interpolate_ccm / ill_norm / ill2gains.
// All math in float64 (plain JS numbers). Matrices are 3x3 arrays of rows.

export const D65_CCT = 6500;
export const STANDARD_A_CCT = 2856;
const CCT_FALLBACK = 6508;
const START_XY = [0.3127, 0.329];
const MAX_ITERS = 1000;

// [r (mired), u, v, slope t] — copied verbatim from colour/temperature/robertson1968.py
const ISO = [
  [0, 0.18006, 0.26352, -0.24341],
  [10, 0.18066, 0.26589, -0.25479],
  [20, 0.18133, 0.26846, -0.26876],
  [30, 0.18208, 0.27119, -0.28539],
  [40, 0.18293, 0.27407, -0.30470],
  [50, 0.18388, 0.27709, -0.32675],
  [60, 0.18494, 0.28021, -0.35156],
  [70, 0.18611, 0.28342, -0.37915],
  [80, 0.18740, 0.28668, -0.40955],
  [90, 0.18880, 0.28997, -0.44278],
  [100, 0.19032, 0.29326, -0.47888],
  [125, 0.19462, 0.30141, -0.58204],
  [150, 0.19962, 0.30921, -0.70471],
  [175, 0.20525, 0.31647, -0.84901],
  [200, 0.21142, 0.32312, -1.0182],
  [225, 0.21807, 0.32909, -1.2168],
  [250, 0.22511, 0.33439, -1.4512],
  [275, 0.23247, 0.33904, -1.7298],
  [300, 0.24010, 0.34308, -2.0637],
  [325, 0.24792, 0.34655, -2.4681],
  [350, 0.25591, 0.34951, -2.9641],
  [375, 0.26400, 0.35200, -3.5814],
  [400, 0.27218, 0.35407, -4.3633],
  [425, 0.28039, 0.35577, -5.3762],
  [450, 0.28863, 0.35714, -6.7262],
  [475, 0.29685, 0.35823, -8.5955],
  [500, 0.30505, 0.35907, -11.324],
  [525, 0.31320, 0.35968, -15.628],
  [550, 0.32129, 0.36011, -23.325],
  [575, 0.32931, 0.36038, -40.770],
  [600, 0.33724, 0.36051, -116.45],
];

const R = ISO.map((l) => l[0]);
const U = ISO.map((l) => l[1]);
const V = ISO.map((l) => l[2]);
const T = ISO.map((l) => l[3]);
const LEN = T.map((t) => Math.hypot(1, t));
const DU = LEN.map((len) => 1 / len);
const DV = T.map((t, k) => t / LEN[k]);

// colour's sdiv (default mode) turns division by zero into 0
const miredToCCT = (m) => (m === 0 ? 0 : 1e6 / m);
const cctToMired = (c) => (c === 0 ? 0 : 1e6 / c);

// ---------- small 3x3 linear algebra ----------

export function matMul(A, B) {
  const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += A[i][k] * B[k][j];
      out[i][j] = s;
    }
  }
  return out;
}

export function matVec(A, v) {
  const out = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    out[i] = A[i][0] * v[0] + A[i][1] * v[1] + A[i][2] * v[2];
  }
  return out;
}

export function diag(d) {
  return [[d[0], 0, 0], [0, d[1], 0], [0, 0, d[2]]];
}

export function inv3(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (det === 0) throw new Error('inv3: singular matrix');
  const id = 1 / det;
  return [
    [A * id, -(b * i - c * h) * id, (b * f - c * e) * id],
    [B * id, (a * i - c * g) * id, -(a * f - c * d) * id],
    [C * id, -(a * h - b * g) * id, (a * e - b * d) * id],
  ];
}

// ---------- chromaticity conversions ----------

export function xyToUv(x, y) {
  const d = -2 * x + 12 * y + 3;
  return [(4 * x) / d, (6 * y) / d];
}

/**
 * CIE 1960 UCS -> xy (colour.models.UCS_uv_to_xy)
 */
export function uvToXy(u, v) {
  const d = 2 * u - 8 * v + 4;
  return [(3 * u) / d, (2 * v) / d];
}

export function xyToXYZ(x, y) {
  // xyY with Y = 1
  return [x / y, 1, (1 - x - y) / y];
}

// ---------- Robertson 1968 ----------

/** uv -> [CCT, Duv] */
export function uvToCCT(u, v) {
  // dt[k] for isotemperature lines k = 1..30 (index 0 unused, like the [1:] slice in numpy)
  const dt = new Array(31).fill(0);
  for (let k = 1; k <= 30; k++) {
    dt[k] = -(u - U[k]) * DV[k] + (v - V[k]) * DU[k];
  }

  // first crossing (dt <= 0); 30 if none
  let i = 30;
  for (let k = 1; k <= 30; k++) {
    if (dt[k] <= 0) {
      i = k;
      break;
    }
  }

  let f = 0;
  if (i > 1) {
    const dtCurrent = -Math.min(dt[i], 0);
    const dtPrevious = dt[i - 1];
    f = dtCurrent / (dtPrevious + dtCurrent);
  }

  const cct = miredToCCT(R[i - 1] * f + R[i] * (1 - f));

  const ui = U[i - 1] * f + U[i] * (1 - f);
  const vi = V[i - 1] * f + V[i] * (1 - f);

  let dui = DU[i] * (1 - f) + DU[i - 1] * f;
  let dvi = DV[i] * (1 - f) + DV[i - 1] * f;
  const len = Math.hypot(dui, dvi);
  dui /= len;
  dvi /= len;

  const Duv = (u - ui) * dui + (v - vi) * dvi;
  return [cct, -Duv];
}

/** (CCT, Duv) -> [u, v]. Duv defaults to 0 (on the Planckian locus). */
export function cctToUv(cct, duv = 0) {
  const r = cctToMired(cct);

  // first line k in 1..30 with r < R[k]; 29 if none
  let i = 29;
  for (let k = 1; k <= 30; k++) {
    if (r < R[k]) {
      i = k - 1;
      break;
    }
  }

  const f = (R[i + 1] - r) / (R[i + 1] - R[i]);

  let u = U[i] * f + U[i + 1] * (1 - f);
  let v = V[i] * f + V[i + 1] * (1 - f);

  let dui = DU[i] * f + DU[i + 1] * (1 - f);
  let dvi = DV[i] * f + DV[i + 1] * (1 - f);
  const len = Math.hypot(dui, dvi);
  dui /= len;
  dvi /= len;

  u += dui * -duv;
  v += dvi * -duv;
  return [u, v];
}

// ---------- project helpers ----------

/**
 * Unclamped cct interpolator, in the future might check if clip is needed
 */
export function cctInterpolator(cct) {
  const num = 1 / cct - 1 / D65_CCT;
  const den = 1 / STANDARD_A_CCT - 1 / D65_CCT;
  return num / den;
}

export function interpolateCcm(cct, m1, m2) {
  const g = cctInterpolator(cct);
  const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) out[i][j] = g * m1[i][j] + (1 - g) * m2[i][j];
  }
  return out;
}

/** Green-based normalisation. */
export function illNorm(c) {
  return [c[0] / c[1], 1, c[2] / c[1]];
}

/** Per-channel gains neutralising the illuminant: G / c. */
export function ill2gains(ill) {
  return [ill[1] / ill[0], 1, ill[1] / ill[2]];
}

function mat3(a) {
  // accepts nested 3x3 or a flat array of 9
  if (Array.isArray(a[0])) return a.map((r) => r.slice(0, 3));
  return [a.slice(0, 3), a.slice(3, 6), a.slice(6, 9)];
}

/**
 * Build the meta object used by the functions below from meta.json.
 * Mirrors the Python: cameraCalibration = CameraCalibration1.
 * Precomputes abCc = diag(AnalogBalance) @ CameraCalibration1 (it never changes).
 */
export function parseMeta(json) {
  const cameraCalibration = mat3(json.camera_calibration);
  const analogBalance = json.analog_balance;
  return {
    colorMatrix1: mat3(json.color_matrix_1),
    colorMatrix2: mat3(json.color_matrix_2),
    forwardMatrix1: mat3(json.forward_matrix_1),
    forwardMatrix2: mat3(json.forward_matrix_2),
    cameraCalibration,
    analogBalance,
    abCc: matMul(diag(analogBalance), cameraCalibration),
    baselineExposure: json.baseline_exposure,
  };
}

// np.allclose(a, b, atol=1e-6) -> also uses the default rtol=1e-5: |a-b| <= atol + rtol*|b|
function allclose(a, b, atol = 1e-6, rtol = 1e-5) {
  for (let k = 0; k < a.length; k++) {
    if (!(Math.abs(a[k] - b[k]) <= atol + rtol * Math.abs(b[k]))) return false;
  }
  return true;
}

/**
 * illuminant: camera-neutral RGB of the light. Returns the CCT of the last iteration
 * (computed from xy *before* the final update, as in the Python), or 6508 on failure.
 */
export function approximateCct(meta, illuminant) {
  let xy = START_XY;

  for (let it = 0; it < MAX_ITERS; it++) {
    const [u, v] = xyToUv(xy[0], xy[1]);
    const [cct] = uvToCCT(u, v);
    if (!Number.isFinite(cct)) return CCT_FALLBACK;

    const cm = interpolateCcm(cct, meta.colorMatrix1, meta.colorMatrix2);
    const inv = inv3(matMul(meta.abCc, cm));
    const [X, Y, Z] = matVec(inv, illuminant);
    const s = X + Y + Z;
    const xyNew = [X / s, Y / s];

    if (allclose(xy, xyNew)) return cct;
    xy = xyNew;
  }
  return CCT_FALLBACK;
}

/** Inverse of approximateCct: G-normalised camera-space illuminant for a given CCT. */
export function cctToIlluminant(meta, cct) {
  const [u, v] = cctToUv(cct, 0);
  const [x, y] = uvToXy(u, v);
  const XYZ = xyToXYZ(x, y);
  const cm = interpolateCcm(cct, meta.colorMatrix1, meta.colorMatrix2);
  const ill = matVec(matMul(meta.abCc, cm), XYZ);
  return illNorm(ill);
}
