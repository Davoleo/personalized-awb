// Run: node cct.check.js
// Uses the doctest values printed in colour's robertson1968.py, plus a round trip.
import * as cct_js from './cct.js';
import * as fs from 'node:fs'

function near(name, got, want, tol) {
  const ok = Math.abs(got - want) <= tol;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: got ${got}, want ${want}`);
  if (!ok) process.exitCode = 1;
}

const [T, duv] = cct_js.uvToCCT(0.193741375998230, 0.315221043940594);
near('uvToCCT T', T, 6500.0162, 1e-2);
near('uvToCCT Duv', duv, 8.3333289e-3, 1e-9);

const [u, v] = cct_js.cctToUv(6500.0081378199056, 0.008333331244225);
near('cctToUv u', u, 0.1937413, 2e-7);
near('cctToUv v', v, 0.3152210, 2e-7);

// round trip on the locus: cct -> uv -> cct
for (const c of [2000, 2856, 4000, 5500, 6500, 8000, 12000]) {
  const [uu, vv] = cct_js.cctToUv(c, 0);
  const [back, d] = cct_js.uvToCCT(uu, vv);
  near(`roundtrip ${c}K`, back, c, c * 2e-3); // table is piecewise linear in mired, so ~0.1-0.2% is expected
  near(`roundtrip Duv ${c}K`, d, 0, 1e-4);
}

// CCT round trip
const metaJson = JSON.parse(fs.readFileSync('../assets/img/Place0000/meta.json', 'utf8'));
const meta = cct_js.parseMeta(metaJson)
const ill = cct_js.cctToIlluminant(meta, 2261.7018344204853);
console.log(cct_js.approximateCct(meta, ill));

const cct = 2261.7018344204853;
const uv = cct_js.cctToUv(cct, 0), xy = cct_js.uvToXy(...uv), XYZ = cct_js.xyToXYZ(...xy);
const cm = cct_js.interpolateCcm(cct, meta.colorMatrix1, meta.colorMatrix2);
console.log({ uv, xy, XYZ, g: cct_js.cctInterpolator(cct), abCc: meta.abCc, cm,
  abCcCm: cct_js.matMul(meta.abCc, cm), raw: cct_js.matVec(cct_js.matMul(meta.abCc, cm), XYZ) });