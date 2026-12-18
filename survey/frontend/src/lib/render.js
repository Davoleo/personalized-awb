// render.js — the per-frame render chain, ported 1:1 from the Python pipeline:
//
//   estimate_illuminant  ->  render_manual  ->  finalize        (see survey/generate_assets.py)
//   run_interactive_manual's frame(cct) closures                 (see src/interactive_session.py)
//
// render_manual (global):
//   balanced = x * ill2gains(illuminant)          (float64: x is float32, ill2gains is float64)
//   convert_to_ciexyz(balanced, meta, ill):        fm(cct') @ balanced  ->  HSM  ->  XYZ
// render_manual (DISABLED = "noop"): same as global, but balanced is also scaled by the
//   D65 reference gains (1 / (color_matrix_2 @ D65)) before the forward matrix.
// render_manual (local, blend):
//   out = zeros_like(x)                            (float32)
//   for each light k: out += alpha[...,k] * convert_to_ciexyz(x * ill2gains(color_k), meta, color_k)
//                                                  (in-place += casts the float64 term back to float32)
// finalize (space='srgb', non-DISABLED):
//   img *= 2 ** baseline_exposure                  (float32*pyfloat -> float32 for local; float64 -> float64 for global)
//   XYZ_to_sRGB(img, illuminant=D50, Bradford)     (always float64)
//   sRGB EOTF  ->  clip(.,0,1)*255 + 0.5  ->  floor  (uint8 truncation)
//
// The float32/float64 boundary matters to within +/-1 LSB: the exposure product is rounded
// to float32 only on the LOCAL path (its XYZ accumulator is float32), never on the global path.

import {
    approximateCct,
    cctToIlluminant,
    ill2gains,
    interpolateCcm,
    cctInterpolator,
    matVec,
} from './cct.js';
import {
    XYZ_TO_PROPHOTO,
    PROPHOTO_TO_XYZ,
    writeSrgb8,
} from './matrices.js';
import { blendHsm, hsmApply } from './hsm.js';

// ProPhoto matrices hoisted as flat locals for the hot loop.
const P00 = XYZ_TO_PROPHOTO[0][0], P01 = XYZ_TO_PROPHOTO[0][1], P02 = XYZ_TO_PROPHOTO[0][2];
const P10 = XYZ_TO_PROPHOTO[1][0], P11 = XYZ_TO_PROPHOTO[1][1], P12 = XYZ_TO_PROPHOTO[1][2];
const P20 = XYZ_TO_PROPHOTO[2][0], P21 = XYZ_TO_PROPHOTO[2][1], P22 = XYZ_TO_PROPHOTO[2][2];

const Q00 = PROPHOTO_TO_XYZ[0][0], Q01 = PROPHOTO_TO_XYZ[0][1], Q02 = PROPHOTO_TO_XYZ[0][2];
const Q10 = PROPHOTO_TO_XYZ[1][0], Q11 = PROPHOTO_TO_XYZ[1][1], Q12 = PROPHOTO_TO_XYZ[1][2];
const Q20 = PROPHOTO_TO_XYZ[2][0], Q21 = PROPHOTO_TO_XYZ[2][1], Q22 = PROPHOTO_TO_XYZ[2][2];

const clip01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

const D65_XYZ = [0.95047, 1.0, 1.08883];

/**
 * DISABLED ("noop") reference gains, mirroring render_manual.reference_gains:
 *   1 / (interpolate_ccm(6500, cm1, cm2) @ D65)
 * Since cct_interpolator(6500) == 0, interpolate_ccm(6500, cm1, cm2) == color_matrix_2.
 */
function referenceGains(meta) {
    const cm = interpolateCcm(6500, meta.colorMatrix1, meta.colorMatrix2);
    const neutral = matVec(cm, D65_XYZ);
    return [1 / neutral[0], 1 / neutral[1], 1 / neutral[2]];
}

/**
 * finalize() for space='srgb', non-DISABLED: exposure -> XYZ(D50) -> sRGB (Bradford + EOTF) -> uint8.
 * `xyz` is a Float32Array on the local path and a Float64Array on the global path; that dtype
 * decides whether the `* 2**ev` product is rounded to float32 (numpy float32*pyfloat stays float32).
 */
function finalize(xyz, width, height, ev, roundExposure) {
    const out = new Uint8ClampedArray(width * height * 4);
    const s = ev == null ? 1 : Math.pow(2, ev);
    let o = 0;
    for (let i = 0; i < xyz.length; i += 3) {
        let X = xyz[i] * s;
        let Y = xyz[i + 1] * s;
        let Z = xyz[i + 2] * s;
        if (roundExposure) {
            X = Math.fround(X);
            Y = Math.fround(Y);
            Z = Math.fround(Z);
        }
        writeSrgb8(X, Y, Z, out, o);
        o += 4;
    }
    return out;
}

/**
 * Global path: `ill = color * (cct_to_illuminant(meta, cct) / base)`, then the full
 * forward-matrix + HSM chain. `refGains` is an optional extra per-channel multiplier
 * applied to the balanced image (used by the "noop" variant's D65 reference gains).
 * Returns RGBA Uint8ClampedArray (width*height*4).
 */
export function renderGlobal({ meta, hsm, linear, color, base, cct, ev, width, height, refGains = [1, 1, 1] }) {
    const n = width * height;

    const target = cctToIlluminant(meta, cct);
    const ill = [
        color[0] * (target[0] / base[0]),
        color[1] * (target[1] / base[1]),
        color[2] * (target[2] / base[2]),
    ];
    const gains = ill2gains(ill);
    const gr = gains[0] * refGains[0];
    const gg = gains[1] * refGains[1];
    const gb = gains[2] * refGains[2];

    const cctPrime = approximateCct(meta, ill);
    const fm = interpolateCcm(cctPrime, meta.forwardMatrix1, meta.forwardMatrix2);
    const g = cctInterpolator(cctPrime);
    if (hsm) blendHsm(hsm, g);

    const m00 = fm[0][0], m01 = fm[0][1], m02 = fm[0][2];
    const m10 = fm[1][0], m11 = fm[1][1], m12 = fm[1][2];
    const m20 = fm[2][0], m21 = fm[2][1], m22 = fm[2][2];

    const xyz = new Float64Array(n * 3);
    const hsv = [0, 0, 0];

    for (let i = 0, j = 0; i < n; i++, j += 3) {
        const br = linear[j] * gr;
        const bg = linear[j + 1] * gg;
        const bb = linear[j + 2] * gb;

        const x = m00 * br + m01 * bg + m02 * bb;
        const y = m10 * br + m11 * bg + m12 * bb;
        const z = m20 * br + m21 * bg + m22 * bb;

        if (hsm) {
            // XYZ -> ProPhoto (clip to [0,1], astype float32) -> HSM -> ProPhoto (float32) -> XYZ
            const pr = Math.fround(clip01(P00 * x + P01 * y + P02 * z));
            const pg = Math.fround(clip01(P10 * x + P11 * y + P12 * z));
            const pb = Math.fround(clip01(P20 * x + P21 * y + P22 * z));
            hsmApply(hsm, pr, pg, pb, hsv);
            xyz[j] = Q00 * hsv[0] + Q01 * hsv[1] + Q02 * hsv[2];
            xyz[j + 1] = Q10 * hsv[0] + Q11 * hsv[1] + Q12 * hsv[2];
            xyz[j + 2] = Q20 * hsv[0] + Q21 * hsv[1] + Q22 * hsv[2];
        } else {
            xyz[j] = x;
            xyz[j + 1] = y;
            xyz[j + 2] = z;
        }
    }

    return finalize(xyz, width, height, ev, false);
}

/**
 * Local path (local_blend): per-light mired shift, per-light gain ratios vs base_ills,
 * one full forward-matrix + HSM pass per light, alpha-blended into a float32 accumulator.
 * `alpha` is a Float32Array of length width*height*K (row-major, channel-major last).
 */
export function renderLocal({ meta, hsm, linear, colors, ccts, baseIlls, cct0, alpha, cct, ev, width, height }) {
    const n = width * height;
    const K = colors.length;

    const dm = 1e6 / cct - 1e6 / cct0;

    const out = new Float32Array(n * 3);
    const hsv = [0, 0, 0];

    for (let k = 0; k < K; k++) {
        const cctTarget = clamp(1e6 / (1e6 / ccts[k] + dm), 2000, 10000);
        const targetIll = cctToIlluminant(meta, cctTarget);
        const baseIll = baseIlls[k];
        const color = colors[k];
        const shifted = [
            color[0] * (targetIll[0] / baseIll[0]),
            color[1] * (targetIll[1] / baseIll[1]),
            color[2] * (targetIll[2] / baseIll[2]),
        ];

        const gains = ill2gains(shifted);
        const gr = gains[0], gg = gains[1], gb = gains[2];

        const cctPrime = approximateCct(meta, shifted);
        const fm = interpolateCcm(cctPrime, meta.forwardMatrix1, meta.forwardMatrix2);
        const g = cctInterpolator(cctPrime);
        if (hsm) blendHsm(hsm, g);

        const m00 = fm[0][0], m01 = fm[0][1], m02 = fm[0][2];
        const m10 = fm[1][0], m11 = fm[1][1], m12 = fm[1][2];
        const m20 = fm[2][0], m21 = fm[2][1], m22 = fm[2][2];

        for (let i = 0, j = 0; i < n; i++, j += 3) {
            const br = linear[j] * gr;
            const bg = linear[j + 1] * gg;
            const bb = linear[j + 2] * gb;

            const x = m00 * br + m01 * bg + m02 * bb;
            const y = m10 * br + m11 * bg + m12 * bb;
            const z = m20 * br + m21 * bg + m22 * bb;

            let px, py, pz;
            if (hsm) {
                const pr = Math.fround(clip01(P00 * x + P01 * y + P02 * z));
                const pg = Math.fround(clip01(P10 * x + P11 * y + P12 * z));
                const pb = Math.fround(clip01(P20 * x + P21 * y + P22 * z));
                hsmApply(hsm, pr, pg, pb, hsv);
                px = Q00 * hsv[0] + Q01 * hsv[1] + Q02 * hsv[2];
                py = Q10 * hsv[0] + Q11 * hsv[1] + Q12 * hsv[2];
                pz = Q20 * hsv[0] + Q21 * hsv[1] + Q22 * hsv[2];
            } else {
                px = x;
                py = y;
                pz = z;
            }

            // out += alpha[...,k] * balanced, with the float32 in-place cast.
            const a = alpha[i * K + k];
            out[j] = Math.fround(out[j] + a * px);
            out[j + 1] = Math.fround(out[j + 1] + a * py);
            out[j + 2] = Math.fround(out[j + 2] + a * pz);
        }
    }

    return finalize(out, width, height, ev, true);
}

/**
 * Dispatch on the variant. `variant` is a manifest variant object:
 *   { id, est_colors, ccts, base_ills, cct0, alpha? }
 * `alpha` (Float32Array width*height*K) must be provided for local_blend.
 */
export function renderFrame({ meta, hsm, linear, variant, alpha, cct, width, height }) {
    const ev = meta.baselineExposure;
    if (variant.id === 'local_blend') {
        if (!alpha) throw new Error('renderFrame: local_blend requires the alpha map');
        return renderLocal({
            meta, hsm, linear, cct, ev, width, height, alpha,
            colors: variant.est_colors,
            ccts: variant.ccts,
            baseIlls: variant.base_ills,
            cct0: variant.cct0,
        });
    }
    // white_patch / grey_world / illu_map_mean / noop all use the global forward-matrix
    // path; "noop" additionally applies the D65 reference gains (render_manual DISABLED).
    const refGains = variant.id === 'noop' ? referenceGains(meta) : [1, 1, 1];
    return renderGlobal({
        meta, hsm, linear, cct, ev, width, height, refGains,
        color: variant.est_colors[0],
        base: variant.base_ills[0],
    });
}
