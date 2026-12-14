"""One-off asset generator for the survey front-end.

Rebuilds survey/assets/ from data/sony with the current pipeline, exactly the
main.py flow: estimate_illuminant -> render_manual -> finalize.

Per sample Place{i}_12.png (i = 0..4) writes into survey/assets/img/Place{i:04d}/:
    {variant}.png   one per variant (7 total, incl. gt = no white balance)
    linear.f32.bin  Float32Array of the linear camera RGB image (H*W*3 floats)
    meta.json       pipeline matrices / exposure fields needed by the TS port
    maps.json       ProfileHueSatMap tables (shape [V,H,S,3])
    alpha.f32.bin   local_blend alpha map (H*W*K floats), local_blend only

and rewrites survey/assets/manifest.json with per-variant interactive anchors:
est_colors (G-normalized), ccts (per-light CCTs), base_ills (per-light on-locus
illuminants at ccts), cct0 (slider seed). Run from the project root:

    uv run python -m survey.generate_assets
"""
import json
import shutil

import cv2 as cv
import numpy as np

from src import get_project_dir, utils
from src.ciexyz import approximate_cct, cct_to_illuminant
from src.config import RenderConfig
from src.datasets import iter_lsmi
from src.output import finalize
from src.render_manual import render_manual
from src.wbalance import WBAlgorithm, estimate_illuminant

PROJECT = get_project_dir()
DATA_ROOT = PROJECT / "data" / "sony"
ASSETS = PROJECT / "survey" / "assets"
IMG_DIR = ASSETS / "img"

PLACES = [0, 1, 2, 3, 4]

# (manifest id, WB algorithm) - same order as the previous manifest
VARIANTS: list[tuple[str, WBAlgorithm]] = [
    ("white_patch", WBAlgorithm.WHITE_PATCH),
    ("grey_world", WBAlgorithm.GREY_WORLD),
    ("illu_map_mean", WBAlgorithm.ILLU_MAP_MEAN),
    ("local_blend", WBAlgorithm.LOCAL_ILLU),
    ("gt", WBAlgorithm.DISABLED),
    ("illuminant1", WBAlgorithm.ILLUMINANT1),
    ("illuminant2", WBAlgorithm.ILLUMINANT2),
]

CFG = lambda wb: RenderConfig(backend="manual", local_mode="blend", space="srgb", raw_root=None, wb_algorithm=wb)


def _jsonable(x) -> list:
    """numpy array -> nested python lists (float64 round-trips exactly via json)"""
    return np.asarray(x).tolist()


def generate_sample(sample) -> dict:
    sid = f"Place{sample.place_i:04d}"
    sdir = IMG_DIR / sid
    sdir.mkdir(parents=True, exist_ok=True)
    meta = sample.meta

    png = utils.load_linear_rgb(sample.png_path)  # float32 RGB [0,1] (H,W,3)
    h, w, _ = png.shape
    print(f"[{sid}] linear image: {png.shape} {png.dtype}")
    (sdir / "linear.f32.bin").write_bytes(png.astype(np.float32).tobytes())

    # pipeline fields the TS port needs (nothing else)
    meta_json = {
        "color_matrix_1": _jsonable(meta.color_matrix_1),
        "color_matrix_2": _jsonable(meta.color_matrix_2),
        "forward_matrix_1": _jsonable(meta.forward_matrix_1),
        "forward_matrix_2": _jsonable(meta.forward_matrix_2),
        "camera_calibration": _jsonable(meta.camera_calibration),
        "analog_balance": _jsonable(meta.analog_balance),
        "baseline_exposure": meta.baseline_exposure,
    }
    (sdir / "meta.json").write_text(json.dumps(meta_json, indent=2))

    # ProfileHueSatMap tables: (V, H, S, 3)
    m1 = np.asarray(meta.hue_sat_map_1)
    m2 = np.asarray(meta.hue_sat_map_2)
    assert m1.ndim == 4 and m1.shape == m2.shape, f"unexpected HSM shapes: {m1.shape} {m2.shape}"
    maps_json = {"shape": list(m1.shape), "map1": m1.ravel().tolist(), "map2": m2.ravel().tolist()}
    (sdir / "maps.json").write_text(json.dumps(maps_json))

    variants = []
    for vid, alg in VARIANTS:
        est = estimate_illuminant(alg, png, meta, sample.dir_path, sample.place_i)
        out = finalize(render_manual(png, est, meta, CFG(alg)), meta, CFG(alg))  # BGR uint8
        assert out.shape == (h, w, 3), f"{vid}: unexpected output shape {out.shape}"
        cv.imwrite(str(sdir / f"{vid}.png"), out)

        if est.is_local:
            ccts = [float(approximate_cct(meta, c)) for c in est.colors]
            base_ills = [_jsonable(cct_to_illuminant(meta, c)) for c in ccts]
            # slider seed: CCT of the mean of the whole mixed illuminant map
            cct0 = float(approximate_cct(meta, est.mixed().mean(axis=(0, 1))))
        else:
            color = est.mixed()  # G-normalized (3,)
            cct0 = float(approximate_cct(meta, color))
            ccts = [cct0]
            base_ills = [_jsonable(cct_to_illuminant(meta, cct0))]

        v = {
            "id": vid,
            "path": f"img/{sid}/{vid}.png",
            "est_colors": _jsonable(est.colors),
            "ccts": ccts,
            "base_ills": base_ills,
            "cct0": cct0,
        }
        if est.is_local:
            if est.alpha is None:
                raise SystemExit(f"the current sample {sample.name} does not contain an alpha map!")
            alpha = est.alpha.astype(np.float32)
            (sdir / "alpha.f32.bin").write_bytes(alpha.tobytes())
            v["alpha"] = f"img/{sid}/alpha.f32.bin"
        variants.append(v)
        print(f"[{sid}] {vid}: cct0={cct0:.1f}")

    return {
        "id": sid,
        "width": w,
        "height": h,
        "linear": f"img/{sid}/linear.f32.bin",
        "meta": f"img/{sid}/meta.json",
        "maps": f"img/{sid}/maps.json",
        "variants": variants,
    }


def main() -> None:
    # everything is regenerated: wipe the old image tree and manifest
    if IMG_DIR.exists():
        shutil.rmtree(IMG_DIR)
    (ASSETS / "manifest.json").unlink(missing_ok=True)

    samples = {s.place_i: s for s in iter_lsmi(DATA_ROOT, None) if s.place_i in PLACES}
    missing = set(PLACES) - set(samples)
    if missing:
        raise SystemExit(f"missing places in dataset: {sorted(missing)}")

    manifest = {"samples": [generate_sample(samples[i]) for i in PLACES]}
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {ASSETS / 'manifest.json'} ({len(manifest['samples'])} samples)")


if __name__ == "__main__":
    main()
