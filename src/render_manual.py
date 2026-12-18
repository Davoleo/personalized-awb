from typing import Literal

import numpy as np

from src import Metadata
from src.ciexyz import D65, convert_to_ciexyz, interpolate_ccm
from src.config import RenderConfig
from src.wbalance import IlluminantEstimate, WBAlgorithm, ill2gains

Space = Literal["camera", "xyz_d50", "xyz_libraw", "srgb_linear"]

def reference_gains(meta: Metadata) -> np.ndarray:
    """Camera Response to a perfect"""
    cm = interpolate_ccm(6500, meta.color_matrix_1, meta.color_matrix_2)
    neutral = cm @ D65
    return 1/neutral

def desaturate_clipped(raw_img, wb_img, sat=0.95):
    """raw_img: linear, pre-gain. Pixels with any channel near saturation fade to grey."""
    peak = raw_img.max(axis=2)
    w = np.clip((peak - sat) / (1.0 - sat), 0.0, 1.0)     # 0 = fine, 1 = fully clipped
    grey = wb_img.min(axis=2, keepdims=True)              # darkest channel as neutral level
    return wb_img * (1 - w[..., None]) + grey * w[..., None]

def render_manual(x: np.ndarray, est: IlluminantEstimate, meta: Metadata, cfg: RenderConfig) -> np.ndarray:
    """
    x: float32 RGB [0,1], black-subtracted, not white balanced
    returns a float image: camera RGB, if cfg.space == "raw", CIE XYZ otherwise
    """

    to_xyz = cfg.space != "raw"

    # global estimate: balance with single illuminant then optionally convert.
    if not est.is_local:
        illuminant = est.colors[0]
        balanced = x * ill2gains(illuminant)
        # in case wbalance is no-op use dcraw-like conversion to ciexyz
        if cfg.wb_algorithm == WBAlgorithm.DISABLED:
            # apply D65 reference gains to avoid green overall green cast
            gains = reference_gains(meta)
            #gains = gains / gains.max()
            balanced = balanced * gains
            #balanced = desaturate_clipped(raw, balanced)
            #return convert_to_ciexyz(balanced, meta, illuminant, dcraw_like_conversion=True)
        return convert_to_ciexyz(balanced, meta, illuminant) if to_xyz else balanced

    # local estimate - one term per light weighted by that light's alpha map
    #     blend: each term is the image balanced with that light alone
    #     mix:   every term is the image balanced with the per-pixel mixed illuminant: only the forward matrix differs per term.
    shared = x * ill2gains(est.mixed()) if cfg.local_mode == "mix" else None

    out = np.zeros_like(x)
    for k, lum in enumerate(est.colors):
        balanced = shared if shared is not None else x * ill2gains(lum)
        if to_xyz:
            balanced = convert_to_ciexyz(balanced, meta, lum)
        if est.alpha is None:
            raise ValueError("Local wb rendering without alpha map!")
        # ... => leading axes | k:k+1 => divide the matrix by the last channel, but keep the last dimension (H,W,3) -> (H,W,1) instead of (H,W)
        out += est.alpha[..., k:k + 1] * balanced  # (H,W,1) * (H,W,3) -> per-pixel multiplication of RGB by alpha
    return out  # out will contain sum over k of (alpha_k * balanced_k)