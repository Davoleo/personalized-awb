import warnings

import colour
import numpy as np
from numpy.typing import ArrayLike

import src.wbalance
from src import Metadata, get_project_dir, utils
from src.hsvmap import apply_hue_sat_map

STANDARD_A_CCT = 2856
D65_CCT = 6500
D65 = np.array([0.95047, 1.0, 1.08883])
D50 = np.array([0.96422, 1.0, 0.82521])

def convert_to_ciexyz(img, meta: Metadata, illuminant: np.ndarray, dcraw_like_conversion = False) -> np.ndarray:
    """Converts image colors to be device-independent"""

    row, col, _ = img.shape

    if dcraw_like_conversion:
        neutral = meta.color_matrix_2 @ D65
        dcraw_matrix = np.linalg.inv(meta.color_matrix_2) @ np.diag(neutral)
        # swap color channel flatten all dimensions except for colors
        img = img.transpose(2, 0, 1).reshape(3, row * col)
        img = dcraw_matrix @ img
        # recompose image
        img = img.reshape(3, row, col).transpose(1, 2, 0)
    else:
        fm, cct = forward_matrix_for(meta, illuminant)

        # swap color channel flatten all dimensions except for colors
        img = img.transpose(2, 0, 1).reshape(3, row * col)
        img = fm @ img
        # recompose image
        img = img.reshape(3, row, col).transpose(1, 2, 0)

        g = cct_interpolator(cct)
        img = apply_hue_sat_map(meta, img, g)

    return img


def forward_matrix_for(meta: Metadata, illuminant: np.ndarray) -> tuple[np.ndarray, int]:
    warnings.filterwarnings("error")
    cct = approximate_cct(meta, illuminant)
    warnings.resetwarnings()
    fm = interpolate_ccm(cct, m1=meta.forward_matrix_1, m2=meta.forward_matrix_2)
    return fm, cct

def approximate_cct(meta: Metadata, illuminant: np.ndarray):
    """illuminant: camera-neutral RGB of the light"""
    illuminant = np.asarray(illuminant, dtype=np.float64)
    xy: ArrayLike = [0.3127, 0.3290]
    cct_white = 6508
    i = 0

    while i < 1000:
        # convert to UV first to use Robertson's algorithm which is more robust than the default xy_to_CCT of the colour-science lib
        try:
            uv = colour.models.xy_to_UCS_uv(xy)
            cct, _ = colour.temperature.uv_to_CCT_Robertson1968(uv)
        except RuntimeWarning:
            print("WARN: CCT approximation failed - returning base cct value")
            return cct_white

        #print(cct)
        ab_cc = np.diag(meta.analog_balance) @ meta.camera_calibration
        color_matrix = interpolate_ccm(cct, meta.color_matrix_1, meta.color_matrix_2)
        color_matrix_inv = np.linalg.inv(ab_cc @ color_matrix)
        xyz = color_matrix_inv @ illuminant
        X, Y, Z = np.asarray(xyz).flatten()
        #print("X Y Z: ", X, Y, Z)
        xy_new = [X / (X+Y+Z), Y / (X+Y+Z)]
        if np.allclose(xy, xy_new, atol=1e-6):
            print("cct approximation returning: ", cct)
            return cct
        xy = xy_new
        i += 1

    print("WARN: CCT approximation did not converge -> returning base cct value")
    return cct_white

def cct_to_illuminant(meta: Metadata, cct: float) -> np.ndarray:
    """Inverse of approximate_cct: camera-space illuminant (G-normalized) that approximates back to `cct`.

    Synthesizes the on-locus Planckian point at `cct` through the camera's color pipeline.
    """
    uv = colour.temperature.CCT_to_uv_Robertson1968(np.array([cct, 0.0]))
    xy = colour.models.UCS_uv_to_xy(uv)
    XYZ = colour.models.xy_to_XYZ(xy)
    ab_cc = np.diag(meta.analog_balance) @ meta.camera_calibration
    cm = interpolate_ccm(cct, meta.color_matrix_1, meta.color_matrix_2)
    illuminant = ab_cc @ cm @ XYZ
    return src.wbalance.ill_norm(illuminant)

def interpolate_ccm(cct, m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """cct is the interpolator temperature value"""
    g = cct_interpolator(cct)

    # Interpolation of matrices
    CM = g*m1 + (1-g)*m2
    return CM

def cct_interpolator(cct):
    num = (1 / cct) - (1 / D65_CCT)
    den = (1 / STANDARD_A_CCT) - (1 / D65_CCT)
    g = num / den   # Ratio of interpolation

    # make sure g is between 0-1 [no extrapolation]
    np.clip(g, 0, 1)
    return g

if __name__ == '__main__':
    image_path = get_project_dir() / 'data' / 'Gehler-Shi' / 'IMG_0596_sensorname_Canon5D.png'
    image = utils.read_image(image_path)
