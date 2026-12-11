"""
DNG ProfileHueSatMap application
"""
import colour
import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates

from src import Metadata

PRO_PHOTO = colour.RGB_COLOURSPACES["ProPhoto RGB"]

def apply_hue_sat_map(meta: Metadata, img: np.ndarray, g: int) -> np.ndarray:

    map1 = meta.hue_sat_map_1
    map2 = meta.hue_sat_map_2
    if map1.ndim != 4 or map2.ndim != 4:
        return img  # dataset has no hue/sat profile (e.g. Gehler-Shi): nothing to apply
    hue_sat_map = blend_maps(map1, map2, g)


    rgb = np.clip(colour.XYZ_to_RGB(img, PRO_PHOTO), 0.0, 1.0).astype(np.float32)
    orig_shape = rgb.shape
    hsv =  cv.cvtColor(rgb, cv.COLOR_RGB2HSV).reshape(-1,3)
    h = hsv[:,0].copy()
    s = hsv[:,1].copy()
    v = hsv[:,2].copy()

    dh, ds, dv = lookup(hue_sat_map, h, s, v)
    hsv[:,0] = h+dh
    hsv[:,1] = np.clip(s*ds, 0, 1)
    hsv[:,2] = np.clip(v*dv, 0, 1)
    out_rgb = cv.cvtColor(hsv.reshape(orig_shape), cv.COLOR_HSV2RGB)
    return colour.RGB_to_XYZ(out_rgb.astype(np.float64), PRO_PHOTO)

def lookup(table, h, s, v):
    """
    table: (V,H,S,3)
    trilinear interpolation via scipy.
    """
    size_v, size_h, size_s, _ = table.shape
    coords = [
        np.clip(v,0,1) * (size_v-1) if size_v > 1 else np.zeros_like(h),
        (h % 360.0) / 360.0 * size_h,
        np.clip(s,0,1) * (size_s-1) if size_s > 1 else np.zeros_like(h)
    ]
    return tuple(map_coordinates(table[..., k], coords, order=1, mode='grid-wrap') for k in range(3))

def blend_maps(map1, map2, g):
    return g * map1 + (1 - g) * map2