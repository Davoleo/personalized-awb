from collections import OrderedDict

import numpy as np

from src.ciexyz import approximate_cct, cct_to_illuminant
from src.config import RenderConfig
from src.datasets import Sample
from src.interactive_output import interactive, interactive_cct
from src.output import finalize
from src.preprocess import resize
from src.render_manual import render_manual
from src.render_rawpy import RawpyRenderer
from src.wbalance import IlluminantEstimate, ill2gains


def run_interactive(entries: list[tuple[Sample, IlluminantEstimate]]) -> None:
    """
    Cycle through (sample, est) entries in the trackbar UI.

    Renderers are cached in a Less Recently Used cache of 2 slots.
    """
    if not entries:
        print("no samples available for interactive output")
        return

    cache: OrderedDict[str, RawpyRenderer] = OrderedDict()

    def render_fn(sample):
        def frame(gains):
            render = cache.get(sample.name)
            if render is None:
                if len(cache) >= 2:
                    _k, old_render = cache.popitem(last=False)  # last=False => FIFO order pop
                    old_render.close()
                render = RawpyRenderer(sample.raw_path, "srgb")
                cache[sample.name] = render
            return render.render(1.0 / gains)
        return frame

    try:
        interactive([(sample.name, ill2gains(est.mixed()), render_fn(sample)) for sample, est in entries])
    finally:
        for r in list(cache.values()):
            r.close()


def run_interactive_manual(entries: list[tuple[Sample, IlluminantEstimate, np.ndarray]], cfg: RenderConfig) -> None:
    """
    Manual-backend interactive session: one CCT slider picks the target temperature and each
    estimated illuminant is shifted to it by a per-channel gain ratio, then rendered to sRGB
    through render_manual + finalize.

    entries: (sample, est, linear_rgb) with linear_rgb the float32 [0,1] PNG image;
        est: seeds the slider at the algorithm's estimated CCT.
    """
    if not entries:
        print("no samples available for interactive output")
        return

    samples = []
    for sample, est, png in entries:
        x = resize(png, 720)
        meta = sample.meta
        if est.is_local:
            # Per-light CCTs of the estimated camera colors; base_ills is each light's on-locus
            ccts = np.array([approximate_cct(meta, c) for c in est.colors])
            # mired: unit to measure light in reciprocal megakelvin [1_000_000/CCT]
                # differences in mireds are more useful perceptually than CCT differences.
            mireds = 1e6 / ccts
            # on locus illuminant from ccts
            base_ills = np.stack([cct_to_illuminant(meta, c) for c in ccts])
            # the init slider cct value is computed from the mean of the whole map of interpolated illum.
            cct0 = approximate_cct(meta, est.mixed().mean(axis=(0, 1)))
            colors, alpha, valid = est.colors, est.alpha, est.valid
            def frame(cct, meta=meta, img=x, mireds=mireds, base_ills=base_ills, cct0=cct0, colors=colors, alpha=alpha, valid=valid):
                # mired difference
                dm = 1e6 / cct - 1e6 / cct0
                # applies the same mired shift to all mireds and convert back to CCT
                cct_targets = np.clip(1e6 / (mireds + dm), 2000, 15000)
                # compute the gain between the new offset ills and the old base_ills
                gains = np.stack([cct_to_illuminant(meta, t) for t in cct_targets]) / base_ills
                e = IlluminantEstimate(colors * gains, alpha, valid)
                return finalize(render_manual(img, e, meta, cfg), meta, cfg)
        else:
            color = est.mixed()  # G-normalized scene illuminant (3,)
            cct0 = approximate_cct(meta, color)
            base = cct_to_illuminant(meta, cct0)
            def frame(cct, meta=meta, img=x, color=color, base=base):
                e = IlluminantEstimate(np.stack([color * (cct_to_illuminant(meta, cct) / base)]))
                return finalize(render_manual(img, e, meta, cfg), meta, cfg)
        samples.append((sample.name, cct0, frame))

    interactive_cct(samples)