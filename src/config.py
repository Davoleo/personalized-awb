from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.wbalance import WBAlgorithm

WB_ALGORITHMS = {
    'noop': WBAlgorithm.DISABLED,
    'white_patch': WBAlgorithm.WHITE_PATCH,
    'grey_world': WBAlgorithm.GREY_WORLD,
    'illuminant1': WBAlgorithm.ILLUMINANT1,
    'illuminant2': WBAlgorithm.ILLUMINANT2,
    'illuminant3': WBAlgorithm.ILLUMINANT3,
    'illu_map_mean': WBAlgorithm.ILLU_MAP_MEAN,
    'illu_map_wmean': WBAlgorithm.ILLU_MAP_W_MEAN,
    'local_illu': WBAlgorithm.LOCAL_ILLU
}

OutputSpace = Literal["raw", "xyz", "srgb"]

@dataclass(frozen=True)
class RenderConfig:
    backend: Literal["manual", "rawpy"]
    local_mode: Literal['mix', 'blend']
    space: OutputSpace
    raw_root: Path | None
    wb_algorithm: WBAlgorithm

    @classmethod
    def from_args(cls, args) -> "RenderConfig":
        algorithm = WB_ALGORITHMS[args.wbalgorithm]
        if args.backend == "rawpy":
            if args.raw_input is None:
                raise ValueError("--backend rawpy requires --raw-input")
            # if args.space not in (None, "srgb"):
            #     raise ValueError("--backend rawpy always outputs sRGB (omit --space)")
            if args.local_mode == "blend":
                raise ValueError("--backend rawpy only supports --local-mode mix")
            return cls(backend="rawpy", space=args.space or "srgb", local_mode="mix", raw_root=args.raw_input, wb_algorithm=algorithm)
        return cls(backend="manual", local_mode=args.local_mode or "blend", space=args.space or "srgb", raw_root=args.raw_input, wb_algorithm=algorithm)
