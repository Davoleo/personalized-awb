from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def get_project_dir():
    return Path(__file__).resolve().parent.parent

@dataclass
class Metadata:
    """dataset metadata"""
    n_illums: int
    illuminants: list[np.typing.ArrayLike]
    color_matrix_1: np.ndarray
    color_matrix_2: np.ndarray
    forward_matrix_1: np.ndarray
    forward_matrix_2: np.ndarray
    analog_balance: np.ndarray = field(default_factory= lambda: np.ones(3))
    camera_calibration: np.ndarray = field(default_factory= lambda: np.eye(3))