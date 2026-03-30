import numpy as np
from numpy.typing import NDArray
from numba import njit

Vector = NDArray[np.float64]


@njit
def unit(vector: Vector):
  norm = np.linalg.norm(vector)
  if norm == 0:
    return np.zeros_like(vector)
  return vector / norm


@njit
def distance(point1: Vector, point2: Vector) -> np.floating:
  return np.linalg.norm(point1 - point2)
