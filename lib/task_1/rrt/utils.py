import numpy as np

from lib.my_math import Vector


class RRTUtils:
  @classmethod
  def locate_objects_by_color(cls, grid, color) -> Vector | None:
    mask = np.all(grid == color, axis=-1)

    coords = np.argwhere(mask)

    if len(coords) == 0:
      return None

    avg_y, avg_x = coords.mean(axis=0).astype(int)

    return np.array([avg_x, avg_y], dtype=np.float64)
