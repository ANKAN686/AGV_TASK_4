import os
from PIL import Image
from numba import njit
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from lib.task_1.rrt.rrt_algorithm import RRTAlgorithm, Grid
from lib.task_1.rrt.utils import RRTUtils

PLAYER_PIXEL_COLOR = np.array([255, 255, 255, 255])
SKULL_PIXEL_COLOR = np.array([0, 0, 255, 255])
WALL_PIXEL_COLOR = np.array([47, 27, 11, 255])


def create_grid() -> Grid:
  img = Image.open("assets/map_full.png")
  return np.array(img)


@njit
def is_obstracle(pixel: np.ndarray) -> bool:
  return np.array_equal(pixel, WALL_PIXEL_COLOR)


def main() -> None:
  grid = create_grid()

  # Locate objects
  player_coordinates = RRTUtils.locate_objects_by_color(grid, PLAYER_PIXEL_COLOR)
  skull_coordinates = RRTUtils.locate_objects_by_color(grid, SKULL_PIXEL_COLOR)

  if player_coordinates is None or skull_coordinates is None:
    print("Couldn't find player and/or skull on the given map")
    return

  # Initialize RRT*
  rrt = RRTAlgorithm(
    start=player_coordinates,
    goal=skull_coordinates,
    grid=grid,
    step_size=5,
    is_obstracle=is_obstracle,
  )

  # Run algorithm
  _, ax = plt.subplots()

  # -------------------
  # Visualization
  # -------------------
  ax.imshow(grid)
  start_x, start_y = player_coordinates
  goal_x, goal_y = skull_coordinates
  ax.add_patch(
    patches.Circle((start_x, start_y), radius=6, color="green", fill=False, linewidth=2)
  )
  ax.add_patch(
    patches.Circle((goal_x, goal_y), radius=6, color="blue", fill=False, linewidth=2)
  )
  path = rrt.run(ax=ax, animate=True)

  # Draw start and goal

  # Draw path
  if path is not None:
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], "r-", linewidth=2)
  else:
    print("No path found")

  plt.show()
  os.makedirs("temp", exist_ok=True)
  np.save("temp/path.npy", np.array(path, dtype=np.float64))


if __name__ == "__main__":
  main()
