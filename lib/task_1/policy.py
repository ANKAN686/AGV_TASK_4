from typing import List
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from lib.doom_controller import DoomController
from lib.my_math import distance, unit
from lib.task_1.rrt.utils import RRTUtils


def get_angle_degrees(v1, v2):
  # 1. Normalize vectors to ensure they are unit vectors
  v1_u = unit(v1)
  v2_u = unit(v2)

  # 2. Calculate the dot product
  dot_product = np.dot(v1_u, v2_u)

  # 3. Clip the value to the [-1.0, 1.0] range to avoid math errors
  dot_product = np.clip(dot_product, -1.0, 1.0)

  # 4. Get angle in radians and convert to degrees
  radians = np.arccos(dot_product)
  degrees = np.degrees(radians)

  return degrees


class Task1Policy:
  def __init__(self):
    plt.ion()  # Turn on interactive mode
    self.fig, self.ax = plt.subplots()
    self.ax.set_title("Automap Monitor")
    self.img_plot = None

    self.is_calibrated = False
    self.is_calibration_next_step = False
    self.path_plot = None
    self.player_coords = None
    self.player_world_coords = None
    self.state_variables = {}

  def plot_path(self) -> None:
    offset = self.player_world_coords - self.initial_world_position
    offset_corrected = np.array([offset[0], -offset[1]])
    self.minimap_path = (
      self.world_path * self.minimap_scaling
      - offset_corrected * self.world_scaling
      + self.player_coords
    )

    x = self.minimap_path[:, 0]
    y = self.minimap_path[:, 1]

    if self.path_plot is None:
      # create once
      (self.path_plot,) = self.ax.plot(x, y, color="red", linestyle="--")
    else:
      # update existing line
      self.path_plot.set_data(x, y)

  def turn_to_angle(self):
    TOLERANCE = 5

    target_angle = self.get_checkpoint_direction_angle()
    player_angle = self.state_variables["ANGLE"]

    # Normalize difference to [-180, 180]
    diff = (target_angle - player_angle + 180) % 360 - 180

    if np.abs(diff) <= TOLERANCE:
      return self.ctrl.get_action("MOVE_FORWARD")

    turn_speed = 1
    return self.ctrl.get_turn_action(turn_speed * np.sign(-diff))

  def get_checkpoint_direction_angle(self) -> np.float64:
    current_check = self.minimap_path[self.current_checkpoint_index]
    # Calculate the relative direction vector
    direction_vector = current_check - self.player_coords
    THRESHOLD = 2
    if np.linalg.norm(direction_vector) < THRESHOLD:
      self.current_checkpoint_index = min(
        len(self.world_path) - 1, self.current_checkpoint_index + 1
      )
      return self.get_checkpoint_direction_angle()

    # 1. Get angle in radians (y, x)
    angle_rad = np.arctan2(-direction_vector[1], direction_vector[0])

    # 2. Convert to degrees
    angle_deg = np.rad2deg(angle_rad)

    # 3. Force into 0-360 range
    return angle_deg % 360

  def load_path(self) -> None:
    raw_path = np.load("temp/path.npy")
    self.world_path = raw_path - raw_path[0]
    self.world_scaling = 0.062  # NOTE: Found by experimentation
    if self.player_coords is None or self.skull_coords is None:
      return
    self.minimap_scaling = distance(self.player_coords, self.skull_coords) / distance(
      self.world_path[-1], self.world_path[0]
    )
    print(f"Minimap to path scaling = {self.minimap_scaling}")
    self.minimap_path = self.world_path * self.minimap_scaling + self.player_coords
    self.current_checkpoint_index = 1

  def show_mimimap(self) -> None:
    """Displays the automap using Matplotlib to avoid Qt/XCB issues."""
    if self.player_coords is None:
      return
    player_x, player_y = self.player_coords
    self.ax.add_patch(
      patches.Circle(
        (player_x, player_y), radius=6, color="green", fill=False, linewidth=2
      )
    )
    self.plot_path()

    if self.img_plot is None:
      # First time: create the image plot
      self.img_plot = self.ax.imshow(self.map_image)
    else:
      # Subsequence frames: just update the data (much faster)
      self.img_plot.set_data(self.map_image)

    # Refresh the plot
    self.fig.canvas.draw()
    self.fig.canvas.flush_events()
    plt.pause(0.001)

  def policy(self, ctrl: DoomController) -> List[int]:
    self.ctrl = ctrl
    self.state_variables = self.ctrl.get_state_variables()
    map_buffer = self.ctrl.get_automap_buffer()
    if map_buffer is None:
      return self.ctrl.idle()
    self.map_image = np.transpose(map_buffer, (1, 2, 0))
    self.player_coords = RRTUtils.locate_objects_by_color(
      self.map_image, (255, 255, 255)
    )
    self.skull_coords = RRTUtils.locate_objects_by_color(self.map_image, (0, 0, 255))
    self.player_world_coords = np.array(
      [
        self.state_variables["POSITION_X"],
        self.state_variables["POSITION_Y"],
      ]
    )
    if not self.is_calibrated:
      self.load_path()
      self.initial_world_position = self.player_world_coords
    self.show_mimimap()
    if not self.is_calibrated:
      self.is_calibrated = True

    return self.turn_to_angle()

  def close(self):
    plt.close("all")
