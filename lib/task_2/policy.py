from typing import List
import numpy as np
import matplotlib.pyplot as plt

from lib.doom_controller import DoomController
from lib.my_math import distance
from lib.task_2.dfs_node import DFSNode


class Task2Policy:
  def __init__(self):
    plt.ion()
    self.fig, (self.ax_depth, self.ax_pos) = plt.subplots(1, 2, figsize=(16, 6))

    # --- Depth Plot Setup ---
    self.ax_depth.set_title("Live Depth Buffer & Navigation Goal")
    self.img_depth = self.ax_depth.imshow(np.zeros((240, 320)), cmap="magma")
    self.target_line = self.ax_depth.axvline(
      x=160, color="lime", linestyle="--", alpha=0.8
    )

    # --- Position Plot Setup ---
    self.ax_pos.set_title("Player Trajectory (Top-Down)")
    self.ax_pos.set_xlabel("X Position")
    self.ax_pos.set_ylabel("Y Position")
    self.ax_pos.grid(True, linestyle=":", alpha=0.6)

    # Line object for the trail and a point for current position
    (self.trail_line,) = self.ax_pos.plot(
      [], [], color="royalblue", linewidth=1.5, label="Path"
    )
    (self.current_pos_dot,) = self.ax_pos.plot(
      [], [], "ro", markersize=8, label="Current"
    )
    (self.node_marks,) = self.ax_pos.plot(
      [], [], "go", markersize=10, markeredgewidth=2
    )
    (self.dead_end_marks,) = self.ax_pos.plot(
      [], [], "rx", markersize=10, markeredgewidth=2
    )

    self.node_history: List[DFSNode] = []
    self.depth_buffer = None
    self.smoothed_best_col = 160
    # the minimum distance between two points to be called separate points
    self.angle_threshold = 5
    self.point_threshold = 32
    self.stuck_counter = 0
    self.stuck_counter_threshold = 50

    self.max_distance_between_nodes = 300

    self.next_target_node = None

    self.angle_moved_since_prev_node = 0.0
    self.last_frame_angle = None

    # 0 for no back tracking
    # 1 for moving to the previous node
    # 2 for trying new node
    self.back_track_state = 0

    self.previous_position = None
    self._frame = 0

  def _log(self, tag: str, msg: str) -> None:
    print(f"[{self._frame:>6}] [{tag}] {msg}")

  def handle_back_tracking(self) -> List[int] | None:
    if self.back_track_state == 0:
      return None

    target_node = self.node_history[-2] if self.back_track_state == 1 else self.next_target_node
    if self.back_track_state == 2 and self.next_target_node is not None:
      target_node = self.next_target_node

    distance_vector = target_node.position - self.player_coords
    dist_to_target = np.linalg.norm(distance_vector)

    self._log(
      "BACKTRACK",
      f"state={self.back_track_state}  "
      f"target={target_node.position}  "
      f"dist_to_target={dist_to_target:.1f}  "
      f"player={self.player_coords}  angle={self.player_angle:.1f}"
    )

    if dist_to_target < self.point_threshold:
      if self.back_track_state == 1:
        self.next_target_node = next(
          (
            obj
            for obj in self.node_history
            if distance(obj.position, self.node_history[-1].position)
            > self.point_threshold
            and not obj.dead_end
          ),
          None,
        )
        self._log("BACKTRACK", f"Reached prev node → switching to state=2  next_target={self.next_target_node}")
        self.back_track_state = 2
      else:
        self._log("BACKTRACK", "Reached next_target_node → resuming normal exploration (state=0)")
        self.back_track_state = 0
        self.next_target_node = None
        self.node_history.pop()
      return None

    target_angle = np.rad2deg(np.arctan2(distance_vector[1], distance_vector[0]))
    angle_to_turn = (target_angle - self.player_angle + 180) % 360 - 180
    self._log(
      "BACKTRACK",
      f"target_angle={target_angle:.1f}  angle_to_turn={angle_to_turn:.1f}"
    )

    if abs(angle_to_turn) < self.angle_threshold:
      self._log("BACKTRACK", "Aligned → MOVE_FORWARD")
      return self.ctrl.get_action("MOVE_FORWARD")
    else:
      self._log("BACKTRACK", f"Turning  sign={np.sign(-angle_to_turn):+.0f}")
      return self.ctrl.get_turn_action(2 * np.sign(-angle_to_turn))

  def update_nodes(self) -> None:
    if (
      self.previous_position is not None
      and distance(self.previous_position, self.player_coords) < self.point_threshold
    ):
      self.stuck_counter += 1
      self._log(
        "STUCK",
        f"stuck_counter={self.stuck_counter}/{self.stuck_counter_threshold}  "
        f"pos={self.player_coords}"
      )
      if self.stuck_counter >= self.stuck_counter_threshold:
        if distance(self.node_history[-1].position, self.player_coords) >= self.point_threshold:
          self._log("STUCK", "Creating dead-end node at current position")
          new_node = DFSNode(self.player_coords, self.node_history[-1])
          self.node_history[-1].children.append(new_node)
          self.node_history.append(new_node)
        else:
          self._log("STUCK", "Updating last node position to current (already close)")
          self.node_history[-1].position = self.player_coords
        self.node_history[-1].dead_end = True
        self._log("STUCK", f"Marking node as dead_end → triggering backtrack state=1")
        self.back_track_state = 1
      return

    self.stuck_counter = 0

    if len(self.node_history) <= 0:
      self._log("NODES", f"First node created at {self.player_coords}")
      self.node_history.append(DFSNode(self.player_coords, None))
      return

    if self.angle_moved_since_prev_node > self.angle_threshold:
      self._log(
        "NODES",
        f"New node → angle_moved={self.angle_moved_since_prev_node:.2f}°  "
        f"pos={self.player_coords}  total_nodes={len(self.node_history)+1}"
      )
      new_node = DFSNode(self.player_coords, self.node_history[-1])
      self.node_history[-1].children.append(new_node)
      self.node_history.append(new_node)
    else:
      self._log(
        "NODES",
        f"No new node — angle_moved={self.angle_moved_since_prev_node:.2f}° "
        f"(threshold={self.angle_threshold})"
      )

    self.angle_moved_since_prev_node = 0.0
    self.last_frame_angle = None

  def update_plots(self, best_column: int) -> None:
    # 1. Update Depth Plot
    if self.depth_buffer is not None:
      self.img_depth.set_data(self.depth_buffer)
      self.img_depth.set_clim(
        vmin=np.min(self.depth_buffer), vmax=np.max(self.depth_buffer)
      )
      self.target_line.set_xdata([best_column, best_column])

    # Update data for the line and the current dot
    pos_history_x = np.array([obj.position[0] for obj in self.node_history])
    pos_history_y = np.array([obj.position[1] for obj in self.node_history])
    dead_end_coords = [obj.position for obj in self.node_history if obj.dead_end]
    node_coords = [obj.position for obj in self.node_history if not obj.dead_end]

    if dead_end_coords:
      dead_x, dead_y = map(np.array, zip(*dead_end_coords))
    else:
      dead_x, dead_y = [], []

    if node_coords:
      node_x, node_y = map(np.array, zip(*node_coords))
    else:
      node_x, node_y = [], []
    self.trail_line.set_data(pos_history_x, pos_history_y)
    self.current_pos_dot.set_data([self.player_coords[0]], [self.player_coords[1]])
    self.dead_end_marks.set_data(dead_x, dead_y)
    self.node_marks.set_data(node_x, node_y)

    # Auto-scale the position plot to fit the movement
    self.ax_pos.relim()
    self.ax_pos.autoscale_view()

    self.fig.canvas.draw()
    self.fig.canvas.flush_events()

  def steer_into_gap(self) -> List[int]:
    if self.depth_buffer is None:
      return self.ctrl.idle()
    h, w = self.depth_buffer.shape
    alpha = 0.2
    # Focus on a narrow horizontal band to ignore ceiling/floor noise
    horizon_slice = self.depth_buffer[h // 2 - 5 : h // 2 + 5, :]
    avg_depths = np.mean(horizon_slice, axis=0)

    # 1. FIND THE GAP (using a window to ensure the agent fits)
    window_size = 60
    # Calculate 'clearance' for every possible horizontal position
    clearance = np.convolve(avg_depths, np.ones(window_size) / window_size, mode="same")

    raw_best_col = np.argmax(clearance)

    # 2. TEMPORAL SMOOTHING (The Anti-Jitter Fix)
    # Instead of snapping to raw_best_col, we move toward it gradually
    self.smoothed_best_col = (alpha * raw_best_col) + (
      (1 - alpha) * self.smoothed_best_col
    )

    # 3. ACTION LOGIC
    center_col = w // 2
    error = self.smoothed_best_col - center_col

    # Deadzone: Ignore tiny errors to stop micro-shaking
    if abs(error) < self.angle_threshold:
      self._log("STEER", f"In deadzone (error={error:.1f}) → MOVE_FORWARD")
      return self.ctrl.get_action("MOVE_FORWARD")

    TURN_SPEED = 2.0
    if self.last_frame_angle is not None:
      frame_delta = abs((self.player_angle - self.last_frame_angle + 180) % 360 - 180)
      self.angle_moved_since_prev_node += frame_delta
      self._log(
        "STEER",
        f"Turning  error={error:.1f}  frame_delta={frame_delta:.2f}°  "
        f"angle_moved={self.angle_moved_since_prev_node:.2f}°  "
        f"raw_col={raw_best_col}  smoothed_col={self.smoothed_best_col:.1f}"
      )
    else:
      self._log("STEER", f"First frame after reset — skipping delta  error={error:.1f}")
    self.last_frame_angle = self.player_angle
    return self.ctrl.get_turn_action(TURN_SPEED * np.sign(error))

  def policy(self, ctrl: DoomController) -> List[int]:
    self._frame += 1
    self.ctrl = ctrl
    self.depth_buffer = self.ctrl.get_depth_buffer()
    self.state_variables = self.ctrl.get_state_variables()
    self.player_coords = np.array(
      [
        self.state_variables["POSITION_X"],
        self.state_variables["POSITION_Y"],
      ]
    )
    self.player_angle = self.state_variables["ANGLE"]

    self._log(
      "POLICY",
      f"pos={self.player_coords}  angle={self.player_angle:.1f}  "
      f"backtrack_state={self.back_track_state}  nodes={len(self.node_history)}"
    )

    if self.depth_buffer is None:
      self._log("POLICY", "No depth buffer → idle")
      return self.ctrl.idle()

    back_tracking = self.handle_back_tracking()
    if back_tracking is not None:
      return back_tracking

    self.update_nodes()
    self.update_plots(int(self.smoothed_best_col))
    self.previous_position = self.player_coords

    return self.steer_into_gap()

  def close(self):
    plt.close(self.fig)
