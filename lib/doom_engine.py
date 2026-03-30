import vizdoom as vzd
import time
from typing import Callable, List

from lib.doom_controller import DoomController

PolicyType = Callable[[DoomController], List[int]]


class DoomEngine:
  def __init__(
    self, wad_path: str, automap_mode: vzd.AutomapMode = vzd.AutomapMode.NORMAL
  ):
    self.game = vzd.DoomGame()
    self.game.set_doom_scenario_path(wad_path)
    self.game.set_window_visible(True)
    self.game.set_depth_buffer_enabled(True)
    self.game.set_ticrate(35)

    self.game.set_automap_buffer_enabled(True)
    self.game.set_automap_mode(automap_mode)
    self.game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
    self.game.set_labels_buffer_enabled(True)

    self.ctrl = DoomController(self.game)

  def start(self) -> None:
    """Initializes the engine after all settings are applied."""
    self.game.init()
    print("Engine started successfully. Press 'q' in the map window to stop.")

  def run_simulation(
    self, policy_func: PolicyType, episodes: int = 1, steps_per_episode: int = 3000000
  ) -> None:
    """The main loop that connects the policy to the game."""
    try:
      for ep in range(episodes):
        print(f"Starting Episode {ep + 1}")
        self.game.new_episode()

        for _ in range(steps_per_episode):
          if self.game.is_episode_finished():
            break

          state = self.game.get_state()
          if state is None:
            continue

          # Get and execute action
          self.game.make_action(policy_func(self.ctrl), 5)

          time.sleep(0.02)
    finally:
      # Clean up both the game and the OpenCV windows
      self.game.close()
      print("Engine and monitors closed.")
