from typing import List, Dict, Optional, Any
import vizdoom as vzd


class DoomController:
  def __init__(self, game: vzd.DoomGame):
    self.game = game

    # 1. Define the Buttons (Actions)
    self._button_types = [
      vzd.Button.MOVE_FORWARD,
      vzd.Button.MOVE_BACKWARD,
      vzd.Button.MOVE_LEFT,
      vzd.Button.MOVE_RIGHT,
      vzd.Button.TURN_LEFT,
      vzd.Button.TURN_RIGHT,
      vzd.Button.ATTACK,
      vzd.Button.TURN_LEFT_RIGHT_DELTA,
    ]

    # 2. Define the Game Variables (State Data)
    self._variable_types = [
      vzd.GameVariable.HEALTH,
      vzd.GameVariable.AMMO2,
      vzd.GameVariable.KILLCOUNT,
      vzd.GameVariable.POSITION_X,
      vzd.GameVariable.POSITION_Y,
      vzd.GameVariable.ANGLE,  # Added Angle
    ]

    self.actions: Dict[str, List[int]] = {}

    # Initialize the engine configurations
    self._setup_buttons()
    self._setup_variables()
    self._setup_screen()

  def _setup_buttons(self) -> None:
    """Registers buttons and generates one-hot action vectors."""
    num_buttons = len(self._button_types)
    for i, button in enumerate(self._button_types):
      self.game.add_available_button(button)

      # Create one-hot vector
      action_vector = [0] * num_buttons
      action_vector[i] = 1
      self.actions[button.name] = action_vector

    self.actions["IDLE"] = [0] * num_buttons

  def _setup_variables(self) -> None:
    """Registers the specific variables we want to track from the engine."""
    for variable in self._variable_types:
      self.game.add_available_game_variable(variable)

  def _setup_screen(self) -> None:
    """Configures basic screen settings for the AI to 'see'."""
    self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    self.game.set_screen_format(vzd.ScreenFormat.CRCGCB)  # RGB format
    self.game.set_render_hud(True)

  # --- Data Retrieval Methods ---

  def get_action(self, button_type: str) -> List[int]:
    """Returns the specific bit-vector for a given button enum."""
    return self.actions.get(button_type.upper(), self.actions["IDLE"])

  def idle(self) -> List[int]:
    """Returns a 'do nothing' action vector."""
    return self.actions["IDLE"]

  def get_state_variables(self) -> Dict[str, float]:
    """Returns a dictionary of current game stats (Health, Ammo, etc)."""
    state = self.game.get_state()
    if not state:
      return {var.name: 0.0 for var in self._variable_types}

    # Maps the raw list of variables back to their readable names
    game_variables: Any = state.game_variables
    return {var.name: game_variables[i] for i, var in enumerate(self._variable_types)}

  def get_automap_buffer(self) -> Optional[Any]:
    """Returns the current minimap/automap buffer."""
    state = self.game.get_state()
    return state.automap_buffer if state else None

  def get_screen_buffer(self) -> Optional[Any]:
    """Returns the current pixel data (the image the AI sees)."""
    state = self.game.get_state()
    return state.screen_buffer if state else None

  def get_depth_buffer(self) -> Optional[Any]:
    """Returns the current depth data."""
    state = self.game.get_state()
    return state.depth_buffer if state else None

  def get_turn_action(self, speed: float) -> List[int]:
    """Builds an action vector with a specific horizontal turn velocity."""
    action = self.idle()
    # Find where the Delta button is in your list
    try:
      delta_idx = self._button_types.index(vzd.Button.TURN_LEFT_RIGHT_DELTA)
      action[delta_idx] = int(speed)
    except ValueError:
      print("Error: TURN_LEFT_RIGHT_DELTA not in _button_types")
    return action
