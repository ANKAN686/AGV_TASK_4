DEBUG_DEPTH = True
import vizdoom as vzd

from lib.doom_engine import DoomEngine
from lib.task_2.policy import Task2Policy

if __name__ == "__main__":
  wad_file = "assets/MAP01.wad"

  task_2_policy = Task2Policy()
  engine = DoomEngine(wad_file, vzd.AutomapMode.OBJECTS_WITH_SIZE)

  engine.start()
  engine.run_simulation(task_2_policy.policy)
  task_2_policy.close()
