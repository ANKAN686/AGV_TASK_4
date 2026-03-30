import vizdoom as vzd

from lib.doom_engine import DoomEngine
from lib.task_1.policy import Task1Policy

if __name__ == "__main__":
  wad_file = "assets/MAP01.wad"

  task_1_policy = Task1Policy()
  engine = DoomEngine(wad_file, vzd.AutomapMode.OBJECTS_WITH_SIZE)

  engine.start()
  engine.run_simulation(task_1_policy.policy)
  task_1_policy.close()
