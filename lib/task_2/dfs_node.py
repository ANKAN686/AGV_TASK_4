from typing import List
from lib.my_math import Vector


class DFSNode:
  def __init__(self, position: Vector, parent=None):
    self.position = position
    self.parent = parent
    self.dead_end = False
    self.children: List[DFSNode] = []
