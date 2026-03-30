from lib.my_math import Vector


class TreeNode:
  def __init__(self, position: Vector) -> None:
    self.position = position
    self.children = []
    self.parent = None
    self.cost = 0
