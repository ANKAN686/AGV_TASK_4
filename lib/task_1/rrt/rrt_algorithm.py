from typing import Callable
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from numba import njit

from lib.my_math import Vector, distance, unit
from lib.task_1.rrt.tree_node import TreeNode

Grid = NDArray[np.uint8]
PixelPredicate = Callable[[NDArray[np.uint8]], bool]


class RRTAlgorithm:
  def __init__(
    self,
    start: Vector,
    goal: Vector,
    grid: Grid,
    step_size: int,
    is_obstracle: PixelPredicate,
  ) -> None:
    self.start = TreeNode(start)
    self.goal = TreeNode(goal)

    self.random_tree = self.start
    self.grid = grid
    self.step_size = step_size
    self.iterations = 100000

    self.is_obstracle = is_obstracle
    self.radius = 30

  # ---------------------------
  # Utility functions
  # ---------------------------
  def sample_point(self):
    x = np.random.randint(0, self.grid.shape[1])
    y = np.random.randint(0, self.grid.shape[0])
    return np.array([x, y], dtype=np.float64)

  def steer_to_point(self, from_p: Vector, to_p: Vector) -> Vector:
    direction = unit(to_p - from_p)
    new_point = from_p + self.step_size * direction
    return np.clip(new_point, [0, 0], [self.grid.shape[1] - 1, self.grid.shape[0] - 1])

  def is_blocked(self, px, py):
    if px < 0 or py < 0 or px >= self.grid.shape[1] or py >= self.grid.shape[0]:
      return True
    return self.is_obstracle(self.grid[py, px])

  def has_obstracle(self, from_p: Vector, to_p: Vector) -> bool:
    direction = to_p - from_p
    dist = np.linalg.norm(direction)

    if dist == 0:
      return False

    direction = direction / dist

    # perpendicular vector (for thickness)
    perp = np.array([-direction[1], direction[0]], dtype=np.float64)

    steps = int(dist)

    for i in range(steps + 1):
      center = from_p + direction * i

      # check center + small thickness
      for offset in [-0.5, 0, 0.5]:
        test_point = center + perp * offset
        px, py = np.round(test_point).astype(int)

        if px < 0 or py < 0 or px >= self.grid.shape[1] or py >= self.grid.shape[0]:
          return True

        if self.is_obstracle(self.grid[py, px]):
          return True

    return False

  def find_nearest(self, root: TreeNode, point: Vector) -> TreeNode:
    best = root
    best_dist = distance(root.position, point)

    stack = [root]
    while stack:
      node = stack.pop()
      d = distance(node.position, point)
      if d < best_dist:
        best = node
        best_dist = d
      stack.extend(node.children)

    return best

  def find_near_nodes(self, new_node: TreeNode):
    near_nodes = []
    stack = [self.random_tree]

    while stack:
      node = stack.pop()
      if distance(node.position, new_node.position) <= self.radius:
        near_nodes.append(node)
      stack.extend(node.children)

    return near_nodes

  # ---------------------------
  # Core RRT* functions
  # ---------------------------
  def choose_parent(self, near_nodes, new_node):
    best_parent = None
    best_cost = float("inf")

    for node in near_nodes:
      if not self.has_obstracle(node.position, new_node.position):
        cost = node.cost + distance(node.position, new_node.position)
        if cost < best_cost:
          best_parent = node
          best_cost = cost

    if best_parent is None:
      return None

    new_node.parent = best_parent
    new_node.cost = best_cost
    best_parent.children.append(new_node)

    return new_node

  def rewire(self, near_nodes, new_node):
    for node in near_nodes:
      if node == new_node.parent:
        continue

      if not self.has_obstracle(new_node.position, node.position):
        new_cost = new_node.cost + distance(new_node.position, node.position)

        if new_cost < node.cost:
          # remove from old parent
          if node.parent:
            node.parent.children.remove(node)

          node.parent = new_node
          node.cost = new_cost
          new_node.children.append(node)

  def extract_path(self, node: TreeNode):
    path = []
    currentNode = node
    while currentNode:
      path.append(currentNode.position)
      currentNode = currentNode.parent
    return path[::-1]

  # ---------------------------
  # MAIN LOOP
  # ---------------------------
  def run(self, ax: Axes | None = None, animate: bool = True):
    for i in range(self.iterations):
      rand_point = self.sample_point()

      nearest = self.find_nearest(self.random_tree, rand_point)
      new_pos = self.steer_to_point(nearest.position, rand_point)

      if self.has_obstracle(nearest.position, new_pos):
        continue

      new_node = TreeNode(new_pos)

      near_nodes = self.find_near_nodes(new_node)

      new_node = self.choose_parent(near_nodes, new_node)
      if new_node is None:
        continue

      self.rewire(near_nodes, new_node)

      # -------------------------
      # DRAW TREE EDGE
      # -------------------------
      if ax is not None:
        parent = new_node.parent
        x_vals = [parent.position[0], new_node.position[0]]
        y_vals = [parent.position[1], new_node.position[1]]

        ax.plot(x_vals, y_vals, "g-", linewidth=0.5, alpha=0.5)

        # optional animation
        if animate and i % 5 == 0:
          plt.pause(0.001)

      # -------------------------
      # Goal check
      # -------------------------
      if distance(new_node.position, self.goal.position) <= self.step_size:
        self.goal.parent = new_node
        self.goal.cost = new_node.cost + distance(new_node.position, self.goal.position)

        path = self.extract_path(self.goal)

        # -------------------------
        # DRAW FINAL PATH
        # -------------------------
        if ax is not None:
          path = np.array(path, dtype=np.float64)
          ax.plot(path[:, 0], path[:, 1], "r-", linewidth=2)
          plt.pause(0.01)

        return path

    return None
