import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque
import time
import heapq

class GridPlanner:
  def __init__(self, size=10):
    self.size = size
    self.grid = np.zeros((size, size))
    self.obstacle = []
    self.start = (0, 0)
    self.goal = (size-1, size-1)

  def add_obstacles(self, x, y):
    if self.is_valid_cell(x, y) and (x, y) != self.start and (x, y) != self.goal:
      self.grid[x, y] = 1 # 1 represents obstacle
      self.obstacle.append((x, y))
      return True
    return False
  
  def set_start(self, x, y):
    if self.is_valid_cell(x, y) and self.grid[x, y] == 0:
      self.start = (x, y)
      return True
    return False
  
  def set_goal(self, x, y):
    if self.is_valid_cell(x, y) and self.grid[x, y] ==0:
      self.goal = (x, y)
      return True
    return False
  
  def is_valid_cell(self, x, y):
    return 0 <= x < self.size and 0 <= y < self.size
  
  def is_free_cell(self, x, y):
    return self.is_valid_cell(x, y) and self.grid[x, y] == 0
  
  def get_neighbors(self ,x, y, allow_disgonals = False):
    neighbors = []

    directions = [(0, 1), (1, 0), (-1, 0), (0, -1)]

    if allow_disgonals:
      directions += [(1, 1), (-1, -1), (-1, 1), (1, -1)]

    for dx, dy in directions:
      nx, ny = x + dx, y + dy
      if self.is_free_cell(nx, ny):
        neighbors.append((nx, ny))
    return neighbors
  
  def calculate_distance(self, cell1, cell2, method="manhattan"):
    x1, y1 = cell1
    x2, y2 = cell2

    if method=="euclidean":
      return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

    elif method=="manhattan":
      return abs(x1 - x2) + abs(y1 - y2)
    
    elif method=="chebyshev":
      return max(abs(x1 - x2), abs(y1 - y2))
    return 0

  def visualize_grid(self, path=None, visited=None, title="Grid Visualization"):
    fig, ax = plt.subplots()

    cmap = plt.cm.binary
    ax.imshow(self.grid, cmap=cmap, interpolation='nearest')

    start_rect = patches.Rectangle((self.start[1] - 0.5, self.start[0] - 0.5), 1, 1, linewidth=2, edgecolor='green', facecolor='green', alpha=0.5)
    goal_rect = patches.Rectangle((self.goal[1] - 0.5, self.goal[0] - 0.5), 1, 1, linewidth=2, edgecolor='red', facecolor='red', alpha=0.5)
    ax.add_patch(start_rect)
    ax.add_patch(goal_rect)


    if visited:
      for node in visited:
        if node != self.start and node != self.goal:
          rect = patches.Rectangle((node[1]-0.5, node[0]-0.5), 1, 1, linewidth=1, edgecolor='blue', facecolor='blue', alpha=0.2)
          ax.add_patch(rect)

    if path:
      for i in range(len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i+1]
        ax.plot([y1, y2], [x1, x2], 'yellow', linewidth=3)
        
        
      ax.set_xticks(np.arange(-0.5, self.size, 1), minor=True)
      ax.set_yticks(np.arange(-0.5, self.size, 1),minor = True) 
      ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)

      ax.set_xticks(np.arange(0, self.size, 1))
      ax.set_yticks(np.arange(0, self.size, 1))
      ax.set_xticklabels(np.arange(0, self.size, 1))
      ax.set_yticklabels(np.arange(0, self.size, 1))
      ax.set_title(title)
      plt.show()

  def bfs(self):
    open_list = deque([self.start])
    closed_list = set()
    parents = {}
    visited = set()

    start_time = time.time()

    while open_list:
      current = open_list.popleft()
      visited.add(current)

      if current == self.goal:
        path = []
        while current in parents:
          path.append(current)
          current = parents[current]
        path.append(self.start)
        path.reverse()
        end_time = time.time()
        return path, visited, end_time - start_time
      
      closed_list.add(current)

      for neighbor in self.get_neighbors(*current):
        if neighbor not in closed_list and neighbor not in open_list:
          open_list.append(neighbor)
          parents[neighbor] = current

    end_time = time.time()
    return None, visited, end_time - start_time
  
  def astar(self, heuristic="manhattan", allow_diagonal=False):
    open_list = []
    heapq.heappush(open_list, (0, self.start))

    closed_list = set()
    parents = {}

    g_scores = {self.start: 0}
    f_scores = {self.start: self.calculate_distance(self.start, self.goal, heuristic)}

    visited = set()

    start_time = time.time()

    while open_list:
      _, current = heapq.heappop(open_list)
      visited.add(current)

      if current == self.goal:
        path = []
        while current in parents:
          path.append(current)
          current = parents[current]
        path.append(self.start)
        path.reverse()
        end_time = time.time()
        return path, visited, end_time - start_time
      
      closed_list.add(current)

      for neighbor in self.get_neighbors(*current, allow_diagonal):
        if neighbor in closed_list:
          continue

        if allow_diagonal and abs(neighbor[0] - current[0]) + abs(neighbor[1] - current[1]) == 2:
          tentative_g_score = g_scores[current] + np.sqrt(2)
        else:
          tentative_g_score = g_scores[current] + 1

        if neighbor not in [item[1] for item in open_list] or tentative_g_score < g_scores.get(neighbor, float('inf')):
          parents[neighbor] = current
          g_scores[neighbor] = tentative_g_score
          f_scores[neighbor] = tentative_g_score + self.calculate_distance(neighbor, self.goal, heuristic)

          if neighbor not in [item[1] for item in open_list]:
            heapq.heappush(open_list, (f_scores[neighbor], neighbor))

    end_time = time.time()
    return None, visited, end_time - start_time
  

def setup_grid():
  plannar = GridPlanner()

  obstacles = [(2, 2), (3, 2), (4, 2), (5, 2),
               (7, 5), (7, 6), (7, 7), (7, 8)]
  
  for obs in obstacles:
    plannar.add_obstacles(*obs)

  return plannar


def test_configurations():
  configurations = []

  # Config 1
  plannar1 = GridPlanner()
  obstacles1 = [(2, 2), (3, 2), (4, 2), (5, 2),
                (7, 5), (7, 6), (7, 7), (7, 8)]
  
  for obs in obstacles1:
    plannar1.add_obstacles(*obs)
  configurations.append(plannar1)

  # Config 2
  plannar2 = GridPlanner()
  obstacles2 = [(1, 1), (2, 1), (3, 1), (4, 1),
                (5, 1), (6, 6), (7, 6), (8, 6)]
  for obs in obstacles2:
    plannar2.add_obstacles(*obs)
  configurations.append(plannar2)

  # Config 3
  plannar3 = GridPlanner()
  obstacles3 = [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4),
                (6, 5), (6, 6), (6, 7), (6, 8), (6, 9)]
  for obs in obstacles3:
    plannar3.add_obstacles(*obs)
  configurations.append(plannar3)

  return configurations


def compare_algorithms():
  configurations = test_configurations()

  results = []

  for i, plannar in enumerate(configurations):
    print(f"Testing configurations {i+1}")

    plannar.visualize_grid(title=f"Configuration {i+1}")

    bfs_path, bfs_visited, bfs_time = plannar.bfs()
    print(f"BFS: Time={bfs_time:.6f}s, Visited={len(bfs_visited)} nodes")
    if bfs_path:
      print(f"Path length: {len(bfs_path)} steps")
      plannar.visualize_grid(path=bfs_path, visited=bfs_visited, title=f"BFS - Configuration {i+1}")
    else:
      print("No path found with BFS")

    astar_path, astar_visited, astar_time = plannar.astar(heuristic='manhattan')
    print(f"A* (Manhattan) : Time={astar_time:.6f}s, Visited={len(astar_visited)} nodes")
    
    if astar_path:
      print(f"Path length: {len(astar_path)} steps")
      plannar.visualize_grid(path=astar_path, visited=astar_visited, title=f"A* (Manhattan) - Configuration {i+1}")

    else:
      print("No path found with A*")

    # now comparing results
    if bfs_path and astar_path:
      efficiency = len(bfs_visited) / len(astar_visited) if astar_visited else 0

      print(f"A* visited {efficiency:.2f} fewer nodes than BFS")

    results.append({
      "config": i+1,
      "bfs_time": bfs_time,
      "bfs_visited": bfs_visited,
      "astar_time": astar_time,
      "astar_visited": astar_visited
    })
    print()

  return results

def test_heuristics():
  plannar = setup_grid()

  heuristics = ["manhattan", "euclidean", "chebyshev"]

  for heuristic in heuristics:
    path, visited, time_taken = plannar.astar(heuristic=heuristic)
    print(f"A* with {heuristic} heuristic: Time={time_taken:.6f}s, Visited={len(visited)} nodes")
    
    if path:
      print(f"Path length: {len(path)} steps")
      plannar.visualize_grid(path=path, visited=visited, title=f"A* with {heuristic} heuristic")
    
    else:
      print("No path found")
    print()


def test_diagonal_movement():
  plannar = setup_grid()

  path, visited, time_taken = plannar.astar(heuristic="euclidean", allow_diagonal=True)
  print(f"A* with diagonal movement: Time={time_taken:.6f}s, Visited={len(visited)} nodes")

  if path:
    print(f"Path length: {len(path)} steps")
    plannar.visualize_grid(path=path, visited=visited, title=f"A* with diagonal movement")

  else:
    print("No path found")

if __name__ == "__main__":
  print("Motion plannar implementation\n")

  plannar = setup_grid()
  plannar.visualize_grid(title="initial grid setup")

  print("Comparing BFS and A* on different configs")
  results = compare_algorithms()

  print("Testing different heuristics")
  test_heuristics()

  print("Testing diagonal movement")
  test_diagonal_movement()