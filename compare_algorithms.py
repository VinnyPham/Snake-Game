
import time

from agents.bfs import bfs
from agents.astar import astar

start = (2, 2)
food = (5, 5)

snake_body = {
    (3, 2),
    (3, 3),
    (3, 4)
}

width = 10
height = 10

# BFS performance
start_time = time.perf_counter()

bfs_path, bfs_explored = bfs(
    start, food, snake_body, width, height
)

bfs_time = time.perf_counter() - start_time

# A* performance
start_time = time.perf_counter()

astar_path, astar_explored = astar(
    start, food, snake_body, width, height
)

astar_time = time.perf_counter() - start_time

print("\n===== AI SNAKE PERFORMANCE =====")

print("\nBFS:")
print("Path:", bfs_path)
print("Path length:", len(bfs_path) - 1 if bfs_path else "No path")
print("Cells explored:", bfs_explored)
print("Execution time:", f"{bfs_time:.8f} seconds")

print("\nA*:")
print("Path:", astar_path)
print("Path length:", len(astar_path) - 1 if astar_path else "No path")
print("Cells explored:", astar_explored)
print("Execution time:", f"{astar_time:.8f} seconds")
