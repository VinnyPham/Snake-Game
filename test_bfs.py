
from agents.bfs import bfs

start = (2, 2)
food = (5, 5)

snake_body = {
    (3, 2),
    (3, 3),
    (3, 4)
}

path, explored = bfs(
    start,
    food,
    snake_body,
    width=10,
    height=10
)

print("BFS Path:", path)
print("Steps:", len(path) - 1 if path else "No path")
print("Cells explored:", explored)
