
from agents.astar import astar

start = (2, 2)
food = (5, 5)

snake_body = {
    (3, 2),
    (3, 3),
    (3, 4)
}

path, explored = astar(
    start,
    food,
    snake_body,
    width=10,
    height=10
)

print("A* Path:", path)
print("Steps:", len(path) - 1 if path else "No path")
print("Cells explored:", explored)
