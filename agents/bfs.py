
from collections import deque

def bfs(start, goal, blocked, width, height):
    queue = deque([(start, [start])])
    visited = {start}
    explored = 0

    while queue:
        current, path = queue.popleft()
        explored += 1

        if current == goal:
            return path, explored

        x, y = current

        neighbors = [
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1)
        ]

        for neighbor in neighbors:
            nx, ny = neighbor

            if (
                0 <= nx < width
                and 0 <= ny < height
                and neighbor not in blocked
                and neighbor not in visited
            ):
                visited.add(neighbor)
                queue.append(
                    (neighbor, path + [neighbor])
                )

    return [], explored
