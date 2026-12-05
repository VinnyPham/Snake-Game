
import heapq

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(start, goal, blocked, width, height):
    queue = [(heuristic(start, goal), 0, start, [start])]
    best_cost = {start: 0}
    explored = 0

    while queue:
        f, g, current, path = heapq.heappop(queue)

        if g > best_cost[current]:
            continue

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
            ):
                new_g = g + 1

                if new_g < best_cost.get(
                    neighbor, float("inf")
                ):
                    best_cost[neighbor] = new_g
                    new_f = new_g + heuristic(
                        neighbor, goal
                    )

                    heapq.heappush(
                        queue,
                        (
                            new_f,
                            new_g,
                            neighbor,
                            path + [neighbor]
                        )
                    )

    return [], explored
