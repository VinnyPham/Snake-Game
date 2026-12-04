
from agents.bfs import bfs
from agents.astar import astar

scenarios = [
    {
        "name": "Open Grid",
        "start": (0, 0),
        "goal": (9, 9),
        "blocked": set()
    },
    {
        "name": "Obstacle Wall",
        "start": (1, 1),
        "goal": (8, 8),
        "blocked": {(4, y) for y in range(9)}
    },
    {
        "name": "No Available Path",
        "start": (1, 1),
        "goal": (8, 8),
        "blocked": {(4, y) for y in range(10)}
    },
    {
        "name": "Start Equals Goal",
        "start": (5, 5),
        "goal": (5, 5),
        "blocked": set()
    }
]

for scenario in scenarios:
    print("\nScenario:", scenario["name"])

    for name, algorithm in [
        ("BFS", bfs),
        ("A*", astar)
    ]:
        path, explored = algorithm(
            scenario["start"],
            scenario["goal"],
            scenario["blocked"],
            10,
            10
        )

        steps = len(path) - 1 if path else "No path"

        print(
            f"{name}: Steps={steps}, "
            f"Explored={explored}"
        )

    print("-" * 40)
