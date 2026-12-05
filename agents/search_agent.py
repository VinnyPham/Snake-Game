
from snake_game import Action, Direction
from agents.bfs import bfs
from agents.astar import astar


class SearchAgent:
    def __init__(self, algorithm, name):
        self.algorithm = algorithm
        self.name = name
        self.cells_explored = 0

    def get_action(self, game):
        if game.food is None:
            return Action.STRAIGHT

        start = tuple(game.head)
        goal = tuple(game.food)
        blocked = set(game.body[1:])

        path, explored = self.algorithm(
            start,
            goal,
            blocked,
            game.width,
            game.height
        )

        self.cells_explored += explored

        if len(path) > 1:
            next_x, next_y = path[1]

            dx = next_x - start[0]
            dy = next_y - start[1]

            direction = Direction((dx, dy))

            for action in Action:
                if game.direction_after(action) == direction:
                    return action

        # Fallback: choose a legal move when no path exists.
        for action in Action:
            direction = game.direction_after(action)
            next_cell = game.next_cell(direction)

            if not game.is_collision(
                next_cell,
                ignore_tail=(next_cell != game.food)
            ):
                return action

        return Action.STRAIGHT


class BFSAgent(SearchAgent):
    def __init__(self):
        super().__init__(bfs, "BFS")


class AStarAgent(SearchAgent):
    def __init__(self):
        super().__init__(astar, "A*")
