"""
snake_game.py - Core Snake game engine for the AI Snake project.

Author: Vinny Pham

This module has NO Pygame dependency, so it can run headless at full speed
for Q-learning training and for the evaluation scripts. The Pygame window
lives in display.py and just draws whatever state this engine is in.

Shared interface for all agents (Q-learning, BFS, A*, logic):
    game = SnakeGame(width=20, height=20, seed=0)
    game.reset()
    while not game.game_over:
        action = agent.get_action(game)      # one of Action.STRAIGHT / RIGHT / LEFT
        reward, done, score = game.step(action)

Search agents that plan in absolute directions (UP/DOWN/LEFT/RIGHT) can use
`game.action_for_direction(Direction.UP)` to convert to a relative action, or
`game.next_cell(direction)` / `game.is_collision(point)` to check moves.
"""

from __future__ import annotations

import random
from collections import deque
from enum import Enum, IntEnum
from typing import List, NamedTuple, Optional, Tuple


class Point(NamedTuple):
    x: int
    y: int


class Direction(Enum):
    RIGHT = (1, 0)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    UP = (0, -1)

    @property
    def dx(self) -> int:
        return self.value[0]

    @property
    def dy(self) -> int:
        return self.value[1]


# Clockwise order, used to turn left/right relative to the current heading.
CLOCKWISE = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]


class Action(IntEnum):
    """Relative actions (from the snake's point of view)."""
    STRAIGHT = 0
    RIGHT = 1   # turn clockwise
    LEFT = 2    # turn counter-clockwise


# Rewards from the proposal: +10 for food, -10 for dying.
REWARD_FOOD = 10.0
REWARD_DEATH = -10.0
REWARD_STEP = 0.0


class SnakeGame:
    """Grid-based Snake game.

    Coordinates are grid cells: (0, 0) is the top-left, x grows right,
    y grows down. The snake is a deque with the head at index 0.
    """

    def __init__(self, width: int = 20, height: int = 20,
                 seed: Optional[int] = None,
                 max_steps_without_food: Optional[int] = None):
        if width < 5 or height < 5:
            raise ValueError("Board must be at least 5x5")
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        # Prevents an agent from looping forever without eating.
        # Default: 100 * snake length, a common choice for Snake RL.
        self.max_steps_without_food = max_steps_without_food
        self.reset()

    # ------------------------------------------------------------------ #
    # Game lifecycle
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        cx, cy = self.width // 2, self.height // 2
        self.direction: Direction = Direction.RIGHT
        self.snake: deque[Point] = deque([
            Point(cx, cy), Point(cx - 1, cy), Point(cx - 2, cy)
        ])
        self._body_set = set(self.snake)
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.game_over = False
        self.death_reason: Optional[str] = None
        self.food: Optional[Point] = None
        self._place_food()

    def _place_food(self) -> None:
        free = [Point(x, y)
                for x in range(self.width) for y in range(self.height)
                if Point(x, y) not in self._body_set]
        if not free:            # snake fills the board: the game is won
            self.food = None
            self.game_over = True
            self.death_reason = "board_full"
            return
        self.food = self.rng.choice(free)

    def step(self, action: int) -> Tuple[float, bool, int]:
        """Advance one tick.

        Args:
            action: Action.STRAIGHT, Action.RIGHT or Action.LEFT (or 0/1/2).
        Returns:
            (reward, done, score)
        """
        if self.game_over:
            return 0.0, True, self.score

        self.direction = self._turn(self.direction, Action(action))
        new_head = self.next_cell(self.direction)
        self.steps += 1
        self.steps_since_food += 1

        # Moving into the tail cell is legal because the tail moves away,
        # unless we are about to eat (then the tail stays).
        will_eat = new_head == self.food
        if self.is_collision(new_head, ignore_tail=not will_eat):
            self.game_over = True
            self.death_reason = "wall" if self._out_of_bounds(new_head) else "self"
            return REWARD_DEATH, True, self.score

        limit = self.max_steps_without_food or 100 * len(self.snake)
        if self.steps_since_food > limit:
            self.game_over = True
            self.death_reason = "starved"
            return REWARD_DEATH, True, self.score

        self.snake.appendleft(new_head)
        self._body_set.add(new_head)

        if will_eat:
            self.score += 1
            self.steps_since_food = 0
            self._place_food()
            return REWARD_FOOD, self.game_over, self.score

        tail = self.snake.pop()
        if tail != new_head:     # head may have moved into the old tail cell
            self._body_set.discard(tail)
        return REWARD_STEP, False, self.score

    # ------------------------------------------------------------------ #
    # Helpers shared with other agents
    # ------------------------------------------------------------------ #
    @property
    def head(self) -> Point:
        return self.snake[0]

    @property
    def body(self) -> List[Point]:
        return list(self.snake)

    def _out_of_bounds(self, p: Point) -> bool:
        return not (0 <= p.x < self.width and 0 <= p.y < self.height)

    def is_collision(self, p: Point, ignore_tail: bool = True) -> bool:
        """True if moving the head to `p` would kill the snake."""
        if self._out_of_bounds(p):
            return True
        if p in self._body_set:
            if ignore_tail and p == self.snake[-1] and len(self.snake) > 1:
                return False
            return True
        return False

    def next_cell(self, direction: Direction, start: Optional[Point] = None) -> Point:
        start = start or self.head
        return Point(start.x + direction.dx, start.y + direction.dy)

    @staticmethod
    def _turn(direction: Direction, action: Action) -> Direction:
        idx = CLOCKWISE.index(direction)
        if action == Action.RIGHT:
            return CLOCKWISE[(idx + 1) % 4]
        if action == Action.LEFT:
            return CLOCKWISE[(idx - 1) % 4]
        return direction

    def direction_after(self, action: int) -> Direction:
        return self._turn(self.direction, Action(action))

    def action_for_direction(self, target: Direction) -> Action:
        """Convert an absolute direction into a relative action.

        Reversing (180 degrees) is impossible in Snake; in that case we
        return STRAIGHT so the caller never kills the snake by reversing.
        """
        for a in Action:
            if self._turn(self.direction, a) == target:
                return a
        return Action.STRAIGHT

    def free_neighbors(self, p: Point) -> List[Point]:
        """Grid neighbours of `p` that are not walls or body (for BFS/A*)."""
        out = []
        for d in CLOCKWISE:
            q = Point(p.x + d.dx, p.y + d.dy)
            if not self.is_collision(q):
                out.append(q)
        return out

    # ------------------------------------------------------------------ #
    # State for Q-learning (11 booleans, as in the proposal)
    # ------------------------------------------------------------------ #
    def get_state(self) -> Tuple[int, ...]:
        """11 true/false features:

        [danger_straight, danger_right, danger_left,
         dir_left, dir_right, dir_up, dir_down,
         food_left, food_right, food_up, food_down]
        """
        head, d = self.head, self.direction
        danger_straight = self.is_collision(self.next_cell(d))
        danger_right = self.is_collision(self.next_cell(self._turn(d, Action.RIGHT)))
        danger_left = self.is_collision(self.next_cell(self._turn(d, Action.LEFT)))
        food = self.food or head
        return (
            int(danger_straight), int(danger_right), int(danger_left),
            int(d == Direction.LEFT), int(d == Direction.RIGHT),
            int(d == Direction.UP), int(d == Direction.DOWN),
            int(food.x < head.x), int(food.x > head.x),
            int(food.y < head.y), int(food.y > head.y),
        )


STATE_LABELS = [
    "danger_straight", "danger_right", "danger_left",
    "dir_left", "dir_right", "dir_up", "dir_down",
    "food_left", "food_right", "food_up", "food_down",
]
