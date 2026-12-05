"""
test_logic.py - Checks for the logic agent and the evaluation script.

Author: Hoang Nguyen

Run with:  python -m pytest test_logic.py      (or)   python test_logic.py
"""

from evaluate import RandomAgent, play_one_game, summarize
from logic_agent import (ACTION_RULES, LogicAgent, forward_chain, is_trap,
                         make_percepts, safe_actions, SAFETY_RULES)
from snake_game import Action, Direction, Point, SnakeGame


# Put a hand-made snake on the board.
def set_snake(game, cells, direction, food):
    game.snake.clear()
    game.snake.extend(cells)
    game._body_set = set(cells)
    game.direction = direction
    game.food = food


def test_forward_chaining_infers_safe():
    kb = {"DangerAhead": False, "TrapAhead": False,
          "DangerLeft": True, "TrapLeft": False,
          "DangerRight": False, "TrapRight": True}
    forward_chain(kb, SAFETY_RULES)
    assert kb["SafeStraight"] and not kb.get("SafeLeft") and not kb.get("SafeRight")


def test_goes_toward_food():
    g = SnakeGame(10, 10, seed=1)
    set_snake(g, [Point(5, 5), Point(4, 5), Point(3, 5)], Direction.RIGHT, Point(5, 1))
    # Food is up, which is LEFT of a snake heading right.
    assert LogicAgent().get_action(g) == Action.LEFT


def test_avoids_wall():
    g = SnakeGame(10, 10, seed=1)
    set_snake(g, [Point(9, 5), Point(8, 5), Point(7, 5)], Direction.RIGHT, Point(9, 9))
    # Straight is the wall; food is down = RIGHT turn.
    assert LogicAgent().get_action(g) == Action.RIGHT
    assert Action.STRAIGHT not in safe_actions(g)


def test_trap_detected():
    g = SnakeGame(10, 10, seed=1)
    # Body walls off the (0,0) corner, so it is a 1-cell pocket.
    body = [Point(1, 0), Point(2, 0), Point(2, 1), Point(1, 1), Point(0, 1),
            Point(0, 2), Point(1, 2), Point(2, 2)]
    set_snake(g, body, Direction.LEFT, Point(9, 9))
    assert is_trap(g, Point(0, 0))
    assert g._body_set == set(body)      # board is put back after the check


def test_percepts_are_booleans():
    kb = make_percepts(SnakeGame(10, 10, seed=3))
    for value in kb.values():
        assert value in (True, False)


def test_every_action_rule_has_known_action():
    for premises, conclusion in ACTION_RULES:
        assert conclusion in ("GoStraight", "TurnLeft", "TurnRight")


def test_logic_beats_random():
    logic = [play_one_game(LogicAgent(False), 50 + i, 15, 15)["score"] for i in range(10)]
    rand = [play_one_game(RandomAgent(), 50 + i, 15, 15)["score"] for i in range(10)]
    assert sum(logic) > sum(rand) + 50


def test_summary_counts():
    rows = [{"agent": "A", "score": 2, "steps": 10, "death": "wall", "ms_per_move": 0.1},
            {"agent": "A", "score": 4, "steps": 30, "death": "self", "ms_per_move": 0.1}]
    s = summarize(rows)[0]
    assert s["avg_score"] == 3 and s["best_score"] == 4 and s["avg_steps"] == 20
    assert s["died_wall"] == 1 and s["died_self"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
