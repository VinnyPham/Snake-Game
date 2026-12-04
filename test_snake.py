"""
test_snake.py - Quick checks for the game engine and Q-learning agent.

Run with:  python -m pytest test_snake.py      (or)   python test_snake.py
"""

from q_agent import QLearningAgent, run_episode
from snake_game import Action, Direction, Point, SnakeGame


def test_reset_state():
    g = SnakeGame(10, 10, seed=1)
    assert len(g.snake) == 3 and g.direction == Direction.RIGHT
    assert g.food not in g.snake and not g.game_over


def test_wall_death():
    g = SnakeGame(10, 10, seed=1)
    for _ in range(20):
        r, done, _ = g.step(Action.STRAIGHT)
        if done:
            break
    assert done and r == -10 and g.death_reason == "wall"


def test_eating_grows_and_rewards():
    g = SnakeGame(10, 10, seed=1)
    g.food = g.next_cell(g.direction)
    r, done, score = g.step(Action.STRAIGHT)
    assert r == 10 and score == 1 and len(g.snake) == 4 and not done


def test_self_collision():
    g = SnakeGame(10, 10, seed=1)
    g.snake.clear()   # build a curled-up snake by hand
    body = [Point(5, 5), Point(4, 5), Point(4, 6), Point(5, 6), Point(6, 6)]
    g.snake.extend(body)
    g._body_set = set(body)
    g.direction = Direction.RIGHT
    g.food = Point(0, 0)
    # turning right (down) from (5,5) hits (5,6) which is body
    r, done, _ = g.step(Action.RIGHT)
    assert done and g.death_reason == "self"


def test_moving_into_tail_is_safe():
    g = SnakeGame(10, 10, seed=1)
    g.snake.clear()
    body = [Point(5, 5), Point(5, 6), Point(4, 6), Point(4, 5)]  # tail at (4,5)
    g.snake.extend(body)
    g._body_set = set(body)
    g.direction = Direction.UP
    g.food = Point(0, 0)
    r, done, _ = g.step(Action.LEFT)   # UP -> LEFT, into old tail cell
    assert not done and g.head == Point(4, 5) and len(g.snake) == 4


def test_state_has_11_booleans():
    s = SnakeGame(10, 10, seed=1).get_state()
    assert len(s) == 11 and all(v in (0, 1) for v in s)
    assert sum(s[3:7]) == 1       # exactly one direction


def test_action_for_direction():
    g = SnakeGame(10, 10)
    assert g.action_for_direction(Direction.RIGHT) == Action.STRAIGHT
    assert g.action_for_direction(Direction.DOWN) == Action.RIGHT
    assert g.action_for_direction(Direction.UP) == Action.LEFT
    assert g.action_for_direction(Direction.LEFT) == Action.STRAIGHT  # no reversing


def test_q_update_math():
    a = QLearningAgent(alpha=0.5, gamma=0.9)
    s, s2 = (0,) * 11, (1,) * 11
    a.q[s2] = [2.0, 0.0, 0.0]
    a.update(s, 0, 10.0, s2, done=False)
    assert abs(a.q[s][0] - 0.5 * (10 + 0.9 * 2.0)) < 1e-9


def test_agent_learns(tmp_path=None):
    g = SnakeGame(15, 15, seed=0)
    a = QLearningAgent(seed=0, epsilon_decay=0.99)
    for _ in range(400):
        run_episode(g, a)
        a.decay_epsilon()
    scores = [run_episode(g, a, learn=False)[0] for _ in range(30)]
    assert sum(scores) / len(scores) > 3, scores


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
