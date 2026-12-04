"""
logic_agent.py - Propositional-logic agent for AI Snake.

Author: Hoang Nguyen

Each turn the agent:
  1. Reads the board and sets the percept symbols to True or False
     (DangerAhead, FoodLeft, TrapRight, ...).
  2. Runs forward chaining on the rules to infer which moves are safe
     (SafeStraight, SafeLeft, SafeRight).
  3. Checks the action rules in order and does the first one that fires.

Rules (in AIMA notation):
  ¬DangerAhead ∧ ¬TrapAhead  ⇒ SafeStraight
  ¬DangerLeft  ∧ ¬TrapLeft   ⇒ SafeLeft
  ¬DangerRight ∧ ¬TrapRight  ⇒ SafeRight
  FoodAhead ∧ SafeStraight   ⇒ GoStraight
  FoodLeft  ∧ SafeLeft       ⇒ TurnLeft
  FoodRight ∧ SafeRight      ⇒ TurnRight
  SafeStraight               ⇒ GoStraight
  SafeLeft                   ⇒ TurnLeft
  SafeRight                  ⇒ TurnRight

TrapX means "moving that way leaves fewer free cells than the snake's
length", so the snake would get stuck. The basic agent turns the trap
check off (all Trap symbols are False), which lets us compare both.

Teammates: safe_actions(game) can also be used as a safety check for
the BFS and A* agents, so they never move into danger or a trap.
"""

from snake_game import Action, Point, SnakeGame


# Rules that infer safe moves: (list of premises, conclusion).
# A premise is (symbol, value it must have).
SAFETY_RULES = [
    ([("DangerAhead", False), ("TrapAhead", False)], "SafeStraight"),
    ([("DangerLeft", False), ("TrapLeft", False)], "SafeLeft"),
    ([("DangerRight", False), ("TrapRight", False)], "SafeRight"),
]

# Rules that pick an action, checked from top to bottom.
ACTION_RULES = [
    ([("FoodAhead", True), ("SafeStraight", True)], "GoStraight"),
    ([("FoodLeft", True), ("SafeLeft", True)], "TurnLeft"),
    ([("FoodRight", True), ("SafeRight", True)], "TurnRight"),
    ([("SafeStraight", True)], "GoStraight"),
    ([("SafeLeft", True)], "TurnLeft"),
    ([("SafeRight", True)], "TurnRight"),
]

# Action symbol -> game action.
ACTION_OF = {
    "GoStraight": Action.STRAIGHT,
    "TurnLeft": Action.LEFT,
    "TurnRight": Action.RIGHT,
}


# Count free cells reachable from start (flood fill).
def count_free_cells(game, start, limit):
    seen = set()
    seen.add(start)
    todo = [start]
    while len(todo) > 0 and len(seen) < limit:
        cell = todo.pop()
        for nxt in game.free_neighbors(cell):
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return len(seen)


# True if moving into cell would trap the snake in a small space.
def is_trap(game, cell):
    length = len(game.snake)
    # Pretend the head moved there, so that cell counts as body.
    was_body = cell in game._body_set
    game._body_set.add(cell)
    free = count_free_cells(game, cell, length + 1)
    # Put the board back the way it was.
    if not was_body:
        game._body_set.discard(cell)
    # The cell itself is counted, so compare against length + 1.
    return free < length + 1


# True if the food is in front of the snake when facing direction d.
def food_toward(head, food, d):
    dx = food.x - head.x
    dy = food.y - head.y
    return dx * d.dx + dy * d.dy > 0


# Build the percept symbols for the current board.
def make_percepts(game, use_trap_check=True):
    head = game.head
    food = game.food
    if food is None:
        food = head

    # Directions for straight, left and right.
    dir_ahead = game.direction_after(Action.STRAIGHT)
    dir_left = game.direction_after(Action.LEFT)
    dir_right = game.direction_after(Action.RIGHT)

    # The cell the head would move into for each choice.
    cell_ahead = game.next_cell(dir_ahead)
    cell_left = game.next_cell(dir_left)
    cell_right = game.next_cell(dir_right)

    kb = {}
    # Danger = wall or body in that cell.
    kb["DangerAhead"] = game.is_collision(cell_ahead)
    kb["DangerLeft"] = game.is_collision(cell_left)
    kb["DangerRight"] = game.is_collision(cell_right)

    # Food direction relative to the snake's heading.
    kb["FoodAhead"] = food_toward(head, food, dir_ahead)
    kb["FoodLeft"] = food_toward(head, food, dir_left)
    kb["FoodRight"] = food_toward(head, food, dir_right)

    # Trap = a safe cell that leads into a dead end.
    kb["TrapAhead"] = False
    kb["TrapLeft"] = False
    kb["TrapRight"] = False
    if use_trap_check:
        if not kb["DangerAhead"]:
            kb["TrapAhead"] = is_trap(game, cell_ahead)
        if not kb["DangerLeft"]:
            kb["TrapLeft"] = is_trap(game, cell_left)
        if not kb["DangerRight"]:
            kb["TrapRight"] = is_trap(game, cell_right)
    return kb


# True if every premise of a rule holds in the knowledge base.
def rule_holds(kb, premises):
    for symbol, value in premises:
        if kb.get(symbol, False) != value:
            return False
    return True


# Forward chaining: add conclusions until nothing new can be inferred.
def forward_chain(kb, rules):
    changed = True
    while changed:
        changed = False
        for premises, conclusion in rules:
            if not kb.get(conclusion, False) and rule_holds(kb, premises):
                kb[conclusion] = True
                changed = True
    return kb


# Return the list of safe actions (used by other agents as a safety check).
def safe_actions(game, use_trap_check=True):
    kb = forward_chain(make_percepts(game, use_trap_check), SAFETY_RULES)
    result = []
    if kb.get("SafeStraight", False):
        result.append(Action.STRAIGHT)
    if kb.get("SafeLeft", False):
        result.append(Action.LEFT)
    if kb.get("SafeRight", False):
        result.append(Action.RIGHT)
    return result


# Turn a rule into readable text, e.g. "FoodLeft ∧ SafeLeft ⇒ TurnLeft".
def rule_to_text(premises, conclusion):
    parts = []
    for symbol, value in premises:
        if value:
            parts.append(symbol)
        else:
            parts.append("¬" + symbol)
    return " ∧ ".join(parts) + " ⇒ " + conclusion


class LogicAgent:
    """Rule-based agent. Same interface as the other agents: get_action(game)."""

    def __init__(self, use_trap_check=True):
        self.use_trap_check = use_trap_check
        if use_trap_check:
            self.name = "Logic + trap check"
        else:
            self.name = "Logic (basic)"
        self.last_rule = ""   # rule used on the last move (for the demo)

    # Pick a move with the rules.
    def get_action(self, game):
        # 1. Percepts -> knowledge base.
        kb = make_percepts(game, self.use_trap_check)
        # 2. Infer which moves are safe.
        forward_chain(kb, SAFETY_RULES)
        # 3. First action rule that fires wins.
        for premises, conclusion in ACTION_RULES:
            if rule_holds(kb, premises):
                self.last_rule = rule_to_text(premises, conclusion)
                return ACTION_OF[conclusion]

        # 4. No safe move with the trap check: ignore traps, avoid walls/body.
        if self.use_trap_check:
            kb = forward_chain(make_percepts(game, False), SAFETY_RULES)
            for premises, conclusion in ACTION_RULES:
                if rule_holds(kb, premises):
                    self.last_rule = "(no trap-free move) " + rule_to_text(premises, conclusion)
                    return ACTION_OF[conclusion]

        # 5. Every move is deadly: keep going straight.
        self.last_rule = "no safe move"
        return Action.STRAIGHT


if __name__ == "__main__":
    # Quick demo: play one game and print the first few rules used.
    game = SnakeGame(20, 20, seed=1)
    agent = LogicAgent()
    while not game.game_over:
        action = agent.get_action(game)
        if game.steps < 10:
            print("step", game.steps, ":", agent.last_rule)
        game.step(action)
    print("Score:", game.score, " Steps:", game.steps, " Died from:", game.death_reason)
