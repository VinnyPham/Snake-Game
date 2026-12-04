# AI Snake

CPSC 481 project: a Snake game played by AI agents. We compare a propositional-logic agent, a Q-learning agent, BFS and A* search agents, and a random baseline.

## Snake game and Q-learning agent

This part covers the Snake game, the Pygame display and the Q-learning agent (training, tuning and learning curves).

| File | What it does |
|---|---|
| `snake_game.py` | Game engine (no Pygame, so it runs fast for training and evaluation). Rewards are +10 for food and -10 for dying. Also builds the 11-boolean state. |
| `display.py` | Pygame window. `watch()` lets you watch any agent play, and `play_human()` lets you play with the arrow keys. |
| `q_agent.py` | Q-learning agent with a Q-table, epsilon-greedy exploration, and save/load. |
| `train_q.py` | Trains the agent. Saves `results/q_table.json`, `training_log.csv` and `learning_curve.png`. |
| `tune_q.py` | Grid search over alpha, gamma and epsilon decay. Saves `results/tuning/`. |
| `play.py` | Watch the trained agent, a random baseline, or play yourself. |
| `test_snake.py` | Tests for the game and the agent. |

```bash
pip install -r requirements.txt
python test_snake.py          # tests
python train_q.py             # train (about 10 s for 3000 games)
python tune_q.py              # tune (takes several minutes)
python play.py q              # watch the trained agent
python play.py human          # play yourself
```

## Logic agent, evaluation and comparison charts

| File | What it does |
|---|---|
| `logic_agent.py` | Propositional-logic agent. Sets percept symbols (DangerAhead, FoodLeft, TrapRight, ...), infers SafeStraight/SafeLeft/SafeRight by forward chaining, then fires the first action rule that holds. `safe_actions(game)` can be used as a safety check by the BFS and A* agents. |
| `evaluate.py` | Plays every agent on the same 100 games (same seeds) and saves `results/evaluation/games.csv` and `summary.csv`. BFS and A* are added automatically once `search_agents.py` has `BFSAgent` and `AStarAgent`. |
| `charts.py` | Makes the comparison charts in `results/evaluation/` (average/best score, score spread, steps survived, how games ended, and a one-page overview). |
| `test_logic.py` | Tests for the logic agent and the evaluation summary. |

```bash
python logic_agent.py         # one game, prints the rules it used
python evaluate.py            # compare all agents + charts (about 30 s)
python charts.py              # redraw charts from games.csv
python test_logic.py          # tests
```

## Results

100 games per agent on a 20x20 board:

| Agent | Avg score | Best | Avg steps |
|---|---|---|---|
| Logic + trap check | 71.04 | 111 | 1579 |
| Logic (basic) | 28.08 | 55 | 430 |
| Q-learning | 23.91 | 53 | 386 |
| Random | 0.15 | 2 | 75 |
