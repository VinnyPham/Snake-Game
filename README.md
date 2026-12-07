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

## BFS and A* Search Agents

Contributor: Elnaz Vakili

### Implementation
- Breadth-First Search (BFS) was implemented.
- A* Search employing Manhattan distance was implemented.
- The same Snake game engine was incorporated into both agents.
- Automatic pathfinding and collision avoidance were added.
- Algorithm comparison and scenario testing have been developed.

### Run the Agents

```bash
python play.py bfs
python play.py astar
```

### Run the Tests

```bash
python test_bfs.py
python test_astar.py
python compare_algorithms.py
python test_scenarios.py
python test_snake.py
```

### Algorithm Performance

| Metric | BFS | A* |
|---|---:|---:|
| Path length | 6 | 6 |
| Cells explored | 37 | 7 |

In this test, A* found the same shortest path while exploring 81.1% fewer cells as BFS.

### Scenario Testing

| Scenario | BFS Steps | A* Steps |
|---|---:|---:|
| Open Grid | 18 | 18 |
| Obstacle Wall | 16 | 16 |
| No Available Path | No path | No path |
| Start Equals Goal | 0 | 0 |

The Pygame interface successfully tested both agents. After integration, all nine of the current regression tests were successful.

### Environment

- Python 3.12.16
- Pygame 2.6.1

### Limitations

Following each move, both search agents recalculate their routes.
When a path is unavailable, they employ backup motions and treat the existing snake body as an impediment.
This does not certain that you will survive every situation.

## Logic Agent, Evaluation and Comparison Charts

Contributor: Hoang Nguyen

| File | What it does |
|---|---|
| `logic_agent.py` | Propositional-logic agent. Sets percept symbols (DangerAhead, FoodLeft, TrapRight, ...), infers SafeStraight/SafeLeft/SafeRight by forward chaining, then fires the first action rule that holds. `safe_actions(game)` can be used as a safety check by other agents. |
| `evaluate.py` | Plays every agent (Random, Logic, Q-learning, BFS, A*) on the same 100 games with the same seeds and saves `results/evaluation/games.csv` and `summary.csv`. |
| `charts.py` | Makes the comparison charts in `results/evaluation/` (average/best score, score spread, steps survived, how games ended, and a one-page overview). |
| `test_logic.py` | Tests for the logic agent and the evaluation summary. |

```bash
python play.py logic          # watch the logic agent (with trap check)
python play.py logic-basic    # watch the logic agent without trap check
python logic_agent.py         # one game, prints the rules it used
python evaluate.py            # compare all agents + charts (about 50 s)
python charts.py              # redraw charts from games.csv
python test_logic.py          # tests
```

### Results

100 games per agent on a 20x20 board, same seeds for every agent:

| Agent | Avg score | Best | Avg steps | ms per move |
|---|---:|---:|---:|---:|
| Logic + trap check | 71.04 | 111 | 1579 | 0.19 |
| A* | 65.67 | 98 | 1053 | 0.07 |
| BFS | 60.23 | 100 | 962 | 0.12 |
| Logic (basic) | 28.08 | 55 | 430 | 0.02 |
| Q-learning | 23.91 | 53 | 386 | 0.01 |
| Random | 0.15 | 2 | 75 | 0.003 |
