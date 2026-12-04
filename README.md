This part covers the Snake game, the Pygame display and the Q-learning agent (training, tuning and learning curves).

## Files
| File | What it does |
|---|---|
| `snake_game.py` | Game engine (no Pygame, so it runs fast for training and evaluation). Rewards are +10 for food and -10 for dying. Also builds the 11-boolean state. |
| `display.py` | Pygame window. `watch()` lets you watch any agent play, and `play_human()` lets you play with the arrow keys. |
| `q_agent.py` | Q-learning agent with a Q-table, epsilon-greedy exploration, and save/load. |
| `train_q.py` | Trains the agent. Saves `results/q_table.json`, `training_log.csv` and `learning_curve.png`. |
| `tune_q.py` | Grid search over alpha, gamma and epsilon decay. Saves `results/tuning/`. |
| `play.py` | Watch the trained agent, a random baseline, or play yourself. |
| `test_snake.py` | Tests for the game and the agent. |

## Run
```bash
pip install -r requirements.txt
python test_snake.py          # tests
python train_q.py             # train (about 10 s for 3000 games)
python tune_q.py              # tune (takes several minutes)
python play.py q              # watch the trained agent
python play.py human          # play yourself
```