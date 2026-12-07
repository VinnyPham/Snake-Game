AI SNAKE - CPSC 481 Artificial Intelligence, Fall 2026
Team: Vinny Pham, Hoang Nguyen, Elnaz Vakili
 
AI agents that play Snake on their own. We compare a propositional-logic
agent, a Q-learning agent, BFS and A* search agents, and a random baseline.
 
 
1. SYSTEM REQUIREMENTS
----------------------
- OS: Windows 10/11, macOS or Linux
- Python 3.10 or newer (tested with Python 3.12 and 3.13)
- Libraries (listed in requirements.txt):
    pygame 2.5 or newer      (game window)
    matplotlib 3.7 or newer  (charts)
- Everything else uses the Python standard library.
- No login, credentials, environment variables or internet connection needed.
 
 
2. INSTALLATION
---------------
Step 1. Unzip the project and open a terminal in the project folder
        (the folder that contains this README.txt).
 
Step 2. (Optional) Create a virtual environment:
            Windows:        python -m venv venv
                            venv\Scripts\activate
            macOS / Linux:  python3 -m venv venv
                            source venv/bin/activate
 
Step 3. Install the libraries:
            pip install -r requirements.txt
 
Note: on macOS / Linux, type "python3" instead of "python" in every
command below if "python" is not found.
 
 
3. RUNNING THE APPLICATION
--------------------------
The trained Q-table is already included (results/q_table.json), so no
training is needed before running.
 
Watch an agent play (opens a Pygame window):
    python play.py logic          Logic agent with trap check
    python play.py logic-basic    Logic agent without trap check
    python play.py q              Q-learning agent
    python play.py bfs            BFS search agent
    python play.py astar          A* search agent
    python play.py random         Random baseline
    python play.py human          Play yourself with the arrow keys
 
Options: --games N (default 5), --fps N (speed, default 15)
    Example: python play.py logic --games 1 --fps 30
Keys while watching: SPACE pause, UP/DOWN change speed, ESC quit.
 
Compare all agents (100 games each, about 1 minute, no window):
    python evaluate.py
    Results are saved in results/evaluation/:
        summary.csv, games.csv and the comparison charts (.png)
 
Other commands:
    python logic_agent.py         One game, prints the logic rules used
    python train_q.py             Retrain the Q-learning agent (about 10 s)
    python tune_q.py              Tune Q-learning parameters (several minutes)
    python compare_algorithms.py  BFS vs A*: path length, cells explored, time
    python test_scenarios.py      BFS and A* on different obstacle layouts
 
 
4. TESTS
--------
    python test_snake.py      Game engine and Q-learning agent
    python test_logic.py      Logic agent and evaluation
    python test_bfs.py        BFS
    python test_astar.py      A*
 
 
5. FILES
--------
snake_game.py         Game engine (no window, runs fast for training/evaluation)
display.py            Pygame window that draws the game
play.py               Watch any agent play, or play yourself
q_agent.py            Q-learning agent (Q-table, epsilon-greedy)
train_q.py            Trains the Q-learning agent, saves results/q_table.json
tune_q.py             Grid search over alpha, gamma and epsilon decay
logic_agent.py        Propositional-logic agent (forward chaining + trap check)
agents/bfs.py         Breadth-First Search
agents/astar.py       A* Search with Manhattan distance
agents/search_agent.py  Connects BFS and A* to the game
evaluate.py           Runs every agent on the same 100 games, saves results
charts.py             Draws the comparison charts
compare_algorithms.py, test_scenarios.py   BFS vs A* experiments
test_*.py             Tests
results/              Trained Q-table, training logs, evaluation results
 
 
6. RESULTS (100 games per agent, 20x20 board)
---------------------------------------------
Agent                Avg score   Best   Avg steps
Logic + trap check     71.04      111     1579
A*                     65.67       98     1053
BFS                    60.23      100      962
Logic (basic)          28.08       55      430
Q-learning             23.91       53      386
Random                  0.15        2       75
 
