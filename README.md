# R36S RL Project

## Setup on Mac:
1. Run all the above commands to create project
2. Copy r36s-rl-project folder to R36S SD card

## Setup on R36S:
1. Open XFCE terminal
2. cd r36s-rl-project
3. python3 scripts/install_deps.py
4. python3 run.py train
5. python3 run.py test

## Files:
- src/grid_env.py - Grid world environment
- src/q_agent.py - Q-learning agent
- src/train.py - Training and testing
- run.py - Main runner
- deps/ - Offline dependencies
