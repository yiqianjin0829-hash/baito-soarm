#!/bin/bash
# unitree_rl_lab on this PC: Isaac Sim 5.1 / Isaac Lab 2.3 from the leisaac conda env, without installing
# anything into it. rsl_rl 3.0.1 + tensordict 0.8.3 live in ~/work/rl_pydeps (torch stays 2.7.0+cu128).
#   bash ~/work/run_g1.sh list_envs.py
#   bash ~/work/run_g1.sh train.py --headless --task Unitree-G1-29dof-Velocity --num_envs 512 --max_iterations 300
#   bash ~/work/run_g1.sh play.py --task Unitree-G1-29dof-Velocity --num_envs 16
# Logs: ~/work/humanoid-isaac-ros2/unitree/unitree_rl_lab/logs/rsl_rl/unitree_g1_29dof_velocity/
U=$HOME/work/humanoid-isaac-ros2/unitree/unitree_rl_lab
export ISAAC_PY=$HOME/miniforge3/envs/leisaac/bin/python
export PYTHONPATH=$HOME/work/rl_pydeps:$U/source/unitree_rl_lab${PYTHONPATH:+:$PYTHONPATH}
exec bash "$U/scripts/rsl_rl/run_rl.sh" "$@"
