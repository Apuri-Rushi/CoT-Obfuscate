"""Milestone 5: PPO-based adaptive traffic shaping (decisions D41-D46).

Modules
-------
actions      discrete action table mapped onto the approved M3/M4 mechanism levels (D42)
observation  causal observation vector (28 values) and its training-only normaliser (D43)
shaping      policy-driven shaping of a trace through ``TrafficReplay`` (one code path for
             training episodes, rollouts and evaluation)
reward       budget-constrained reward components (D44)
proxy        training-only, cross-fitted Random Forest proxy attacker (D45)
data         training/validation blocks and reward windows from the processed dataset
environment  Gymnasium environment (D41)
"""
