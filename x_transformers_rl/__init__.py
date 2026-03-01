"""
x_transformers_rl - Reinforcement learning with transformer-based world models.

This package combines transformer-based world models with Proximal Policy
Optimization (PPO) actor-critic training. It exposes two primary classes:

- **Learner**: The training orchestrator that manages the RL training loop,
  coordinating environment interaction, trajectory collection, and PPO
  parameter updates across the world model and actor-critic networks.

- **Agent**: The RL agent that pairs a transformer world model with an
  actor-critic head. The world model encodes observations into latent
  representations, while the actor-critic produces action distributions
  (policy) and value estimates used for PPO-based learning.
"""

# Import the two public classes from the core implementation module.
# The module shares the same name as the package (x_transformers_rl.py),
# which is a common pattern for keeping the public API minimal while
# housing all implementation details in a single file.
from x_transformers_rl.x_transformers_rl import (
    Learner,   # Training orchestrator: runs the PPO training loop
    Agent      # RL agent: transformer world model + actor-critic policy/value heads
)
