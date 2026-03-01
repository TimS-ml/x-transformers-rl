# /// script
# dependencies = [
#   "gymnasium[box2d]>=1.0.0",
#   "moviepy>=1.0.3",
#   "x-transformers-rl",
# ]
# ///

"""
Training script for a Transformer-based RL agent on the LunarLander-v3 environment.

This script uses PEP 723 inline metadata (the ``# /// script`` block above) so it
can be run directly with ``uv run train_lander.py`` without a separate
requirements file.  The three dependencies are:

  - **gymnasium[box2d]** – provides the LunarLander-v3 environment (Box2D physics).
  - **moviepy** – required by Gymnasium's ``RecordVideo`` wrapper for encoding
    episode recordings to MP4.
  - **x-transformers-rl** – the library that supplies the ``Learner`` class, which
    bundles a world-model Transformer, an actor-critic head, PPO training, and
    optional evolutionary (genetic-algorithm) augmentation.

The training loop (``learner(env, 2500)``) runs for 2 500 environment steps,
collecting rollouts, computing PPO updates, and optionally evolving a latent
gene pool.  On the main Accelerate process a ``RecordVideo`` wrapper captures
periodic video of the agent's behaviour for visual inspection.
"""

# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------

import gymnasium as gym
from shutil import rmtree

# Toggle evolutionary training.  When True the learner maintains a population
# of latent "genes" that are evolved with a tournament-selection genetic
# algorithm alongside the gradient-based PPO updates.  Set to False here so
# the script runs a standard PPO-only training loop.
evolutionary = False

# LunarLander-v3 supports both discrete and continuous action spaces.
# Discrete uses four actions (do nothing, fire left, fire main, fire right).
# Continuous uses two real-valued throttle outputs.  Discrete is simpler and
# converges faster for this demonstration, so we leave this False.
continuous_actions = False

# Create the Gymnasium environment.
# - 'LunarLander-v3' is the latest version of the classic lunar lander task:
#   the agent must land a spacecraft between two flags on a landing pad.
# - render_mode='rgb_array' means frames are returned as NumPy arrays rather
#   than rendered to screen, which is required for video recording.
# - continuous=continuous_actions selects the action-space variant.
env = gym.make(
    'LunarLander-v3',
    render_mode = 'rgb_array',
    continuous = continuous_actions
)

# Observation space: an 8-dimensional vector containing x/y position,
# x/y velocity, angle, angular velocity, and two booleans for leg contact.
state_dim = env.observation_space.shape[0]

# For discrete actions we read the number of actions (4); for continuous
# actions we read the dimensionality of the action vector (2).
num_actions = env.action_space.n if not continuous_actions else env.action_space.shape[0]

# Clip the observed rewards to [-5, 5].  This stabilises training by
# preventing large reward spikes (e.g. crash penalties) from destabilising
# the value-function estimates.
reward_range = (-5, 5)

# When using continuous actions, clamp each action component to [-1, 1].
# Ignored in discrete mode but declared here for completeness.
continuous_actions_clamp = (-1., 1.)

# ---------------------------------------------------------------------------
# Learner – world-model actor-critic + PPO training wrapper
# ---------------------------------------------------------------------------

from x_transformers_rl import Learner

learner = Learner(
    # ---- Environment interface ------------------------------------------
    state_dim = state_dim,                          # Dimensionality of observation vectors (8 for LunarLander).
    num_actions = num_actions,                      # Number of discrete actions or continuous-action dimensions.
    continuous_actions = continuous_actions,         # Whether the action space is continuous.
    reward_range = reward_range,                    # Min/max for reward clipping/normalisation.
    continuous_actions_clamp = continuous_actions_clamp,  # Per-dimension clamp for continuous actions.

    # Squash continuous actions through tanh so the policy's raw output is
    # unconstrained while the environment always sees bounded actions.
    squash_continuous = True,

    # ---- Evolutionary settings ------------------------------------------
    # When `evolutionary=True` the learner augments PPO with a latent gene
    # pool that evolves via tournament selection.  The settings below
    # configure that pool.  Even when `evolutionary=False` these are
    # harmlessly ignored.
    evolutionary = evolutionary,

    # ---- PPO / rollout hyperparameters ----------------------------------
    batch_size = 8,                    # Mini-batch size for each PPO gradient step.
    num_episodes_per_update = 64,      # Number of complete episodes collected before
                                       # performing a PPO update.  Larger values give
                                       # lower-variance gradient estimates.

    # ---- Evolutionary schedule ------------------------------------------
    evolve_every = 5,                  # Run one evolutionary step every 5 PPO updates.
    evolve_after_step = 10,            # Delay evolution until step 10 so the value
                                       # function has time to produce meaningful
                                       # fitness signals.

    # Configuration for the latent gene pool used by evolutionary training.
    latent_gene_pool = dict(
        dim = 32,                      # Each gene is a 32-dimensional latent vector
                                       # concatenated to the observation.
        num_genes_per_island = 3,      # Island model: 3 genes per island reduces
                                       # premature convergence.
        num_selected = 2,              # Keep the top 2 genes (elitism) each generation.
        tournament_size = 2            # Tournament selection with k=2 balances
                                       # exploration and exploitation.
    ),

    # ---- World-model Transformer architecture ---------------------------
    # The world model is a causal Transformer that learns to predict future
    # states and rewards.  Its predictions are used to generate "imagined"
    # rollouts that augment the real experience.
    world_model = dict(
        depth = 4,                             # 4 Transformer layers – enough capacity
                                               # for the relatively simple LunarLander
                                               # dynamics without over-fitting.
        attn_gate_values = True,               # Gate attention values with a learned
                                               # scalar, improving training stability.
        add_value_residual = True,             # Add a residual connection from the
                                               # *value* branch of attention, following
                                               # recent residual-stream improvements.
        ff_relu_squared = True,                # Use ReLU² activation in feed-forward
                                               # layers for sharper, sparser features.
        learned_value_residual_mix = True,     # Learn the mixing coefficient for the
                                               # value residual instead of fixing it.
        attn_flash = True                      # Use Flash Attention for memory- and
                                               # speed-efficient attention computation.
    ),

    # ---- Agent / actor-critic head settings -----------------------------
    agent_kwargs = dict(
        actor_loss_weight = 0.5,               # Weight of the policy (actor) loss
                                               # relative to the value (critic) loss in
                                               # the combined PPO objective.  0.5 gives
                                               # equal importance to both.

        actor_critic_world_model = dict(
            frac_critic_head_gradient = 5e-2,  # Only 5 % of the critic-head gradient
                                               # flows back into the shared world-model
                                               # trunk, preventing the value function
                                               # from dominating representation learning.
            frac_actor_head_gradient = 5e-2    # Similarly, only 5 % of the actor-head
                                               # gradient reaches the world-model trunk.
        ),

        world_model_attn_dim_head = 16,        # Each attention head operates on
                                               # 16-dimensional queries/keys/values.
        world_model_heads = 4,                 # 4 attention heads → total hidden dim
                                               # of 4×16 = 64 per layer.
        world_model_attn_hybrid_gru = True,    # Augment each attention layer with a
                                               # GRU gate, giving the model a recurrent
                                               # pathway to capture sequential dynamics.

        # Linearly phase in the world-model's predicted embeddings between
        # training steps 5 and 20.  Before step 5 the agent relies only on
        # real observations; by step 20 the world model is fully integrated.
        # This schedule lets the world model warm up before its (initially
        # noisy) predictions influence the policy.
        world_model_embed_linear_schedule = (5., 20.)
    ),
)

# ---------------------------------------------------------------------------
# Video recording (main process only)
# ---------------------------------------------------------------------------
# When using Accelerate for distributed training, only the main process
# should write video files to avoid duplicate recordings and file conflicts.

if learner.accelerator.is_main_process:

    # Directory where episode recordings will be saved as .mp4 files.
    video_folder = './recordings'

    # Record a video every 2 learning updates.  ``episode_genes_for_process``
    # gives the number of episodes this process runs per update, so doubling
    # it means we capture one video every second update cycle.
    record_every = len(learner.episode_genes_for_process) * 2 # record every 2 learning updates

    # Remove any stale recordings from previous runs so the folder starts
    # fresh.  ``ignore_errors=True`` avoids a crash if the folder doesn't
    # exist yet.
    rmtree(video_folder, ignore_errors = True)

    # Wrap the environment with Gymnasium's built-in RecordVideo wrapper.
    # - video_folder: where .mp4 files are written.
    # - name_prefix: filename prefix for each video.
    # - episode_trigger: a callable that returns True when a video should be
    #   recorded; here it fires every ``record_every`` episodes.
    # - disable_logger: suppresses Gymnasium's default video-recording logs.
    env = gym.wrappers.RecordVideo(
        env = env,
        video_folder = video_folder,
        name_prefix = 'lunar-video',
        episode_trigger = lambda eps_num: (eps_num % record_every) == 0,
        disable_logger = True
    )

# ---------------------------------------------------------------------------
# Launch training
# ---------------------------------------------------------------------------
# Run the agent for 2 500 environment steps.  The Learner handles the full
# training loop internally: collecting rollouts, computing GAE advantages,
# performing PPO updates, and (if enabled) evolving the latent gene pool.
# Accelerate transparently handles multi-GPU / distributed training if
# configured externally (e.g. via ``accelerate launch train_lander.py``).

learner(env, 2500)
