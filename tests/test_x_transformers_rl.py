"""
Test suite for x-transformers-rl.

This module contains two main tests:

1. test_e2e — An end-to-end integration test that exercises the full Learner
   pipeline across a combinatorial matrix of configurations. It creates a
   trivially simple mock simulator, runs one learning update through the
   Learner, and then verifies that the trained agent can be deployed for
   inference (with KV-cache hidden state management).

2. test_multi_discrete — A unit test for the MultiDiscrete action distribution.
   It checks that composing multiple individual Discrete distributions into a
   single MultiDiscrete distribution produces identical sampling shapes, log
   probabilities, and entropies, ensuring the abstraction is correct.
"""

import pytest
import numpy as np

# Shorthand alias so the @parametrize decorators below are concise.
param = pytest.mark.parametrize

# ---------------------------------------------------------------------------
# End-to-end integration test
# ---------------------------------------------------------------------------
#
# The five boolean parameters below form a 2^5 = 32 test matrix, covering
# every combination of the following axes:
#
#   evolutionary        — Whether to use evolutionary (latent gene pool)
#                         training or standard gradient-only training.
#   continuous_actions  — Whether the action space is continuous (Gaussian)
#                         or discrete (categorical).
#   world_model_gru     — Whether the world model's attention layers use a
#                         hybrid GRU gate, mixing recurrent state with
#                         self-attention output.
#   use_spo             — Whether to use Simple Policy Optimization (SPO)
#                         instead of PPO for the policy loss. SPO is a
#                         simpler surrogate objective that avoids clipping.
#   add_entropy_to_advantage — Whether to augment the advantage estimate
#                         with an entropy bonus, encouraging exploration by
#                         making high-entropy actions look more advantageous.
#
# Each of these toggles exercises a different code path through the Learner
# and the underlying ActorCriticWorldModel, so testing all combinations
# guards against interaction bugs between features.
# ---------------------------------------------------------------------------

@param('evolutionary', (False, True))
@param('continuous_actions', (False, True))
@param('world_model_gru', (False, True))
@param('use_spo', (False, True))
@param('add_entropy_to_advantage', (False, True))
def test_e2e(
    evolutionary,
    continuous_actions,
    world_model_gru,
    use_spo,
    add_entropy_to_advantage
):
    # -----------------------------------------------------------------------
    # Mock simulator (Sim)
    #
    # This is the simplest possible environment that satisfies the Learner's
    # simulator interface contract:
    #
    #   reset(seed=None) -> state
    #       Returns an initial observation vector. The optional `seed`
    #       parameter allows reproducible resets but is ignored here since
    #       we only care about shape/dtype correctness.
    #
    #   step(actions) -> (next_state, reward, done)
    #       Advances the environment by one timestep given an action.
    #       Returns the next observation, a scalar reward, and a boolean
    #       indicating whether the episode has terminated.
    #
    # The state dimension is 5 (matching `state_dim` below) and rewards
    # are drawn from a standard normal — the exact values don't matter
    # because we are only testing that the pipeline runs without errors,
    # not that it learns a good policy.
    # -----------------------------------------------------------------------

    class Sim:
        def reset(self, seed = None):
            return np.random.randn(5) # state: 5-dimensional observation vector

        def step(self, actions):
            # Return (next_state, reward, done).
            # `done` is always False so episodes run for the full
            # `max_timesteps` window, giving consistent trajectory lengths.
            return np.random.randn(5), np.random.randn(1), False # state, reward, done

    sim = Sim()

    # --- Learning phase ---------------------------------------------------
    # Construct the Learner and run exactly 1 learning iteration.
    # The hyperparameters are deliberately tiny (depth=1, max_timesteps=10,
    # batch_size=2, num_episodes_per_update=2) to keep the test fast while
    # still exercising every code path.

    from x_transformers_rl import Learner

    learner = Learner(
        state_dim = 5,                          # Must match Sim's observation dim.
        num_actions = 2,                        # 2 discrete actions or 2-dim continuous action.
        reward_range = (-1., 1.),               # Normalization / clipping range for rewards.
        max_timesteps = 10,                     # Episode length (rollout horizon).
        batch_size = 2,                         # Minibatch size for gradient updates.
        num_episodes_per_update = 2,            # How many rollouts to collect before one update.
        continuous_actions = continuous_actions, # Toggle between Gaussian vs categorical policy.
        continuous_actions_clamp = (-1., 1.),   # Clamp range for continuous actions (ignored if discrete).
        evolutionary = evolutionary,            # Toggle evolutionary (gene-pool) training.
        latent_gene_pool = dict(                # Config for the evolutionary gene pool.
            dim = 32,                           #   Dimensionality of each latent gene vector.
            num_genes_per_island = 3,           #   Number of candidate genes per island.
            num_selected = 2,                   #   How many top genes survive selection.
            tournament_size = 2                 #   Tournament selection group size.
        ),
        agent_kwargs = dict(
            world_model_attn_hybrid_gru = world_model_gru,  # Toggle GRU-attention hybrid.
            actor_critic_world_model = dict(
                use_simple_policy_optimization = use_spo,               # SPO vs PPO toggle.
                add_entropy_to_advantage =add_entropy_to_advantage      # Entropy-augmented advantages toggle.
            )
        ),
        world_model = dict(
            depth = 1,                          # Single transformer layer (minimal for speed).
        ),
    )

    # Run one learning cycle: collect `num_episodes_per_update` rollouts from
    # the simulator, then perform 1 gradient update (the second argument).
    learner(sim, 1)

    # --- Deployment / inference phase -------------------------------------
    # After training, extract the agent and run two sequential inference
    # steps to verify that:
    #   (a) The agent can produce actions from raw state observations.
    #   (b) The KV-cache hidden state (`hiddens`) can be passed between
    #       calls, enabling autoregressive / recurrent inference without
    #       recomputing past context.

    agent = learner.agent

    hiddens = None
    # First step: no prior context, hiddens starts as None.
    actions, hiddens = agent(np.random.randn(5), hiddens = hiddens)
    # Second step: reuses the KV-cache from the first step.
    actions, hiddens = agent(np.random.randn(5), hiddens = hiddens)

# ---------------------------------------------------------------------------
# Action-space distribution tests
# ---------------------------------------------------------------------------

def test_multi_discrete():
    """
    Verify that MultiDiscrete is a faithful composition of individual
    Discrete distributions.

    The test constructs three independent Discrete distributions with
    different numbers of categories (5, 12, 7) and a shared batch shape
    of (3, 4, 16).  It then builds an equivalent MultiDiscrete from the
    same logits and asserts that:

      - sample() returns the correct shape: (*batch, num_action_dims)
        i.e. (3, 4, 16, 3) where the last dim is the number of sub-actions.
      - entropy() matches the per-sub-action entropies computed individually.
      - log_prob(samples) matches the per-sub-action log probs computed
        individually (i.e. MultiDiscrete does NOT sum them, preserving the
        per-dimension structure for downstream use).
    """
    import torch

    from x_transformers_rl.x_transformers_rl import (
        Discrete,
        MultiDiscrete
    )

    # Three sets of logits with different numbers of categories per action
    # dimension (5, 12, 7), but the same batch shape (3, 4, 16).
    logits = [
        torch.randn(3, 4, 16, 5),   # action dim 0: 5 categories
        torch.randn(3, 4, 16, 12),  # action dim 1: 12 categories
        torch.randn(3, 4, 16, 7)    # action dim 2: 7 categories
    ]

    # Record the number of categories per action dimension.
    lens = [t.shape[-1] for t in logits]

    # Build individual Discrete distributions (one per action dimension).
    dists = [Discrete(logit) for logit in logits]

    # Compute reference values by operating on each Discrete independently,
    # then stacking along a new trailing dimension.
    samples = torch.stack([dist.sample() for dist in dists], dim = -1)                                                      # shape: (3, 4, 16, 3)
    log_probs = torch.stack([dist.log_prob(value) for dist, value in zip(dists, samples.unbind(dim = -1))], dim = -1)        # shape: (3, 4, 16, 3)
    entropies = torch.stack([dist.entropy() for dist in dists], dim = -1)                                                   # shape: (3, 4, 16, 3)

    # Build the equivalent MultiDiscrete distribution from the same logits.
    multi_dist = MultiDiscrete(logits)

    # Assert that MultiDiscrete.sample() has the correct output shape:
    # the last dimension should equal the number of action dimensions (3).
    assert multi_dist.sample().shape == (3, 4, 16, 3)

    # Assert that entropies computed via MultiDiscrete match the stacked
    # individual entropies (element-wise equality up to floating-point tolerance).
    assert torch.allclose(multi_dist.entropy(), entropies)

    # Assert that log_prob computed via MultiDiscrete matches the stacked
    # individual log probs (the same samples are used for both).
    assert torch.allclose(multi_dist.log_prob(samples), log_probs)
