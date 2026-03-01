from __future__ import annotations
"""
x_transformers_rl.py — Core module for x-transformers-rl.

This module implements a unified World-Model + Actor-Critic architecture for
reinforcement learning, built on top of autoregressive Transformers.

Key components:
    - WorldModelActorCritic: The central nn.Module that jointly trains:
        * A causal Transformer world model (predicts next states and episode
          termination via HL-Gauss distributional regression).
        * A policy (actor) head that outputs action distributions (discrete,
          multi-discrete, or continuous).
        * A value (critic) head that estimates discounted returns, also using
          HL-Gauss distributional regression (Imani & White, 2024).
    - Agent: The rollout / training loop that drives PPO (or SPO) updates,
      GAE advantage computation, and optional evolutionary latent-gene
      conditioning.

The architecture is inspired by Online Decision Transformers, but adds a
learned world model and standard policy-gradient training (PPO / SPO) rather
than relying on return-conditioned generation.

References:
    - PPO: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
    - SPO: Xie et al., "Simple Policy Optimization" (2024), arXiv:2401.16025
    - HL-Gauss: Imani & White, "An Investigation of the HL-Gauss Critic" (2024)
    - Entropy-augmented advantages: Cheng et al. (2025), arXiv:2506.14758
    - GAE: Schulman et al., "High-Dimensional Continuous Control Using
      Generalized Advantage Estimation" (2016)
"""

from typing import Literal

from math import ceil
from pathlib import Path
from copy import deepcopy
from functools import partial, wraps
from collections import namedtuple
from random import random

import numpy as np
from tqdm import tqdm

import torch
from torch import nn, tensor, Tensor, is_tensor, cat, stack, zeros, ones, full, arange
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn import Module, GRU
from torch.utils.data import TensorDataset, DataLoader
from torch.distributions import Categorical, Normal
from torch.utils._pytree import tree_map
from torch.nested import nested_tensor

from torch.nn.utils.rnn import pad_sequence
pad_sequence = partial(pad_sequence, batch_first = True)

import einx
from einx import multiply, less, where
from einops import reduce, repeat, einsum, rearrange, pack, unpack
from einops.layers.torch import Rearrange

"""
ein notation (used throughout the codebase with einops / einx):

b  - batch dimension
n  - sequence (time-step) dimension
d  - model / embedding dimension
a  - number of actions (or action-set dimension)
sr - state-reward dimension (state_dim + 1 for the scalar reward)
"""

from ema_pytorch import EMA

from adam_atan2_pytorch import AdoptAtan2

from hl_gauss_pytorch import HLGaussLoss

from x_transformers import (
    Decoder,
    ContinuousTransformerWrapper
)

from assoc_scan import AssocScan

from accelerate import Accelerator

from x_transformers_rl.distributed import (
    maybe_distributed_mean,
    maybe_sync_seed,
    is_distributed,
    all_gather_variable_dim,
    gather_sizes_and_pad_to
)

from x_transformers_rl.evolution import (
    LatentGenePool
)

from x_mlps_pytorch.nff import nFeedforwards, norm_weights_
from x_mlps_pytorch.ff import Feedforwards

from x_mlps_pytorch.mlp import MLP, create_mlp

# ---------------------------------------------------------------------------
# Memory tuple — stores a single time-step of rollout experience
# ---------------------------------------------------------------------------

Memory = namedtuple('Memory', [
    'state',            # Observation / state vector at this time-step.
    'action',           # Action taken by the agent (integer index for discrete, float for continuous).
    'action_log_prob',  # Log-probability of the action under the policy that generated it (used for importance-sampling ratios in PPO).
    'reward',           # Scalar reward received after taking the action.
    'is_boundary',      # Boolean flag: True when this step is the last step of an episode (truncated or terminated).  Used to reset GAE / returns computation across episode boundaries.
    'value',            # Value estimate V(s) from the critic head at this time-step (HL-Gauss logits, not scalar).
])
"""
Memory is the atomic unit of experience stored during environment rollouts.
A list of Memory tuples constitutes a single rollout trajectory which is
later processed to compute GAE advantages and discounted returns for PPO
updates.
"""


def map_if_tensor(fn, args):
    """Apply ``fn`` to every element in ``args`` that is a Tensor, leaving
    non-tensor elements untouched.  Uses PyTorch's tree_map utility so that
    nested structures (tuples, lists, dicts) are handled automatically."""
    return tree_map(lambda t: fn(t) if is_tensor(t) else t, args)


def create_memory(*args) -> Memory:
    """Construct a Memory namedtuple, moving all tensor fields to CPU first.

    Rollout data is generated on whatever device the model runs on (often GPU),
    but we store it on CPU to avoid accumulating GPU memory during long
    rollouts.
    """
    args = map_if_tensor(lambda t: t.cpu(), args)
    return Memory(*args)

# ---------------------------------------------------------------------------
# Helper / utility functions
# ---------------------------------------------------------------------------

def exists(val):
    """Return True if ``val`` is not None.  A tiny helper that makes
    optional-argument checks read more naturally throughout the codebase."""
    return val is not None


def default(v, d):
    """Return ``v`` if it is not None, otherwise return default ``d``."""
    return v if exists(v) else d

def first(arr):
    """Return the first element of an iterable."""
    return arr[0]


def is_zero_to_one(n):
    """Check whether ``n`` lies in the closed interval [0, 1]."""
    return 0. <= n <= 1.


def identity(t, *args, **kwargs):
    """Identity function — returns its first argument unchanged.
    Used as a no-op placeholder where a callable is expected."""
    return t


def is_empty(t):
    """Return True if tensor ``t`` has zero elements."""
    return t.numel() == 0


def l2norm(t):
    """L2-normalize ``t`` along the last dimension so each vector has unit
    norm.  This is commonly used on embeddings (e.g. latent gene embeddings)
    to keep magnitudes controlled."""
    return F.normalize(t, dim = -1, p = 2)


def divisible_by(num, den):
    """Return True if ``num`` is evenly divisible by ``den``."""
    return (num % den) == 0

def normalize_with_mean_var(t, mean, var, eps = 1e-5):
    """Standard-score normalization: z = (t − mean) / sqrt(var).

    A small ``eps`` is clamped into the variance to prevent division by zero
    when the data has near-zero variance (e.g. early in training)."""
    return (t - mean) / var.clamp(min = eps).sqrt()


def get_mean_var(
    t,
    mask = None,
    distributed = False
):
    """Compute the mean and variance of ``t``, optionally only over elements
    selected by ``mask`` (to exclude padding), and optionally synchronized
    across all processes in a distributed (multi-GPU / multi-node) setting.

    In the distributed branch, we manually reduce sum and count across ranks
    so that advantage normalization is consistent across workers sharing the
    same PPO batch.

    Returns:
        (mean, var) — both are scalar tensors.
    """
    device = t.device
    stats = t[mask] if exists(mask) else t  # the statistics need to exclude padding

    if is_empty(stats):
        return t

    if distributed and is_distributed():
        # Distributed mean: sum all elements across ranks and divide by total count
        numel = tensor(stats.numel(), device = device)
        dist.all_reduce(numel)

        summed_stats = stats.sum()
        dist.all_reduce(summed_stats)

        mean = summed_stats / numel
        centered = (t - mean)

        # Distributed variance: sum of squared deviations across ranks
        centered_squared_sum = centered[mask].square().sum()
        dist.all_reduce(centered_squared_sum)

        var = centered_squared_sum / numel  # population variance (no Bessel correction)
    else:
        mean = stats.mean()
        var = stats.var()
        centered = (t - mean)

    return mean, var

def frac_gradient(t, frac = 1.):
    """Scale the gradient that flows through ``t`` by ``frac`` ∈ [0, 1] while
    keeping the forward-pass value unchanged.

    Implemented as ``detach(t) * (1 - frac) + t * frac`` via ``lerp``.  When
    ``frac = 0`` this is a full stop-gradient; when ``frac = 1`` gradients
    flow unimpeded.

    This is used to limit how much the actor and critic heads influence the
    shared world-model Transformer backbone — a form of *partial gradient
    pass-through* that prevents the auxiliary RL objectives from destabilizing
    the world model's representation learning."""
    assert 0 <= frac <= 1.
    return t.detach().lerp(t, frac)

def log(t, eps = 1e-20):
    """Numerically safe logarithm — clamps input to ``[eps, ∞)`` before
    calling ``torch.log`` to avoid ``-inf`` outputs."""
    return t.clamp(min = eps).log()


def entropy(logits, eps = 1e-20):
    """Compute the Shannon entropy H(p) = −Σ p_i log(p_i) of a categorical
    distribution defined by ``logits`` (un-normalized log-probs).  Returns
    one scalar per batch element (sums over the last dimension)."""
    prob = logits.softmax(dim = -1)
    return - (log(prob, eps) * prob).sum(dim = -1)


def softclamp(t, value):
    """Soft-clamp ``t`` to the range ``(-value, +value)`` using a tanh
    squashing function: ``tanh(t / value) * value``.  Unlike hard clamping,
    gradients never become exactly zero, which helps optimizers that rely
    on non-vanishing gradients."""
    return (t / value).tanh() * value

def pad_at_dim(
    t,
    pad: tuple[int, int],
    dim = -1,
    value = 0.
):
    """Pad tensor ``t`` with ``value`` along a single dimension ``dim``.

    ``pad`` is a 2-tuple ``(left, right)`` specifying the number of elements
    to add on each side.  This is a thin wrapper around ``F.pad`` that saves
    the caller from having to construct the full padding tuple for
    multi-dimensional tensors."""
    if pad == (0, 0):
        return t

    # F.pad expects padding specified from the *last* dimension backwards.
    dims_from_right = (- dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = ((0, 0) * dims_from_right)
    return F.pad(t, (*zeros, *pad), value = value)

def temp_batch_dim(fn):
    """Decorator that temporarily adds a leading batch dimension of size 1 to
    every tensor argument before calling ``fn``, then removes it from every
    tensor in the output.

    This is useful when a function (e.g. the model's ``forward``) expects
    batched inputs but we want to call it on a single unbatched sample during
    inference / environment stepping."""
    @wraps(fn)
    def inner(*args, **kwargs):
        # Add batch dim: (...) → (1, ...)
        args, kwargs = tree_map(lambda t: rearrange(t, '... -> 1 ...') if is_tensor(t) else t, (args, kwargs))

        out = fn(*args, **kwargs)

        # Remove batch dim: (1, ...) → (...)
        out = tree_map(lambda t: rearrange(t, '1 ... -> ...') if is_tensor(t) else t, out)
        return out

    return inner

def pack_with_inverse(t, pattern):
    """Pack tensor(s) ``t`` according to an einops ``pattern`` and return
    both the packed tensor and a callable ``inverse`` that can unpack it
    back to the original shape.

    If ``t`` is a single tensor (rather than a list), the inverse also
    returns a single tensor instead of a list.

    This is a convenience wrapper around ``einops.pack`` / ``einops.unpack``
    that captures the shape metadata in a closure so callers don't have to
    manage it manually."""
    pack_one = is_tensor(t)

    if pack_one:
        t = [t]

    packed, shapes = pack(t, pattern)

    def inverse(out, inv_pattern = None):
        inv_pattern = default(inv_pattern, pattern)
        out = unpack(out, shapes, inv_pattern)

        if pack_one:
            out = first(out)

        return out

    return packed, inverse

def from_numpy(
    t,
    dtype = torch.float32
):
    """Convert a numpy array (or scalar) to a PyTorch tensor with the
    specified ``dtype``.  If ``t`` is already a tensor it is returned
    unchanged.  Handles the edge case of ``np.float64`` scalars by
    wrapping them in ``np.array`` first."""
    if is_tensor(t):
        return t

    if isinstance(t, np.float64):
        t = np.array(t)

    if isinstance(t, np.ndarray):
        t = torch.from_numpy(t)

    if exists(dtype):
        t = t.type(dtype)

    return t

# ---------------------------------------------------------------------------
# Schedule functions — for slowly titrating hyperparameters over training
# ---------------------------------------------------------------------------

def clamp(num, min_val, max_val):
    """Clamp a plain Python number to ``[min_val, max_val]``."""
    return min(max(num, min_val), max_val)


def linear_schedule(min_step, max_step, max_val):
    """Create a linear warm-up schedule that returns 0 before ``min_step``,
    ramps linearly from 0 to ``max_val`` between ``min_step`` and
    ``max_step``, and stays at ``max_val`` afterwards.

    This is used, for example, to gradually increase the weight of the
    world-model embedding fed into actor/critic heads so that early training
    relies more on the direct state projection and later training
    increasingly trusts the learned world-model representation."""
    slope = max_val / (max_step - min_step)

    def calc_value(step):
        return clamp(slope * (step - min_step), 0., max_val)

    return calc_value

# ---------------------------------------------------------------------------
# Action-related utilities
# ---------------------------------------------------------------------------

def max_neg_value(t):
    """Return the most negative finite value representable by ``t``'s dtype.
    Used as a padding value for masked softmax / argmax operations so that
    padded positions never win."""
    return -torch.finfo(t.dtype).max


def gumbel_noise(t):
    """Sample Gumbel(0, 1) noise with the same shape and device as ``t``.

    The Gumbel trick: adding Gumbel noise to log-probabilities and taking
    the argmax is equivalent to sampling from the corresponding categorical
    distribution.  This avoids using ``Categorical.sample()`` when we need
    a differentiable-friendly path or when working with nested / jagged
    tensors.

    Formula: g = −log(−log(u)),  u ~ Uniform(0, 1)"""
    noise = torch.rand_like(t)
    return -log(-log(noise))

def to_nested_tensor_and_inverse(tensors):
    """Convert a list of tensors with different last-dim sizes into a single
    PyTorch *nested (jagged) tensor*, plus inverse functions to convert back.

    This is used by ``MultiDiscrete`` to handle action spaces with different
    numbers of choices per sub-action (e.g. [3, 5, 2]).  Nested tensors let
    us call ``softmax`` on each sub-action's logits independently in one
    batched kernel call.

    Returns:
        nt                  — nested tensor in jagged layout
        inverse             — callable that converts the nested tensor back to
                              a flat (b, total_actions) tensor
        inverse_batch_pack  — callable that undoes the batch packing
    """
    jagged_dims = tuple(t.shape[-1] for t in tensors)

    tensor = cat(tensors, dim = -1)  # concatenate sub-action logits along last dim

    tensor, inverse_batch_pack = pack_with_inverse(tensor, '* n')

    batch = tensor.shape[0]

    tensor = rearrange(tensor, 'b n -> (b n)')

    # Split into ragged segments and wrap in a nested tensor for per-segment softmax
    nt = nested_tensor(tensor.split(jagged_dims * batch), layout = torch.jagged, device = tensor.device, requires_grad = True)

    def inverse(t):
        t = cat(t.unbind())
        out = rearrange(t, '(b n) -> b n', b = batch)
        return inverse_batch_pack(out)

    return nt, inverse, inverse_batch_pack

def nested_sum(t, lens: tuple[int, ...]):
    """Sum contiguous segments of ``t`` along the last dimension, where each
    segment has length given by ``lens``.

    This implements a "ragged reduce-sum" without nested tensors (whose
    backward pass for ``sum`` is not yet supported by PyTorch).  Instead we
    use a cumulative-sum trick:

        cumsum[i] = t[0] + t[1] + ... + t[i]
        segment_sum_k = cumsum[end_k] - cumsum[start_k - 1]

    Returns a tensor of shape ``(batch, len(lens))``."""

    batch, device = t.shape[0], t.device

    lens = tensor(lens, device = device)
    indices = lens.cumsum(dim = -1) - 1  # end indices of each segment
    indices = repeat(indices, 'n -> b n', b = batch)

    cumsum = t.cumsum(dim = -1)
    sum_at_indices = cumsum.gather(-1, indices)
    sum_at_indices = F.pad(sum_at_indices, (1, 0), value = 0.)  # prepend 0 for the first segment

    return sum_at_indices[..., 1:] - sum_at_indices[..., :-1]

def nested_argmax(t, lens: tuple[int, ...]):
    """Compute per-segment argmax along the last dimension of ``t``, where
    segments are defined by ``lens``.

    For a multi-discrete action space with sub-action sizes [3, 5, 2], this
    finds the argmax within each sub-action's logits independently.  Segments
    shorter than the longest are padded with ``-inf`` so they can never win.

    Returns a tensor of shape ``(batch, num_segments)`` with local indices
    (0-based within each segment)."""
    batch, device = t.shape[0], t.device

    t, inverse_batch_pack = pack_with_inverse(t, '* nl')

    t = rearrange(t, 'b nl -> nl b')
    split_tensors = t.split(lens, dim = 0)

    # Pad shorter segments with -inf so argmax ignores them
    padded_tensors = pad_sequence(split_tensors, batch_first = True, padding_value = max_neg_value(t))
    padded_tensors = rearrange(padded_tensors, 'n l b -> b n l')

    out = padded_tensors.argmax(dim = -1)

    return inverse_batch_pack(out)

class SafeEmbedding(Module):
    """An embedding layer that treats ``-1`` as a "no action" sentinel value.

    In environments with optional or variable-length action sets, some
    sub-action slots may be unused.  Standard ``nn.Embedding`` would crash
    on negative indices.  ``SafeEmbedding`` instead:
      1. Detects which positions have ``action >= 0`` (valid actions).
      2. Replaces ``-1`` with ``0`` temporarily so the lookup doesn't fail.
      3. Zeros out the embedding vectors at invalid positions.
      4. Sums over the action-set dimension so the output is a single
         embedding per time-step.

    When ``num_set_actions > 1``, each "set slot" has its own slice of the
    embedding table, disambiguated via learned offsets.
    """

    def __init__(
        self,
        num_tokens,
        dim,
        num_set_actions = 1
    ):
        super().__init__()
        # Total table size = (num_set_actions * num_tokens) so each
        # set-action slot indexes into a disjoint region of the table.
        self.embed = nn.Embedding(num_set_actions * num_tokens, dim)
        self.num_set_actions = num_set_actions

        # Pre-computed offsets: slot k indexes starting at k * num_tokens
        self.register_buffer('offsets', arange(num_set_actions) * num_tokens, persistent = False)

    def forward(
        self,
        actions
    ):
        if self.num_set_actions == 1:
            actions = rearrange(actions, '... -> ... 1')  # ensure trailing action-set dim

        has_actions = actions >= 0.                        # mask: True where action is valid
        actions = torch.where(has_actions, actions, 0)     # replace -1 with 0 to avoid index error

        actions = actions + self.offsets                    # shift each set-slot into its own embedding region
        embeds = self.embed(actions)
        embeds = where('... a, ... a d, ', has_actions, embeds, 0.)  # zero out invalid positions

        return reduce(embeds, '... a d -> ... d', 'sum')   # sum over action-set dimension

class Discrete:
    """Wraps a set of raw logits into a ``Categorical`` distribution for
    a single discrete action space.

    The actor head outputs un-normalized logits of shape ``(batch, seq, num_actions)``.
    This class applies softmax to get probabilities, then delegates
    ``sample``, ``log_prob``, and ``entropy`` to PyTorch's ``Categorical``.
    """

    def __init__(
        self,
        raw_actions: Tensor
    ):
        self.raw_actions = raw_actions
        self.probs = raw_actions.softmax(dim = -1)  # convert logits → probabilities
        self.dist = Categorical(self.probs)

    @staticmethod
    def dim_out(num_actions):
        """The actor head needs to output one logit per possible action."""
        return num_actions

    def sample(self):
        """Sample an action index from the categorical distribution."""
        return self.dist.sample()

    def log_prob(self, value):
        """Log-probability of a previously taken action ``value``."""
        return self.dist.log_prob(value)

    def entropy(self):
        """Shannon entropy H(π) of the current policy distribution, used as
        an exploration bonus in the PPO loss."""
        return self.dist.entropy()

class MultiDiscrete:
    """Action distribution for *multi-discrete* action spaces, where the
    agent simultaneously chooses one action from each of several independent
    categorical sub-spaces (e.g. "move direction" with 4 choices AND
    "attack type" with 3 choices).

    Internally, the logits for all sub-actions are concatenated into a single
    flat tensor.  ``bin_lens`` records how many logits belong to each sub-
    action so they can be split back apart for independent softmax / entropy
    computations.

    Sampling uses the Gumbel-max trick (``gumbel_noise`` + ``nested_argmax``)
    rather than ``Categorical.sample`` because it is easier to apply across
    ragged segments in one pass.
    """

    def __init__(
        self,
        raw_actions: Tensor | list[Tensor],
        bin_lens: list[int] | None = None
    ):
        if is_tensor(raw_actions):
            assert exists(bin_lens)
            raw_actions = raw_actions.split(bin_lens, dim = -1)  # split flat logits into per-sub-action groups

        if not exists(bin_lens):
            bin_lens = [t.shape[-1] for t in raw_actions]

        self.raw_actions = cat(raw_actions, dim = -1)  # keep a flat copy for Gumbel sampling
        self.bin_lens = bin_lens

        # Build a nested (jagged) tensor for per-segment softmax
        nested_raw_actions, self.inv_nested, self.inv_batch_pack = to_nested_tensor_and_inverse(raw_actions)
        self.nested_raw_actions = nested_raw_actions

    def sample(self):
        """Sample one action per sub-space using the Gumbel-max trick."""
        noise = gumbel_noise(self.raw_actions)
        noised_logits = self.raw_actions + noise
        return nested_argmax(noised_logits, self.bin_lens)

    def log_prob(self, values):
        """Compute the log-probability of previously chosen ``values``
        (one index per sub-action).  We apply softmax per segment via the
        nested tensor, convert back to a flat tensor, then gather the
        log-probs at the chosen indices."""
        prob = self.nested_raw_actions.softmax(dim = -1)
        log_prob = log(prob)
        log_prob = self.inv_nested(log_prob)

        # Compute cumulative offsets so that per-sub-action indices index into
        # the correct region of the flat log_prob tensor.
        offsets = tensor(self.bin_lens, device = values.device).cumsum(dim = -1)
        offsets = F.pad(offsets, (1, -1), value = 0.)

        indices = values + offsets
        return log_prob.gather(-1, indices)

    def entropy(self):
        """Per-sub-action Shannon entropy, summed back to original batch shape."""
        prob = self.nested_raw_actions.softmax(dim = -1)
        entropies = (-log(prob) * prob).sum(dim = -1)
        entropies = rearrange(entropies, '(b nl) -> b nl', nl = len(self.bin_lens))
        return self.inv_batch_pack(entropies, '* nl')

class Continuous:
    """Action distribution for *continuous* action spaces, parameterized as a
    diagonal Gaussian N(μ, σ²).

    The actor head outputs a flat tensor of size ``2 * num_actions``.  The
    first half is interpreted as the mean μ, the second half as the
    log-variance log(σ²), from which std σ is derived.

    Optionally, a **tanh squashing** transform can be applied to bound
    actions to ``(-1, +1)`` — useful for environments with bounded continuous
    action spaces (e.g. MuJoCo).  When squashing is enabled, the log-prob
    is corrected with the change-of-variables formula:

        log π(a) = log N(atanh(a); μ, σ) − log(1 − a²)

    This is the standard technique from SAC (Haarnoja et al., 2018).
    """

    def __init__(
        self,
        raw_actions: Tensor,
        squash = False,
        eps = 1e-5
    ):
        # Split the flat output into (mean, log_variance) pairs per action dim
        raw_actions = rearrange(raw_actions, '... (d muvar) -> ... d muvar', muvar = 2)
        self.raw_actions = raw_actions

        mean, log_variance = raw_actions.unbind(dim = -1)

        variance = log_variance.exp()            # σ² = exp(log σ²)
        std = (0.5 * log_variance).exp()          # σ = exp(½ log σ²) = sqrt(σ²)

        self.dist = Normal(mean, std)

        self.squash = squash    

    @staticmethod
    def dim_out(num_actions):
        """The actor head needs to output 2× the action dimensionality
        (one for mean, one for log-variance)."""
        return num_actions * 2

    def sample(self):
        """Sample from the Gaussian, optionally squashing through tanh."""
        sampled = self.dist.sample()

        if not self.squash:
            return sampled

        return sampled.tanh()

    def log_prob(self, value, eps = 1e-3):
        """Log-probability of ``value`` under the Gaussian.

        When squashing is active, the Jacobian correction
        ``−log(1 − tanh²(a))`` is subtracted so the probability accounts
        for the tanh transformation."""
        log_prob = self.dist.log_prob(value)

        if not self.squash:
            return log_prob

        # Change-of-variables correction for tanh squashing
        return log_prob - log(1. - value.pow(2), eps = eps)

    def entropy(self):
        """Analytic entropy of the Gaussian.  Not available when squashing is
        enabled (no closed-form expression for tanh-squashed Gaussian entropy)."""

        assert not self.squash

        return self.dist.entropy()

# ---------------------------------------------------------------------------
# WorldModelActorCritic — the main neural network module
# ---------------------------------------------------------------------------

class WorldModelActorCritic(Module):
    """Unified World-Model + Actor-Critic module.

    This module combines three sub-components that share a single causal
    Transformer backbone:

    1. **World Model** (next-state and done prediction):
       The Transformer processes a sequence of (state, action, reward)
       embeddings autoregressively.  A prediction head on top of the
       Transformer output predicts the next state *and* the next scalar
       reward using **HL-Gauss distributional regression** (discretized
       histogram over a bounded range).  A separate binary head predicts
       whether the episode terminates (done signal).

    2. **Actor** (policy head):
       A feedforward network that takes a concatenation of (a) the direct
       state embedding and (b) the Transformer's contextual embedding, then
       outputs the parameters of an action distribution (logits for
       ``Discrete`` / ``MultiDiscrete``, or mean + log-variance for
       ``Continuous``).

    3. **Critic** (value head):
       A feedforward network with the same input structure as the actor,
       but outputs HL-Gauss logits representing a distributional estimate
       of the discounted return V(s).

    Gradient flow from the actor/critic heads back into the Transformer is
    attenuated by ``frac_gradient`` so that the RL objectives do not
    destabilize the world model's learned representations.

    Optionally supports:
      - **Evolutionary conditioning**: a latent "gene" vector (from a
        ``LatentGenePool``) is projected and concatenated to the actor/
        critic inputs, allowing population-based variation.
      - **Entropy-augmented advantages** (Cheng et al., 2025): adds a
        scaled entropy bonus directly to the GAE advantages.
      - **SPO** (Simple Policy Optimization, Xie et al., 2024): an
        alternative to the PPO clipped surrogate objective.
    """

    def __init__(
        self,
        transformer: Module,
        num_actions,
        critic_dim_pred,
        critic_min_max_value: tuple[float, float],
        state_dim,
        state_pred_num_bins = 50,
        continuous_actions = False,
        squash_continuous = False,
        num_set_actions = 1,
        frac_actor_head_gradient = 5e-2,
        frac_critic_head_gradient = 5e-2,
        entropy_weight = 0.02,
        reward_dropout = 0.5, # dropout the prev reward conditioning half the time, so the world model can still operate without previous rewards
        eps_clip = 0.2,
        value_clip = 0.4,
        evolutionary = False,
        dim_latent_gene = None,
        latent_mapper_depth = 2,
        normalize_advantages = True,
        distributed_normalize = True,
        use_simple_policy_optimization = False, # Xie et al. https://arxiv.org/abs/2401.16025v9 - claims to be more stable with bigger networks
        norm_advantages_stats_momentum = 0.25, # 1. would mean not to use exponential smoothing
        add_entropy_to_advantage = False,   # Cheng et al.  https://arxiv.org/abs/2506.14758
        entropy_to_advantage_kappa = 2.,
        entropy_to_advantage_scale = 0.1,   # 0.1 for PPO tested in paper
        actor_ff_depth = 1,
        critic_ff_depth = 2, # certain paper say critic needs to be larger than actor, although in this setting where both draws and slowly shapes the world model, not sure
        actor_use_norm_ff = False,
        critic_use_norm_ff = False,
    ):
        """
        Args:
            transformer:          A causal Transformer (``ContinuousTransformerWrapper``
                                  wrapping a ``Decoder``).  Its hidden dimension is
                                  extracted as ``transformer.attn_layers.dim``.
            num_actions:          Number of discrete actions, or dimensionality of
                                  the continuous action vector.
            critic_dim_pred:      Number of histogram bins for the critic's
                                  HL-Gauss distributional value estimate.
            critic_min_max_value: (min, max) scalar bounds for the critic's
                                  HL-Gauss loss.
            state_dim:            Dimensionality of the raw observation / state
                                  vector from the environment.
            state_pred_num_bins:  Number of histogram bins for the world model's
                                  next-state HL-Gauss prediction.
            continuous_actions:   If True, use ``Continuous`` (Gaussian) action
                                  distribution instead of ``Discrete``.
            squash_continuous:    If True *and* ``continuous_actions``, apply tanh
                                  squashing to bound actions to (-1, +1).
            num_set_actions:      For "set-action" environments where the agent
                                  picks multiple items per step (e.g. card games).
            frac_actor_head_gradient:  Fraction ∈ [0, 1] of the gradient from the
                                  actor loss that propagates back into the Transformer.
            frac_critic_head_gradient: Same, for the critic loss.
            entropy_weight:       Coefficient for the entropy bonus in the actor
                                  loss (higher → more exploration).
            reward_dropout:       Probability of zeroing out the previous-reward
                                  conditioning so the world model learns to operate
                                  without it (robustness to missing reward info).
            eps_clip:             PPO clipping parameter ε.  Also used as the SPO
                                  trust-region radius.
            value_clip:           Clipping radius for the clipped value loss.
            evolutionary:         If True, enable latent-gene conditioning from
                                  an external ``LatentGenePool``.
            dim_latent_gene:      Dimensionality of the latent gene vector
                                  (required if ``evolutionary=True``).
            latent_mapper_depth:  Depth of the MLP that maps the latent gene
                                  to the model's embedding space.
            normalize_advantages: Whether to z-score-normalize advantages.
            distributed_normalize: Whether to synchronize advantage stats
                                  across distributed workers.
            use_simple_policy_optimization: Use SPO (Xie et al.) instead of PPO.
            norm_advantages_stats_momentum: EMA momentum for running advantage
                                  statistics.  1.0 = use batch stats only (no EMA).
            add_entropy_to_advantage: Entropy-augmented advantages (Cheng et al.).
            entropy_to_advantage_kappa: κ in the entropy-advantage formula — controls
                                  the maximum entropy bonus relative to |A|.
            entropy_to_advantage_scale: Scale factor for the entropy bonus.
            actor_ff_depth:       Depth (number of layers) of the actor feedforward.
            critic_ff_depth:      Depth of the critic feedforward.
            actor_use_norm_ff:    Use magnitude-preserving ``nFeedforwards`` for actor.
            critic_use_norm_ff:   Use magnitude-preserving ``nFeedforwards`` for critic.
        """
        super().__init__()

        # -- Transformer backbone --
        self.transformer = transformer
        dim = transformer.attn_layers.dim  # model / embedding dimension

        # Learnable reward embedding: the scalar reward is projected into the
        # model's embedding space by element-wise multiplication with this vector.
        self.reward_embed = nn.Parameter(ones(dim) * 1e-2)

        # Action embeddings: for discrete actions use SafeEmbedding (handles -1 sentinels);
        # for continuous actions project through an MLP + RMSNorm.
        if not continuous_actions:
            self.action_embeds = SafeEmbedding(num_actions, dim, num_set_actions)
        else:
            self.action_embeds = nn.Sequential(
                MLP(num_actions, dim * 2, dim, activation = nn.SiLU()),
                nn.RMSNorm(dim)
            )

        # Dropout applied to previous-reward embeddings so the world model
        # learns to function even when reward information is missing.
        self.reward_dropout = nn.Dropout(reward_dropout)

        dim = transformer.attn_layers.dim

        # Project raw state observations into the model's embedding space.
        self.to_state_embed = nn.Sequential(
            MLP(state_dim, dim * 2, dim, activation = nn.SiLU()),
            nn.RMSNorm(dim),
        )

        # ---- World-model prediction heads ----

        # Done prediction head: binary classifier (sigmoid output) predicting
        # whether the episode terminates at each time-step.
        self.to_pred_done = nn.Sequential(
            nn.Linear(dim * 2, 1),
            Rearrange('... 1 -> ...'),
            nn.Sigmoid()
        )

        state_dim_and_reward = state_dim + 1  # next-state dims + 1 scalar reward

        # HL-Gauss loss for the world model's next-state prediction.
        # States are assumed to be normalized, so [-5, 5] covers the range.
        self.state_hl_gauss_loss = HLGaussLoss(
            min_value = -5.,
            max_value = 5.,
            num_bins = state_pred_num_bins,
            clamp_to_range = True
        )

        # Start-of-sequence (SOS) token prepended to the Transformer input
        # so that the first real position has a causal "context" to attend to.
        self.world_model_sos_token = nn.Parameter(torch.randn(dim) * 1e-2)

        # When the next action is not available (e.g. during inference before
        # the agent acts), this null token is used as a placeholder.
        self.null_next_action_token = nn.Parameter(torch.randn(dim) * 1e-2)

        # Next-state + reward prediction MLP.  Input is the concatenation of
        # the Transformer embedding and the next-action embedding (dim * 2).
        # Output is (state_dim + 1) * num_bins logits, reshaped to
        # (state_dim + 1, num_bins) for HL-Gauss.
        self.to_pred = nn.Sequential(
            MLP(
                dim * 2,
                dim,
                state_dim_and_reward * state_pred_num_bins,
                activation = nn.SiLU()
            ),
            Rearrange('... (states_rewards bins) -> ... states_rewards bins', bins = state_pred_num_bins)
        )

        # ---- Evolutionary conditioning (optional) ----

        self.evolutionary = evolutionary

        if evolutionary:
            assert exists(dim_latent_gene)

            # MLP that maps a latent gene vector to the model's embedding space.
            # The resulting embedding is L2-normalized and concatenated with the
            # actor/critic head inputs, allowing a population of agents to have
            # behaviorally diverse policies from the same shared weights.
            self.latent_to_embed = create_mlp(
                dim_in = dim_latent_gene,
                dim = dim,
                depth = latent_mapper_depth,
                activation = nn.SiLU()
            )

        # ---- Actor-Critic heads ----

        # Choose between magnitude-preserving nFeedforwards (from the nGPT /
        # normalized-weights literature) and standard Feedforwards with a
        # final layer-norm.
        actor_net_klass = partial(nFeedforwards, input_preserve_magnitude = True) if actor_use_norm_ff else partial(Feedforwards, final_norm = True)
        critic_net_klass = partial(nFeedforwards, input_preserve_magnitude = True) if critic_use_norm_ff else partial(Feedforwards, final_norm = True)

        # Both heads receive [state_embed; transformer_embed] (dim * 2).
        # If evolutionary, an additional dim from the gene embedding is concatenated.
        actor_critic_input_dim = dim * 2

        if evolutionary:
            actor_critic_input_dim += dim

        # Critic head: outputs HL-Gauss logits over ``critic_dim_pred`` bins
        # representing the distributional value function V(s).
        self.critic_head = critic_net_klass(
            dim,
            depth = critic_ff_depth,
            dim_in = actor_critic_input_dim,
            dim_out = critic_dim_pred,
        )

        # HL-Gauss distributional loss for the critic, following
        # Imani & White (2024) — "An Investigation of the HL-Gauss Critic".
        # https://arxiv.org/abs/2403.03950
        self.critic_hl_gauss_loss = HLGaussLoss(
            min_value = critic_min_max_value[0],
            max_value = critic_min_max_value[1],
            num_bins = critic_dim_pred,
            clamp_to_range = True
        )

        action_type_klass = Discrete if not continuous_actions else Continuous

        # Actor head: outputs logits / distribution parameters.
        # For Discrete: num_actions logits per set-action slot.
        # For Continuous: 2 * num_actions (mean + log_var) per set-action slot.
        self.action_head = actor_net_klass(
            dim,
            depth = actor_ff_depth,
            dim_in = actor_critic_input_dim,
            dim_out = action_type_klass.dim_out(num_actions) * num_set_actions,
        )

        self.num_set_actions = num_set_actions  # number of simultaneous action selections per step

        if continuous_actions and squash_continuous:
            action_type_klass = partial(action_type_klass, squash = True)

        self.action_type_klass = action_type_klass
        self.squash_continuous = squash_continuous and continuous_actions

        # Fractional gradient coefficients controlling how much the actor and
        # critic losses influence the shared Transformer backbone.
        self.frac_actor_head_gradient = frac_actor_head_gradient
        self.frac_critic_head_gradient = frac_critic_head_gradient

        # ---- Advantage normalization ----
        # Normalizing advantages to have zero mean and unit variance is a
        # standard PPO trick that stabilizes training.  Optionally, an
        # exponential moving average (EMA) of the running mean/var is used
        # instead of per-batch statistics, which further smooths the signal.

        self.normalize_advantages = normalize_advantages
        self.normalize_advantages_use_batch_stats = distributed_normalize

        assert is_zero_to_one(norm_advantages_stats_momentum)
        norm_advantages_use_ema = norm_advantages_stats_momentum < 1.

        self.norm_advantages_use_ema = norm_advantages_use_ema
        self.norm_advantages_momentum = norm_advantages_stats_momentum

        self.register_buffer('running_advantages_mean', tensor(0.), persistent = norm_advantages_use_ema)
        self.register_buffer('running_advantages_var', tensor(1.), persistent = norm_advantages_use_ema)

        # ---- PPO loss hyperparameters ----

        self.eps_clip = eps_clip        # ε for the clipped surrogate objective
        self.entropy_weight = entropy_weight  # coefficient for the entropy bonus term

        # ---- SPO (Simple Policy Optimization) ----
        # When enabled, replaces the PPO clipped surrogate with the SPO
        # objective from Xie et al.  SPO uses a quadratic penalty on the
        # importance-sampling ratio instead of hard clipping.

        self.use_spo = use_simple_policy_optimization

        # ---- Entropy-augmented advantages (Cheng et al.) ----
        # Adds a scaled action-entropy bonus to the advantage, encouraging
        # exploration proportionally to how certain the policy is.

        self.add_entropy_to_advantage = add_entropy_to_advantage
        self.entropy_to_advantage_kappa = entropy_to_advantage_kappa
        self.entropy_to_advantage_scale = entropy_to_advantage_scale

        # ---- Clipped value loss ----

        self.value_clip = value_clip

        # Dummy buffer used solely to track the module's device.
        self.register_buffer('dummy', tensor(0), persistent = False)

    @property
    def device(self):
        """Return the device that this module's parameters live on."""
        return self.dummy.device

    def compute_autoregressive_loss(
        self,
        pred,
        real
    ):
        """Compute the world-model's next-state prediction loss.

        The world model predicts the next state (and next scalar reward) as a
        histogram over bins (HL-Gauss distributional regression).  This method
        compares the predicted histograms ``pred`` with the ground-truth
        continuous values ``real``.

        Args:
            pred: Predicted HL-Gauss logits of shape ``(b, n+1, sr, bins)``.
                  The extra +1 comes from the SOS token position; we drop the
                  last prediction (which has no ground-truth target) with
                  ``[:, :-1]``.
            real: Ground-truth next states+rewards of shape ``(b, n, sr)``.

        Returns:
            Per-timestep scalar loss of shape ``(b, n)``, summed over the
            ``sr`` (state-reward) dimensions.
        """
        batch = pred.shape[0]

        # Drop the last time-step prediction (no target) and flatten sr into batch
        pred = rearrange(pred[:, :-1], 'b n sr l -> (b sr) n l')
        real = rearrange(real, 'b n sr -> (b sr) n')

        loss = self.state_hl_gauss_loss(pred, real, reduction = 'none')

        # Re-aggregate the per-state-dim losses back into per-timestep totals
        return reduce(loss, '(b sr) n -> b n', 'sum', b = batch)

    def compute_done_loss(
        self,
        done_pred,
        dones
    ):
        """Binary cross-entropy loss for predicting episode termination.

        ``dones`` is padded with a False at the start to account for the SOS
        token position (the episode hasn't ended before it begins).

        Args:
            done_pred: Sigmoid probabilities of done, shape ``(b, n+1)``.
            dones:     Ground-truth boolean done flags, shape ``(b, n)``.

        Returns:
            Per-position loss of shape ``(b, n+1)``.
        """
        dones = F.pad(dones, (1, 0), value = False)  # prepend False for SOS position
        return F.binary_cross_entropy(done_pred, dones.float(), reduction = 'none')

    def compute_actor_loss(
        self,
        raw_actions,
        actions,
        old_log_probs,
        returns,
        old_values,
        mask = None
    ):
        """Compute the PPO (or SPO) actor / policy loss.

        This is the core policy-gradient objective.  It computes:
        1. New log-probs under the *current* policy for the actions that were
           taken during rollout.
        2. The importance-sampling ratio ``r(θ) = π_new(a|s) / π_old(a|s)``.
        3. The advantage ``A = returns − V_old(s)`` (optionally normalized).
        4. Either the **PPO clipped surrogate** or the **SPO quadratic penalty**
           objective.
        5. An entropy bonus to encourage exploration.

        Args:
            raw_actions:   Logits / distribution params from the *current* policy,
                           shape ``(b, n, action_dim)``.
            actions:       Actions actually taken during rollout, shape ``(b, n, ...)``.
            old_log_probs: Log-probs of those actions under the *old* (rollout)
                           policy, shape ``(b, n, ...)``.
            returns:       Discounted returns (scalar targets), shape ``(b, n)``.
            old_values:    HL-Gauss logits from the *old* critic at rollout time,
                           shape ``(b, n, num_bins)``.
            mask:          Boolean mask, True for valid (non-padding) positions.

        Returns:
            Per-timestep actor loss, shape ``(b, n)``.
        """

        # Build the action distribution from the current policy's raw outputs
        dist = self.action_type_klass(raw_actions)
        action_log_probs = dist.log_prob(actions)  # log π_new(a|s)

        # ---- Entropy computation ----
        # For non-squashed distributions we use the analytic entropy.
        # For tanh-squashed continuous distributions, the analytic entropy is
        # unavailable, so we approximate it as −log π(a|s) (the "sample entropy").

        entropy = dist.entropy() if not self.squash_continuous else -action_log_probs

        if entropy.ndim == 2:
            entropy = rearrange(entropy, 'b n -> b n 1')  # ensure (b, n, 1) for broadcasting

        # ---- Advantages ----
        # Convert the old critic's HL-Gauss logits to a scalar expected value,
        # then compute A = R − V_old.

        scalar_old_values = self.critic_hl_gauss_loss(old_values)  # expected value from histogram

        advantages = returns - scalar_old_values.detach()  # detach: advantages should not backprop into old values

        # ---- Advantage normalization ----
        # Z-score normalization of advantages is a standard PPO trick.
        # Optionally uses an EMA of running statistics for extra stability.

        if self.normalize_advantages:
            use_ema, momentum = (self.norm_advantages_use_ema, self.norm_advantages_momentum)

            mean, var = get_mean_var(advantages, mask = mask, distributed = self.normalize_advantages_use_batch_stats)

            if use_ema:
                if self.training:
                    # Update running statistics with EMA
                    self.running_advantages_mean.lerp_(mean, momentum)
                    self.running_advantages_var.lerp_(var, momentum)

                mean, var = (self.running_advantages_mean, self.running_advantages_var)

            advantages = normalize_with_mean_var(advantages, mean, var)

        # ---- Entropy-augmented advantages (Cheng et al., 2025) ----
        # Add a scaled entropy bonus directly to advantages.  The bonus is
        # clamped so it never exceeds |A| / κ, preventing the entropy term
        # from dominating the advantage signal.

        if self.add_entropy_to_advantage:
            entropy_scale, kappa = self.entropy_to_advantage_scale, self.entropy_to_advantage_kappa

            entropy_reward = entropy_scale * entropy.detach()
            max_entropy_reward = rearrange(advantages.abs() / kappa, 'b n -> b n 1')

            advantages = einx.add('b n, b n a', advantages, entropy_reward.clamp(max = max_entropy_reward))

        # ---- Importance-sampling ratio ----
        # r(θ) = exp(log π_new − log π_old) = π_new / π_old

        ratios = (action_log_probs - old_log_probs).exp()

        # Ensure 3-D tensors (b, n, a) for consistent broadcasting
        if advantages.ndim == 2:
            advantages = rearrange(advantages, 'b n -> b n 1')

        if ratios.ndim == 2:
            ratios = rearrange(ratios, 'b n -> b n 1')

        # ---- Policy objective: SPO vs PPO ----

        if not self.use_spo:
            # SPO (Simple Policy Optimization) — Xie et al., 2024.
            # Uses a quadratic penalty on (r − 1)² instead of hard clipping.
            # L_SPO = −[ r·A − (r−1)² · |A| / (2ε) ]
            # This smoothly penalizes large deviations from the old policy.
            actor_loss = - (
                ratios * advantages -
                (ratios - 1.).square() * advantages.abs() / (2 * self.eps_clip)
            )

        else:
            # Standard PPO clipped surrogate objective.
            # L_PPO = −min( r·A, clip(r, 1−ε, 1+ε)·A )
            clipped_ratios = ratios.clamp(1 - self.eps_clip, 1 + self.eps_clip)

            surr1 = ratios * advantages
            surr2 = clipped_ratios * advantages

            actor_loss = - torch.min(surr1, surr2)

        # Subtract entropy bonus (maximizing entropy = minimizing −entropy)
        actor_loss = actor_loss - self.entropy_weight * entropy

        # Sum over the action dimension(s) to get a scalar loss per timestep
        actor_loss = reduce(actor_loss, 'b n ... -> b n', 'sum')

        return actor_loss

    def compute_critic_loss(
        self,
        values,
        returns,
        old_values
    ):
        """Compute the clipped critic (value function) loss.

        Uses HL-Gauss distributional regression for the value function, with
        a clipping mechanism inspired by the analysis in:
            "On Analysis of Clipped Critic Loss in Proximal Policy Gradient"
            (https://www.authorea.com/users/855021/articles/1240083)

        The clipping prevents the critic from updating too aggressively
        relative to the old value estimates, analogous to how PPO clips the
        policy ratio.

        The key idea:
          - Compute the HL-Gauss loss both for the raw returns and for returns
            clamped to ``[V_old − clip, V_old + clip]``.
          - Take the minimum of the two losses (conservative update).
          - Zero out the loss when the current value prediction already lies
            between the old value bounds and the returns (no correction needed).

        Args:
            values:     Current critic HL-Gauss logits, shape ``(b, n, num_bins)``.
            returns:    Scalar discounted return targets, shape ``(b, n)``.
            old_values: Old critic HL-Gauss logits from rollout, shape ``(b, n, num_bins)``.

        Returns:
            Per-timestep critic loss, shape ``(b, n)``.
        """
        clip, hl_gauss = self.value_clip, self.critic_hl_gauss_loss

        # Convert HL-Gauss logits to scalar expected values
        scalar_old_values = hl_gauss(old_values)
        scalar_values = hl_gauss(values)

        # Clipping bounds around the old value estimate
        old_values_lo = scalar_old_values - clip
        old_values_hi = scalar_old_values + clip

        # Clamp the return targets to the trust region around old values
        clipped_returns = returns.clamp(old_values_lo, old_values_hi)

        # Compute HL-Gauss loss for both the raw and clipped targets
        clipped_loss = hl_gauss(values, clipped_returns, reduction = 'none')
        loss = hl_gauss(values, returns, reduction = 'none')

        def is_between(mid, lo, hi):
            """True when lo < mid < hi (open interval)."""
            return (lo < mid) & (mid < hi)

        # Zero out the loss when the current value already lies in a
        # "safe zone" between the returns and the clipping bounds —
        # no update is needed in that region.
        critic_loss = torch.where(
            is_between(scalar_values, returns, old_values_lo) |
            is_between(scalar_values, old_values_hi, returns),
            0.,
            torch.min(loss, clipped_loss)  # conservative: take the smaller loss
        )

        return critic_loss

    def forward(
        self,
        state,
        *args,
        actions = None,
        rewards = None,
        reward_dropout: bool | Tensor | None = None,
        prev_action_dropout: bool | Tensor | None = None,
        next_actions = None,
        latent_gene = None,
        world_model_embed_mult = 1.,
        cache = None,
        **kwargs
    ):
        """Forward pass through the unified world-model + actor-critic.

        This method handles both **training** (full sequence) and **inference**
        (single-step with KV-cache) modes.

        High-level flow:
        1. Embed the state, previous actions, and previous rewards.
        2. Run the causal Transformer over the sequence (or a single new
           token when using the KV-cache).
        3. Predict the next state + reward (world model) and episode done.
        4. Compute actor logits and critic value logits from a combination
           of the direct state embedding and the Transformer's contextual
           embedding.

        Args:
            state:                Raw state observations, shape ``(b, n, state_dim)``
                                  (or ``(b, state_dim)`` during cached inference).
            actions:              Previous actions taken by the agent, used as
                                  additional conditioning for the Transformer.
            rewards:              Previous scalar rewards, embedded and added to
                                  the Transformer input.
            reward_dropout:       Per-sample boolean mask or probability — when
                                  True for a given batch element, the reward
                                  embedding is zeroed out.
            prev_action_dropout:  Same, for the previous-action embedding.
            next_actions:         Actions the agent *will* take next, used to
                                  improve the world model's next-state prediction
                                  (teacher-forced during training; dropped out
                                  50% of the time for robustness).
            latent_gene:          Latent gene vector from the evolutionary pool
                                  (required when ``self.evolutionary`` is True).
            world_model_embed_mult: Multiplier applied to the Transformer
                                  embedding before feeding it into actor/critic
                                  heads.  This is ramped up via ``linear_schedule``
                                  during early training.
            cache:                KV-cache from a previous forward pass (for
                                  autoregressive inference).

        Returns:
            A 5-tuple ``(raw_actions, values, state_pred, dones, cache)``:
              - raw_actions: Logits / distribution params, shape ``(b, n, ...)``.
              - values:      Critic HL-Gauss logits, shape ``(b, n, num_bins)``.
              - state_pred:  World-model next-state histogram logits,
                             shape ``(b, n+1, sr, bins)`` (includes SOS position).
              - dones:       Predicted done probabilities, shape ``(b, n+1)``.
              - cache:       Updated KV-cache for autoregressive inference.
        """
        batch, device = state.shape[0], self.device
        sum_embeds = 0.  # accumulator for additive embeddings (actions + rewards)

        # ---- State embedding ----
        state_embed = self.to_state_embed(state)

        # ---- Previous-action embedding (optional conditioning) ----
        if exists(actions):
            action_embeds = self.action_embeds(actions)

            # Handle prev_action_dropout: convert to a per-batch boolean mask
            if not is_tensor(prev_action_dropout):
                prev_action_dropout = tensor(prev_action_dropout, device = device)

            if prev_action_dropout.ndim == 0:
                prev_action_dropout = repeat(prev_action_dropout, '-> b', b = batch)

            # Zero out action embeddings for samples where dropout is active
            if exists(prev_action_dropout):
                action_embeds = multiply('b ..., b -> b ...', action_embeds, (~prev_action_dropout).float())

            sum_embeds = sum_embeds + action_embeds

        # ---- Previous-reward embedding (optional conditioning) ----
        if exists(rewards):
            # Element-wise multiply the scalar reward with the learnable reward
            # embedding vector to project it into the model's embedding space.
            reward_embeds = multiply('..., d -> ... d', rewards, self.reward_embed)

            if reward_embeds.ndim == 1:
                reward_embeds = rearrange(reward_embeds, 'd -> 1 d')

            if reward_embeds.ndim == 2:
                reward_embeds = repeat(reward_embeds, 'n d -> b n d', b = batch)

            # If no explicit reward_dropout mask was passed, sample one via
            # nn.Dropout on a tensor of ones (per-sample Bernoulli mask).
            if not exists(reward_dropout):
                reward_dropout = self.reward_dropout(ones((batch,), device = device)) == 0.

            if not is_tensor(reward_dropout):
                reward_dropout = tensor(reward_dropout, device = device)

            if reward_dropout.ndim == 0:
                reward_dropout = repeat(reward_dropout, ' -> b', b = batch)

            # Zero out reward embeddings for dropped-out samples
            sum_embeds = sum_embeds + multiply('b ..., b -> b ...', reward_embeds, (~reward_dropout).float())

        # ---- Prepend start-of-sequence (SOS) token ----
        # During training (no cache), prepend a learnable SOS embedding so
        # that the first real token has causal context to attend to.
        # During cached inference the SOS was already processed.

        inference_with_cache = exists(cache)

        prepend_embeds = None
        if not inference_with_cache:
            prepend_embeds = repeat(self.world_model_sos_token, 'd -> b 1 d', b = batch)

        # ---- Transformer forward pass ----
        # sum_embeds are added element-wise to the state embedding inside the
        # Transformer wrapper (the ContinuousTransformerWrapper supports this
        # via its ``sum_embeds`` argument).

        embed, cache = self.transformer(
            state,
            *args,
            **kwargs,
            cache = cache,
            input_not_include_cache = True,
            sum_embeds = sum_embeds,
            prepend_embeds = prepend_embeds,
            return_embeddings = True,
            return_intermediates = True
        )

        # ---- World-model next-state prediction ----
        # The world model predicts the next state conditioned on the
        # Transformer's contextual embedding *and* the agent's next action
        # (if available).  Next-actions are randomly dropped out 50% of the
        # time during training so the model learns to predict with or without
        # knowing the upcoming action.

        embed_with_actions = None

        if random() < 0.5:
            next_actions = None  # random dropout of next actions

        if exists(next_actions):
            # Pad next_actions with a zero at the start to align with the
            # SOS-prepended Transformer output.
            next_actions = pad_at_dim(next_actions, (1, 0), value = 0, dim = 1)

            next_action_embeds = self.action_embeds(next_actions)
        else:
            # Use a learnable null token when next actions are unavailable
            seq_len = embed.shape[1]
            next_action_embeds = repeat(self.null_next_action_token, 'd -> b n d', b = batch, n = seq_len)

        # Concatenate Transformer embedding with next-action embedding along
        # the feature dimension — this 2×dim vector feeds the prediction heads.
        embed_with_actions = cat((embed, next_action_embeds), dim = -1)

        # Predict next state+reward histogram and done probability
        state_pred = self.to_pred(embed_with_actions)
        dones = self.to_pred_done(embed_with_actions)

        # ---- Actor-Critic head inputs ----
        # The actor and critic receive a concatenation of:
        #   (a) the *direct* state embedding (skip-connection past the Transformer)
        #   (b) the Transformer's contextual embedding (world-model representation)
        # This gives the heads both local (current-state) and global (sequence-
        # context) information.

        head_input = state_embed

        # ---- Evolutionary conditioning (optional) ----
        if self.evolutionary:
            assert exists(latent_gene)

            # Project the latent gene into embedding space and L2-normalize
            latent_embed = l2norm(self.latent_to_embed(latent_gene))

            if latent_embed.ndim == 2:
                seq_len = head_input.shape[1]
                latent_embed = repeat(latent_embed, 'b d -> b n d', n = seq_len)

            # Only allow 10% of the gradient to flow back into the gene mapper
            # to prevent the RL loss from over-fitting the gene representation.
            latent_embed = frac_gradient(latent_embed, 0.1)
            head_input = cat((head_input, latent_embed), dim = -1)

        # ---- Prepare Transformer embedding for actor/critic ----
        # The world-model embedding is scaled by ``world_model_embed_mult``
        # (which ramps up via a linear schedule) so that early in training the
        # heads rely more on the direct state projection and gradually
        # incorporate the world model's learned representation.

        wm_sched_scale = world_model_embed_mult
        embed_for_actor_critic = embed * wm_sched_scale

        if not inference_with_cache:
            # Remove the SOS token position — the actor/critic heads should
            # only produce outputs aligned with the actual time-steps.
            embed_for_actor_critic = embed_for_actor_critic[:, 1:]

        # Apply fractional gradient to limit how much the actor/critic losses
        # influence the shared Transformer backbone.  The fraction is also
        # scaled by the world-model schedule so that the RL signal's influence
        # on the backbone ramps up in tandem with the embedding contribution.
        actor_embed = frac_gradient(embed_for_actor_critic, self.frac_actor_head_gradient * wm_sched_scale)
        critic_embed = frac_gradient(embed_for_actor_critic, self.frac_critic_head_gradient * wm_sched_scale)

        # ---- Actor head: action logits / distribution parameters ----
        raw_actions = self.action_head(cat((head_input, actor_embed), dim = -1))

        if self.num_set_actions > 1:
            # Reshape from flat to (action_sets, actions_per_set) for
            # environments where the agent selects multiple items per step.
            raw_actions = rearrange(raw_actions, '... (action_sets actions) -> ... action_sets actions', action_sets = self.num_set_actions)

        # ---- Critic head: distributional value estimate ----
        values = self.critic_head(cat((head_input, critic_embed), dim = -1))

        return raw_actions, values, state_pred, dones, cache

# RS Norm (not to be confused with RMSNorm from transformers)
# this was proposed by SimBa https://arxiv.org/abs/2410.09754
# experiments show this to outperform other types of normalization

class RSNorm(Module):
    """Running Statistics Normalization (RS Norm) from the SimBa paper (https://arxiv.org/abs/2410.09754).

    Maintains running mean and variance using Welford's online algorithm, then normalizes
    inputs by subtracting the running mean and dividing by the running standard deviation.
    This is used to normalize state observations and rewards before feeding them into the
    transformer world model, which helps stabilize training when observation magnitudes
    vary across different environments.

    Unlike batch norm or layer norm, RS Norm accumulates statistics across the entire
    training run (not per-batch), making it suitable for RL settings where the data
    distribution shifts as the policy improves. The statistics are updated only during
    training mode.

    Attributes:
        dim: Dimensionality of the input features to normalize.
        eps: Small epsilon for numerical stability when dividing by std.
        step: Counter tracking total number of updates (for Welford's algorithm).
        running_mean: Exponentially tracked mean across all observations seen so far.
        running_variance: Exponentially tracked variance across all observations.
    """

    def __init__(
        self,
        dim,
        eps = 1e-5
    ):
        """Initialize RSNorm with the given feature dimension.

        Args:
            dim: The feature dimension of inputs to normalize.
            eps: Small constant for numerical stability in division by std.
        """
        # equation (3) in https://arxiv.org/abs/2410.09754
        super().__init__()
        self.dim = dim
        self.eps = eps

        # Welford's online algorithm state: step counter starts at 1 to avoid division by zero
        self.register_buffer('step', tensor(1))
        # Running mean initialized to zero; will converge to true mean over time
        self.register_buffer('running_mean', zeros(dim))
        # Running variance initialized to ones (unit variance); converges to true variance
        self.register_buffer('running_variance', ones(dim))

    def inverse_norm(
        self,
        normalized
    ):
        """Denormalize a previously normalized tensor back to the original scale.

        This is the inverse operation of forward(): given normalized = (x - mean) / std,
        this computes x = normalized * std + mean. Used when the critic needs to output
        predictions in the original reward/value scale.

        Args:
            normalized: Tensor that was previously normalized by this RSNorm instance.

        Returns:
            Denormalized tensor in the original observation scale.
        """
        mean = self.running_mean
        variance = self.running_variance
        # Clamp variance to avoid sqrt of negative/zero values, then compute std
        std = variance.clamp(min = self.eps).sqrt()

        return normalized * std + mean

    @torch.no_grad()
    def forward_eval(self, x):
        """Normalize input using current running statistics without updating them.

        Temporarily sets the module to eval mode so that forward() will not update
        the running statistics. This is used during rollouts (inference) where we
        want to normalize observations but not contaminate the running stats with
        potentially correlated sequential data.

        Args:
            x: Input tensor to normalize.

        Returns:
            Normalized tensor using frozen running mean and variance.
        """
        self.eval()
        return self.forward(x)

    def forward(
        self,
        x
    ):
        """Normalize input and optionally update running statistics (when training).

        Normalizes x using the current running mean and variance: (x - mean) / sqrt(var).
        When in training mode, also updates the running statistics using Welford's online
        algorithm (equation 3 from the SimBa paper).

        Welford's update rules (for step t):
            delta     = x_mean - running_mean
            new_mean  = running_mean + delta / t
            new_var   = (t-1)/t * (running_var + delta^2 / t)

        In distributed settings, the observation mean is averaged across all processes
        via maybe_distributed_mean to ensure consistent normalization statistics.

        Args:
            x: Input tensor of shape (..., dim) to normalize.

        Returns:
            Normalized tensor of same shape, with approximately zero mean and unit
            variance given sufficient data.
        """
        assert x.shape[-1] == self.dim, f'expected feature dimension of {self.dim} but received {x.shape[-1]}'

        time = self.step.item()

        mean = self.running_mean
        variance = self.running_variance

        # Normalize: (x - mean) / sqrt(var + eps)
        normed = normalize_with_mean_var(x, mean, variance)

        # In eval mode, just return normalized values without updating statistics
        if not self.training:
            return normed

        # Update running mean and variance using Welford's online algorithm.
        # no_grad because these are statistics updates, not learned parameters.

        with torch.no_grad():

            # Compute mean of new observations across all non-feature dimensions
            new_obs_mean = reduce(x, '... d -> d', 'mean')
            # In distributed training, average the observation mean across all processes
            new_obs_mean = maybe_distributed_mean(new_obs_mean)

            # Welford's online update: delta between new observation mean and running mean
            delta = new_obs_mean - mean

            # Incremental mean update: mean_t = mean_{t-1} + delta / t
            new_mean = mean + delta / time
            # Incremental variance update using Welford's numerically stable formula
            new_variance = (time - 1) / time * (variance + (delta ** 2) / time)

            # Advance the step counter and store updated statistics in buffers
            self.step.add_(1)
            self.running_mean.copy_(new_mean)
            self.running_variance.copy_(new_variance)

        return normed

# GAE

@torch.no_grad()
def calc_gae(
    rewards,
    values,
    masks,
    gamma = 0.99,
    lam = 0.95,
    use_accelerated = None
):
    """Compute Generalized Advantage Estimation (GAE) using parallel associative scan.

    GAE (Schulman et al., 2015) computes TD(lambda) advantages, which provide a
    bias-variance tradeoff between Monte Carlo returns (high variance, no bias)
    and one-step TD returns (low variance, high bias).

    The key formula is:
        delta_t = r_t + gamma * V(s_{t+1}) * mask_t - V(s_t)    (TD residual)
        A_t = sum_{l=0}^{T-t} (gamma * lam)^l * delta_{t+l}     (GAE advantage)
        returns_t = A_t + V(s_t)                                 (TD(lambda) return)

    Instead of computing this recursively (O(T) sequential), this implementation uses
    an associative scan (parallel prefix sum) which runs in O(log T) parallel steps
    on GPU, making it significantly faster for long episodes.

    The mask tensor zeros out terms across episode boundaries so that advantages
    don't leak across separate episodes in the same batch.

    Args:
        rewards: Reward tensor of shape (batch, time).
        values: Value estimates V(s_t) of shape (batch, time).
        masks: Boolean mask tensor; False at episode boundaries (done=True).
        gamma: Discount factor for future rewards (default 0.99).
        lam: GAE lambda for bias-variance tradeoff (default 0.95). lam=1 gives
             Monte Carlo returns, lam=0 gives one-step TD.
        use_accelerated: Whether to use CUDA-accelerated scan. Defaults to True
                         on CUDA tensors.

    Returns:
        returns: TD(lambda) return targets of shape (batch, time), suitable for
                 training the critic. These equal GAE advantages + baseline values.
    """
    assert values.shape[-1] == rewards.shape[-1]
    # Default to CUDA-accelerated scan when tensors are on GPU
    use_accelerated = default(use_accelerated, rewards.is_cuda)

    # Pad values with a zero at the end to get V(s_{T+1}) = 0 (terminal value)
    # Then split into current values V(s_t) and next-step values V(s_{t+1})
    values = F.pad(values, (0, 1), value = 0.)
    values, values_next = values[..., :-1], values[..., 1:]

    # TD residuals: delta_t = r_t + gamma * V(s_{t+1}) * mask_t - V(s_t)
    # The mask zeros out the bootstrap value at episode boundaries
    delta = rewards + gamma * values_next * masks - values

    # Gate coefficients for the associative scan: gamma * lambda * mask
    # These control how much each TD residual contributes to earlier timesteps
    gates = gamma * lam * masks

    # Reverse associative scan computes GAE in O(log T) parallel steps.
    # This is mathematically equivalent to the recursive formula:
    #   A_t = delta_t + (gamma * lam * mask_t) * A_{t+1}
    # but parallelized via the scan primitive.
    scan = AssocScan(reverse = True, use_accelerated = use_accelerated)

    gae = scan(gates, delta)

    # Convert advantages to returns: return_t = A_t + V(s_t)
    returns = gae + values

    return returns

# agent

class Agent(Module):
    """RL Agent that wraps a WorldModelActorCritic with training infrastructure.

    This is the core training agent that combines:
    1. A WorldModelActorCritic transformer model that jointly learns:
       - A world model (autoregressive next-state prediction)
       - An actor (policy) head for action selection
       - A critic (value) head for advantage estimation
    2. An EMA (Exponential Moving Average) copy of the model used for stable
       inference during rollouts (the EMA model is the "behavior policy")
    3. The AdoptAtan2 optimizer with gradient clipping for stable training
    4. RSNorm for state/reward normalization
    5. Optional evolutionary gene pool for population-based training

    Architecture:
        The transformer backbone uses a causal decoder with rotary position
        embeddings. It processes sequences of (state, reward, action) tokens
        autoregressively. The world model embedding can be linearly scheduled
        to start small (since early world model representations are noisy) and
        gradually increase its contribution to actor/critic decisions.

    Training loop (learn method):
        For each learning update, the agent:
        1. Unpacks episode memories into padded batch tensors
        2. Computes GAE returns from rewards and values
        3. Gathers data across distributed processes
        4. Runs multiple PPO epochs over shuffled mini-batches
        5. Each mini-batch computes: actor loss (clipped PPO), critic loss (HL-Gauss),
           world model autoregressive loss, and done-prediction loss
        6. Updates the gene pool if evolutionary mode is active

    Inference (forward method):
        Single-step inference with KV-cache for efficient autoregressive deployment.
        Takes a raw state observation and returns raw action logits + updated cache.
    """

    def __init__(
        self,
        state_dim,
        num_actions,
        reward_range: tuple[float, float],
        epochs,
        max_timesteps,
        batch_size,
        lr,
        betas,
        lam,
        gamma,
        entropy_weight,
        regen_reg_rate,
        cautious_factor,
        eps_clip,
        value_clip,
        ema_decay,
        continuous_actions = False,
        squash_continuous = True,
        critic_pred_num_bins = 100,
        hidden_dim = 48,
        evolutionary = False,
        evolve_every = 1,
        evolve_after_step = 20,
        num_set_actions = 1,
        latent_gene_pool: dict = dict(
            dim = 128,
            num_genes_per_island = 3,
            num_selected = 2,
            tournament_size = 2
        ),
        world_model_attn_dim_head = 16,
        world_model_heads = 4,
        world_model_attn_hybrid_gru = False,
        world_model: dict = dict(
            depth = 4,
            attn_gate_values = True,
            add_value_residual = True,
            learned_value_residual_mix = True
        ),
        actor_critic_world_model: dict = dict(),
        dropout = 0.,
        max_grad_norm = 0.5,
        ema_kwargs: dict = dict(
            update_model_with_ema_every = 1250
        ),
        save_path = './ppo.pt',
        accelerator: Accelerator | None = None,
        actor_loss_weight = 1.,
        critic_loss_weight = 1.,
        autoregressive_loss_weight = 1.,
        world_model_embed_linear_schedule: (
            float |                 # 1. fully at this step
            tuple[float, float] |   # min step to this max step from 0. to 1.
            None
        ) = None
    ):
        """Initialize the Agent with model, optimizer, and training configuration.

        Args:
            state_dim: Dimensionality of the environment state/observation vector.
            num_actions: Number of discrete actions (or continuous action dim).
            reward_range: (min, max) tuple for critic value prediction range (HL-Gauss).
            epochs: Number of PPO epochs per learning update.
            max_timesteps: Maximum episode length (used for positional encoding).
            batch_size: Mini-batch size for PPO updates.
            lr: Learning rate for the AdoptAtan2 optimizer.
            betas: Adam-style beta coefficients for the optimizer.
            lam: GAE lambda parameter (bias-variance tradeoff, 0=TD(0), 1=MC).
            gamma: Discount factor for future rewards.
            entropy_weight: Coefficient for entropy bonus in the actor loss.
            regen_reg_rate: Regenerative regularization rate for AdoptAtan2.
            cautious_factor: Cautious update factor for AdoptAtan2 optimizer.
            eps_clip: PPO clipping epsilon for the surrogate objective.
            value_clip: Clipping range for value function updates.
            ema_decay: Decay rate for the EMA model (higher = slower update).
            continuous_actions: Whether action space is continuous (vs discrete).
            squash_continuous: Whether to squash continuous actions via tanh.
            critic_pred_num_bins: Number of bins for HL-Gauss distributional critic.
            hidden_dim: Hidden dimension of the transformer backbone.
            evolutionary: Whether to use evolutionary gene pool.
            evolve_every: Evolve the gene pool every N learning steps.
            evolve_after_step: Only start evolution after this many steps.
            num_set_actions: Number of action sets (for multi-discrete action spaces).
            latent_gene_pool: Config dict for LatentGenePool if evolutionary=True.
            world_model_attn_dim_head: Attention head dimension for world model.
            world_model_heads: Number of attention heads in the world model.
            world_model_attn_hybrid_gru: Whether to use a hybrid GRU+attention.
            world_model: Config dict for the transformer Decoder layers.
            actor_critic_world_model: Extra kwargs for WorldModelActorCritic.
            dropout: Dropout rate for attention and feedforward layers.
            max_grad_norm: Maximum gradient norm for gradient clipping.
            ema_kwargs: Extra kwargs for EMA (e.g., update_model_with_ema_every).
            save_path: File path for saving model checkpoints.
            accelerator: HuggingFace Accelerator for distributed training.
            actor_loss_weight: Weight for the actor (policy) loss component.
            critic_loss_weight: Weight for the critic (value) loss component.
            autoregressive_loss_weight: Weight for world model + done prediction losses.
            world_model_embed_linear_schedule: Schedule for gradually increasing the
                world model embedding contribution to actor/critic. Can be a single
                float (step at which to reach full weight) or (start_step, end_step).
        """
        super().__init__()

        self.model_dim = hidden_dim

        # Evolutionary gene pool: each "gene" is a latent vector that conditions
        # the policy, enabling population-based exploration of behavioral strategies
        self.gene_pool = None

        self.evolutionary = evolutionary
        self.evolve_every = evolve_every
        self.evolve_after_step = evolve_after_step

        if evolutionary:
            self.gene_pool = LatentGenePool(**latent_gene_pool)

        # Optional hybrid GRU module that folds into attention layers for combining
        # the recurrent inductive bias of GRUs with the long-range attention mechanism
        maybe_gru = GRU(hidden_dim, world_model_attn_dim_head * world_model_heads, batch_first = True) if world_model_attn_hybrid_gru else None

        # The core model: a transformer-based world model with actor and critic heads.
        # The transformer backbone is a causal decoder that processes sequences of
        # (state, reward, action) tokens. It outputs:
        #   - state_pred: next-state prediction (world model, autoregressive)
        #   - raw_actions: action logits/params (actor head)
        #   - values: value estimates as distributional bins (critic head, HL-Gauss)
        # The critic uses HL-Gauss (histogram loss with Gaussian smoothing) for
        # distributional value prediction, which is more stable than scalar regression.
        self.model = WorldModelActorCritic(
            num_actions = num_actions,
            num_set_actions = num_set_actions,
            continuous_actions = continuous_actions,
            squash_continuous = squash_continuous,
            critic_dim_pred = critic_pred_num_bins,      # Number of bins for distributional critic
            critic_min_max_value = reward_range,          # Value range for the HL-Gauss bins
            state_dim = state_dim,
            entropy_weight = entropy_weight,
            eps_clip = eps_clip,
            value_clip = value_clip,
            evolutionary = evolutionary,
            dim_latent_gene = self.gene_pool.dim_gene if evolutionary else None,
            transformer = ContinuousTransformerWrapper(
                dim_in = state_dim,
                dim_out = None,
                max_seq_len = max_timesteps,
                probabilistic = True,                     # Output distribution params (mean + variance)
                attn_layers = Decoder(
                    dim = hidden_dim,
                    rotary_pos_emb = True,                # Rotary positional embeddings for length generalization
                    attn_dropout = dropout,
                    ff_dropout = dropout,
                    verbose = False,
                    attn_hybrid_fold_axial_dim = 1,       # Fold dimension for hybrid attention
                    attn_hybrid_module = maybe_gru,       # Optional GRU hybridized with attention
                    attn_dim_head = world_model_attn_dim_head,
                    heads = world_model_heads,
                    **world_model
                )
            ),
            **actor_critic_world_model
        )

        # action related

        self.continuous_actions = continuous_actions

        # State + reward normalization: RSNorm normalizes the concatenated (state, reward)
        # vector, hence dim = state_dim + 1 (the +1 is for the scalar reward channel)

        self.rsnorm = RSNorm(state_dim + 1)

        # EMA (Exponential Moving Average) model: a slow-moving copy of the online model
        # used as the behavior policy during rollouts. This provides more stable actions
        # than the rapidly-updating online model. include_online_model=False means only
        # the EMA shadow weights are stored (saves memory). action_type_klass is forwarded
        # so the EMA model can create the correct action distribution type.
        self.ema_model = EMA(self.model, beta = ema_decay, include_online_model = False, forward_method_names = {'action_type_klass'}, **ema_kwargs)

        # AdoptAtan2 optimizer: a variant of Adam that uses atan2 for update direction
        # (rotation-equivariant), with regenerative regularization and cautious updates
        # for more stable RL training
        self.optimizer = AdoptAtan2(self.model.parameters(), lr = lr, betas = betas, regen_reg_rate = regen_reg_rate, cautious_factor = cautious_factor)

        self.max_grad_norm = max_grad_norm

        # Hook the EMA update into the optimizer's post-step, so the EMA model
        # is updated after every gradient step automatically
        self.ema_model.add_to_optimizer_post_step_hook(self.optimizer)

        # accelerator

        self.accelerator = accelerator

        if not exists(accelerator):
            self.clip_grad_norm_ = nn.utils.clip_grad_norm_
        else:
            self.clip_grad_norm_ = accelerator.clip_grad_norm_

        # learning hparams

        self.batch_size = batch_size

        self.epochs = epochs

        self.lam = lam
        self.gamma = gamma
        self.entropy_weight = entropy_weight

        self.eps_clip = eps_clip
        self.value_clip = value_clip

        self.save_path = Path(save_path)

        self.register_buffer('step', tensor(0))
        self.to(accelerator.device)

        # slowly titrate in the world model embed into actor / critic, as initially it won't provide much value

        self.world_model_sched = None

        if exists(world_model_embed_linear_schedule):
            embed_mult_range = world_model_embed_linear_schedule

            if isinstance(embed_mult_range, float):
                embed_mult_range = (0., embed_mult_range)

            self.world_model_sched = linear_schedule(*embed_mult_range, 1.)

        # loss weights

        self.actor_loss_weight = actor_loss_weight
        self.critic_loss_weight = critic_loss_weight
        self.autoregressive_loss_weight = autoregressive_loss_weight

    @property
    def device(self):
        return self.step.device

    @property
    def world_model_embed_mult(self):
        if not exists(self.world_model_sched):
            return 1.

        return self.world_model_sched(self.step.item())

    def save(self):
        if not self.accelerator.is_main_process:
            return

        torch.save({
            'model': self.model.state_dict(),
        }, str(self.save_path))

    def load(self):
        if not self.save_path.exists():
            return

        data = torch.load(str(self.save_path), weights_only = True)

        self.model.load_state_dict(data['model'])

    def learn(
        self,
        memories: list[list[Memory]],
        episode_lens,
        gene_ids,
        reward_dropouts,
        prev_action_dropouts,
        fitnesses = None
    ):
        """Run PPO training updates on collected episode memories.

        This is the core training loop that implements PPO (Proximal Policy Optimization)
        combined with world model training. The method:

        1. Unpacks episode memories into padded batch tensors
        2. Converts distributional critic values to scalars via HL-Gauss
        3. Computes GAE (Generalized Advantage Estimation) returns
        4. Gathers data across distributed processes (if multi-GPU)
        5. Creates a DataLoader and runs multiple PPO epochs over shuffled mini-batches
        6. For each mini-batch, computes four loss components:
           - Actor loss: PPO clipped surrogate objective with entropy bonus
           - Critic loss: HL-Gauss distributional value prediction
           - World model loss: autoregressive next-state prediction
           - Done prediction loss: binary cross-entropy for episode termination
        7. Applies gradient clipping and optimizer step
        8. Updates RSNorm statistics on a deep copy (copied back at the end)
        9. Optionally evolves the gene pool based on fitness scores

        Args:
            memories: List of episodes, each being a list of Memory namedtuples
                containing (state, action, log_prob, reward, is_boundary, value).
            episode_lens: Tensor of actual episode lengths for masking padded sequences.
            gene_ids: Tensor of gene IDs for each episode (for evolutionary training).
            reward_dropouts: Boolean tensor indicating which episodes drop rewards
                (forces world model to predict without reward signal).
            prev_action_dropouts: Boolean tensor indicating which episodes drop
                previous actions (forces world model to predict without action history).
            fitnesses: Optional tensor of fitness scores per gene for evolution.
        """

        model, optimizer = self.model, self.optimizer

        # HL-Gauss loss module: converts distributional critic bin-predictions to
        # scalar values, and also computes the distributional regression loss
        hl_gauss = self.model.critic_hl_gauss_loss

        # Retrieve and prepare data from memory for training.
        # memories is list[list[Memory]] - outer list is episodes, inner list is timesteps.
        # Each Memory is a namedtuple: (state, action, log_prob, reward, is_boundary, value)

        def stack_and_to_device(t):
            return stack(t).to(self.device)

        # For each episode, stack all timestep-level tensors into episode-level tensors
        def stack_memories(episode_memories):
            return tuple(map(stack_and_to_device, zip(*episode_memories)))

        memories = map(stack_memories, memories)

        # Unzip the episode-level tuples and pad to uniform length across episodes.
        # pad_sequence pads each field to the length of the longest episode in the batch.
        (
            states,           # (num_episodes, max_timesteps, state_dim)
            actions,          # (num_episodes, max_timesteps, ...) - action shape varies
            old_log_probs,    # (num_episodes, max_timesteps) - log probs from behavior policy
            rewards,          # (num_episodes, max_timesteps) - scalar rewards
            is_boundaries,    # (num_episodes, max_timesteps) - True at episode boundaries
            values,           # (num_episodes, max_timesteps, num_bins) - distributional value bins
        ) = tuple(map(pad_sequence, zip(*memories)))

        # Mask is True where data is valid (not at episode boundaries/padding)
        masks = ~is_boundaries

        # Calculate Generalized Advantage Estimation (GAE) returns.
        # First convert distributional critic bins to scalar values via HL-Gauss expectation
        scalar_values = hl_gauss(values)

        # Compute TD(lambda) returns using parallel associative scan
        returns = calc_gae(
            rewards = rewards,
            masks = masks,
            lam = self.lam,
            gamma = self.gamma,
            values = scalar_values,
            use_accelerated = False   # CPU scan for reliability; GPU scan can be enabled
        )

        # All-gather: in distributed training, each process collected a shard of episodes.
        # We need to gather all episodes from all processes so each process trains on
        # the full dataset. Variable-length sequences are first padded to uniform size
        # across processes, then all-gathered along the batch dimension.

        data_tensors = (
            states,
            actions,
            rewards,
            old_log_probs,
            returns,
            values,
            is_boundaries,
            gene_ids,
            episode_lens,
            reward_dropouts,
            prev_action_dropouts
        )

        if is_distributed():
            # For multi-dim tensors, pad the sequence dimension to max across processes
            data_tensors = tuple(gather_sizes_and_pad_to(t, dim = 1) if t.ndim > 1 else t for t in data_tensors)
            # All-gather along batch dimension so every process has the complete dataset
            data_tensors = tuple(first(all_gather_variable_dim(t, dim = 0)) for t in data_tensors)

        # Create a standard PyTorch dataset and dataloader for PPO mini-batch training.
        # The transformer world model processes entire episodes at once (not sliding windows),
        # which lets it learn temporal dependencies across the full episode context.

        dataset = TensorDataset(*data_tensors)

        dl = DataLoader(dataset, batch_size = self.batch_size, shuffle = True)

        # Deep copy RSNorm so we can update its statistics during training without
        # affecting the version used for inference. The updated copy is loaded back
        # into self.rsnorm after all epochs complete.
        rsnorm_copy = deepcopy(self.rsnorm)

        # Wrap model, rsnorm copy, optimizer, and dataloader with Accelerator for
        # distributed training (handles DDP wrapping, gradient sync, etc.)

        if exists(self.accelerator):
            wrapped_model, wrapped_rsnorm_copy, optimizer, dl = self.accelerator.prepare(model, rsnorm_copy, optimizer, dl)

        wrapped_model.train()
        wrapped_rsnorm_copy.train()

        # PPO outer loop: run multiple epochs over the same collected data.
        # Standard PPO uses 3-10 epochs; more epochs extract more learning from
        # each batch of experience but risk overfitting to stale data.
        for _ in range(self.epochs):
            # Inner loop: iterate over shuffled mini-batches of episodes
            for (
                states,
                actions,
                rewards,
                old_log_probs,
                returns,
                old_values,
                dones,
                gene_ids,
                episode_lens,
                reward_dropout,
                prev_action_dropout
             ) in dl:

                # Look up latent gene embeddings for evolutionary conditioning
                latent_gene = None

                if self.evolutionary:
                    latent_gene = self.gene_pool[gene_ids]

                # Create a boolean mask for valid timesteps (True where t < episode_len)
                # This masks out padding positions in variable-length episodes
                seq = arange(states.shape[1], device = self.device)
                mask = less('n, b -> b n', seq, episode_lens)

                # Shift actions right by 1 to create "previous action" input for the
                # world model. The first position gets a padding value (-1 for discrete,
                # 0 for continuous) since there's no previous action at t=0.
                prev_actions = pad_at_dim(
                    actions,
                    (1, -1),
                    dim = 1,
                    value = 0. if self.continuous_actions else -1
                )

                # Similarly shift rewards right by 1: the model at timestep t receives
                # the reward from timestep t-1 (causal: can't see current reward)
                rewards = F.pad(rewards, (1, -1), value = 0.)

                # Pack state and reward into a single tensor for RSNorm normalization,
                # then unpack. This ensures state and reward are normalized jointly.
                states_with_rewards, inverse_pack = pack_with_inverse((states, rewards), 'b n *')

                # Normalize using frozen RSNorm stats (no stat update during forward pass)
                states_with_rewards = self.rsnorm.forward_eval(states_with_rewards)

                # Unpack back into normalized states and normalized rewards
                states, rewards = inverse_pack(states_with_rewards)

                # Forward pass through the world model + actor + critic.
                # Returns: raw action logits, value bin logits, predicted next states,
                # done predictions, and KV-cache (unused during training).
                # next_actions conditions the world model's state prediction on the
                # action actually taken, making the world model "interactable".
                raw_actions, values, states_with_rewards_pred, done_pred, _ = wrapped_model(
                    states,
                    rewards = rewards,
                    reward_dropout = reward_dropout,
                    prev_action_dropout = prev_action_dropout,
                    actions = prev_actions,
                    latent_gene = latent_gene,
                    next_actions = actions, # prediction of the next state needs to be conditioned on the agent's chosen action on that state, and will make the world model interactable
                    mask = mask,
                    world_model_embed_mult = self.world_model_embed_mult
                )

                # === LOSS 1: World model autoregressive loss ===
                # The transformer predicts the next (state, reward) at each timestep.
                # Loss is the negative log-likelihood of the Gaussian prediction.
                # This trains the shared transformer backbone to understand dynamics.

                world_model_loss = model.compute_autoregressive_loss(
                    states_with_rewards_pred,
                    states_with_rewards
                )

                # Only compute loss on valid (non-padded) timesteps
                world_model_loss = world_model_loss[mask]

                # === LOSS 2: Done (termination) prediction loss ===
                # The model learns to predict episode termination, which is useful for
                # the world model to understand episode boundaries. The done_pred has
                # an extra token (from SOS), so the mask is padded with True at start.

                done_pred_mask = F.pad(mask, (1, 0), value = True)

                pred_done_loss = model.compute_done_loss(done_pred, dones)
                pred_done_loss = pred_done_loss[done_pred_mask]

                # === LOSS 3: PPO Actor (policy) loss ===
                # Clipped surrogate objective: clips the probability ratio r_t(theta) to
                # [1-eps, 1+eps] to prevent destructively large policy updates.
                # Also includes an entropy bonus to encourage exploration.

                actor_loss = model.compute_actor_loss(
                    raw_actions,          # Current policy's action logits
                    actions,              # Actions actually taken during rollout
                    old_log_probs,        # Log probs from behavior policy (EMA model)
                    returns,              # GAE return targets
                    old_values,           # Value estimates from behavior policy
                    mask = mask
                )

                # === LOSS 4: Critic (value function) loss ===
                # HL-Gauss distributional loss: predicts value as a distribution over bins
                # rather than a scalar, which provides more stable gradients.
                # Includes value clipping to prevent the critic from changing too rapidly.

                critic_loss = model.compute_critic_loss(
                    values,               # Current critic's value bin logits
                    returns,              # GAE return targets
                    old_values,           # Previous critic bin logits (for clipping)
                )

                # === Combine all losses ===
                # Actor and critic losses are weighted and masked to valid timesteps.
                # World model and done losses are separately weighted by autoregressive_loss_weight.

                actor_critic_loss = (
                    actor_loss * self.actor_loss_weight +
                    critic_loss * self.critic_loss_weight
                )[mask]

                loss = (
                    actor_critic_loss.mean() +
                    (world_model_loss.mean() + pred_done_loss.mean()) * self.autoregressive_loss_weight
                )

                # Backpropagation: use accelerator.backward for distributed gradient sync
                if exists(self.accelerator):
                    self.accelerator.backward(loss)
                else:
                    loss.backward()

                # Gradient clipping: prevents exploding gradients which are common in RL
                # due to high-variance returns and changing data distributions

                self.clip_grad_norm_(wrapped_model.parameters(), self.max_grad_norm)

                # Optimizer step: AdoptAtan2 with cautious updates + regenerative reg.
                # The EMA model is automatically updated via the post-step hook.

                optimizer.step()
                optimizer.zero_grad()

                # Re-normalize any weight-normed layers to maintain unit norm constraints

                norm_weights_(self)

                # Log all loss components for monitoring training progress

                logs = dict(
                    actor_loss = actor_loss.mean(),
                    critic_loss = critic_loss.mean(),
                    autoreg_loss = world_model_loss.mean(),
                    pred_done_loss = pred_done_loss.mean()
                )

                # Update RSNorm statistics on the deep copy using valid timesteps.
                # This runs RSNorm in training mode, updating running mean/variance.
                # The copy is used so inference normalization stays stable during training.

                wrapped_rsnorm_copy(states_with_rewards[mask])

                # Evolutionary gene pool update: apply tournament selection and crossover
                # to evolve the latent gene vectors based on cumulative fitness scores.
                # Only evolves after a warmup period and at specified intervals.

                if (
                    self.evolutionary and
                    exists(fitnesses) and
                    self.step.item() > self.evolve_after_step and
                    divisible_by(self.step.item(), self.evolve_every)
                ):
                    self.gene_pool.evolve_(fitnesses)

                    logs.update(fitnesses = fitnesses)

                self.accelerator.log(logs)

        # Copy the updated RSNorm statistics back from the training copy to the
        # main RSNorm used during inference/rollouts
        self.rsnorm.load_state_dict(rsnorm_copy.state_dict())

        # Increment the global training step counter
        self.step.add_(1)

    def forward(
        self,
        state,
        reward = None,
        hiddens = None,
        latent_gene_id = 0
    ):
        """Single-step inference for deployment with KV-cache.

        Takes a single state observation (and optionally the previous reward) and
        returns raw action logits. Uses the online model (not EMA) and maintains
        a KV-cache across calls for efficient autoregressive inference.

        The state is normalized using RSNorm (without updating statistics), then
        passed through the world model transformer with the cached hidden states.
        The cache grows by one token each call, enabling O(1) per-step inference
        instead of reprocessing the entire history.

        Args:
            state: Raw state observation as numpy array or tensor of shape (state_dim,).
            reward: Previous reward scalar (optional; padded with 0 if not provided).
            hiddens: KV-cache from the previous forward call (None on first step).
            latent_gene_id: Which gene to condition on (for evolutionary mode).

        Returns:
            raw_actions: Raw action logits/params of shape (num_actions,) or
                (num_set_actions, num_actions).
            next_hiddens: Updated KV-cache to pass to the next forward call.
        """

        # Look up the latent gene vector if using evolutionary gene pool
        latent_gene = None
        if self.evolutionary:
            latent_gene = self.gene_pool[latent_gene_id]
            latent_gene = rearrange(latent_gene, 'd -> 1 d')  # Add batch dim

        # Convert numpy state to tensor and reshape to (batch=1, seq=1, state_dim)
        state = from_numpy(state)
        state = state.to(self.device)
        state = rearrange(state, 'd -> 1 1 d')

        has_reward = exists(reward)

        # If no reward provided (e.g., first timestep), pad state with a zero
        # in the reward channel so RSNorm can still process the full vector
        if not has_reward:
            state = F.pad(state, (0, 1), value = 0.)

        # Normalize the concatenated (state, reward) vector using frozen RSNorm stats
        normed_state_with_reward = self.rsnorm.forward_eval(state)

        # Split back into normalized state and normalized reward
        normed_state = normed_state_with_reward[..., :-1]

        if has_reward:
            reward = normed_state_with_reward[..., -1:]

        # Forward through the world model with KV-cache for efficient inference.
        # The cache contains past keys/values so we only process the new token.
        raw_actions, *_, next_hiddens = self.model(
            normed_state,
            rewards = reward,
            latent_gene = latent_gene,
            cache = hiddens,
        )

        # Remove batch and sequence dimensions: (1, 1, ...) -> (...)
        raw_actions = rearrange(raw_actions, '1 1 ... -> ...')

        return raw_actions, next_hiddens

# main

class Learner(Module):
    """Top-level training orchestrator for the RL agent.

    The Learner manages the complete training loop:
    1. Creates and configures the Agent (world model + actor-critic + optimizer)
    2. Manages environment interaction (rollouts) using the EMA behavior policy
    3. Handles discrete-to-continuous action mapping when discretizing continuous spaces
    4. Distributes episode-gene rollouts across processes for parallel data collection
    5. Implements the main training loop:
       - Collect episodes by rolling out the EMA policy in the environment
       - Compute GAE returns from collected rewards and value estimates
       - Call agent.learn() to run PPO updates over the collected data
       - Periodically save model checkpoints

    Key design decisions:
    - The EMA model (not the online model) is used for rollouts, providing more
      stable behavior during data collection while the online model trains rapidly
    - Reward and action dropout are precomputed per-episode and applied consistently
      throughout each episode, training the world model to be robust to missing info
    - Truncation vs termination is handled properly: truncated episodes get a
      bootstrap value appended for correct GAE computation
    - Curiosity rewards (based on world model prediction entropy) can be added
      to encourage exploration of novel states
    - In distributed training, episode-gene pairs are sharded across processes,
      with each process collecting its subset of rollouts independently

    The forward() method is the main entry point - call it with an environment
    and it will train for the specified number of updates.
    """

    def __init__(
        self,
        state_dim,
        num_actions,
        reward_range,
        world_model: dict,
        num_set_actions = 1,
        continuous_actions = False,
        discretize_continuous = True,
        continuous_discretized_bins = 50,
        squash_continuous = True,
        continuous_actions_clamp: tuple[float, float] | None = None,
        evolutionary = False,
        evolve_every = 10,
        evolve_after_step = 20,
        reward_dropout_prob = 0.5,
        action_dropout_prob = 0.5,
        curiosity_reward_weight = 0.,
        latent_gene_pool: dict | None = None,
        max_timesteps = 500,
        batch_size = 8,
        num_episodes_per_update = 64,
        lr = 0.0008,
        betas = (0.9, 0.99),
        lam = 0.95,
        gamma = 0.99,
        eps_clip = 0.2,
        value_clip = 0.4,
        entropy_weight = .01,
        regen_reg_rate = 1e-4,
        cautious_factor = 0.1,
        epochs = 3,
        ema_decay = 0.9,
        save_every = 100,
        accelerate_kwargs: dict = dict(),
        agent_kwargs: dict = dict()
    ):
        """Initialize the Learner with environment specs and training configuration.

        Args:
            state_dim: Dimensionality of environment observations.
            num_actions: Number of discrete actions, or dimension of continuous action space.
            reward_range: (min, max) expected reward range for HL-Gauss critic bins.
            world_model: Config dict for the transformer Decoder (depth, etc.).
            num_set_actions: Number of independent action sets (for multi-discrete spaces).
            continuous_actions: Whether the action space is continuous.
            discretize_continuous: If True and continuous, discretize actions into bins.
            continuous_discretized_bins: Number of bins for discretized continuous actions.
            squash_continuous: Whether to apply tanh squashing to continuous actions.
            continuous_actions_clamp: (min, max) clamp range for continuous actions.
            evolutionary: Whether to use evolutionary gene pool for behavioral diversity.
            evolve_every: Evolve gene pool every N training steps.
            evolve_after_step: Start evolution only after this many training steps.
            reward_dropout_prob: Probability of dropping reward input per episode
                (trains world model to predict without reward signal).
            action_dropout_prob: Probability of dropping prev action input per episode
                (trains world model to predict without action history).
            curiosity_reward_weight: Weight for curiosity bonus based on world model
                state prediction entropy. 0 = no curiosity reward.
            latent_gene_pool: Config dict for LatentGenePool (if evolutionary=True).
            max_timesteps: Maximum episode length (for positional encoding limit).
            batch_size: Mini-batch size for PPO training.
            num_episodes_per_update: Number of episodes to collect before each update.
            lr: Learning rate for AdoptAtan2 optimizer.
            betas: Adam-style beta coefficients.
            lam: GAE lambda (bias-variance tradeoff).
            gamma: Discount factor for future rewards.
            eps_clip: PPO clipping epsilon.
            value_clip: Value function clipping range.
            entropy_weight: Entropy bonus coefficient for exploration.
            regen_reg_rate: Regenerative regularization rate for optimizer.
            cautious_factor: Cautious update factor for optimizer.
            epochs: Number of PPO epochs per learning update.
            ema_decay: EMA decay rate for the behavior policy.
            save_every: Save checkpoint every N learning updates.
            accelerate_kwargs: Extra kwargs for HuggingFace Accelerator.
            agent_kwargs: Extra kwargs passed to Agent constructor.
        """
        super().__init__()

        assert divisible_by(num_episodes_per_update, batch_size)

        # Initialize HuggingFace Accelerator for distributed training (DDP, mixed precision, etc.)
        self.accelerator = Accelerator(**accelerate_kwargs)

        # Discrete-to-continuous action mapping: when the environment has continuous
        # actions but we want to discretize them (often more stable for transformers),
        # we create a lookup table that maps discrete bin indices to continuous values.
        # The agent outputs discrete actions, and the Learner converts them to
        # continuous values before sending to the environment.

        # todo - move logic onto Agent so during deployment mapping is taken care of there

        self.discrete_to_continuous = None

        if continuous_actions and discretize_continuous:
            # Internally treat as discrete: the agent selects bin indices
            continuous_actions = False
            num_set_actions = num_actions  # fix this later, num actions for continuous should be 1
            num_actions = continuous_discretized_bins
            assert exists(continuous_actions_clamp)

            # Create evenly-spaced bins spanning the continuous action range
            min_val, max_val = continuous_actions_clamp
            self.discrete_to_continuous = torch.linspace(min_val, max_val, continuous_discretized_bins)

        self.num_set_actions = num_set_actions

        self.agent = Agent(
            state_dim = state_dim,
            num_set_actions = num_set_actions,
            num_actions = num_actions,
            continuous_actions = continuous_actions,
            squash_continuous = squash_continuous,
            reward_range = reward_range,
            world_model = world_model,
            evolutionary = evolutionary,
            evolve_every = evolve_every,
            evolve_after_step = evolve_after_step,
            latent_gene_pool = latent_gene_pool,
            epochs = epochs,
            max_timesteps = max_timesteps,
            batch_size = batch_size,
            lr = lr,
            betas = betas,
            lam = lam,
            gamma = gamma,
            entropy_weight = entropy_weight,
            regen_reg_rate = regen_reg_rate,
            cautious_factor = cautious_factor,
            eps_clip = eps_clip,
            value_clip = value_clip,
            ema_decay = ema_decay,
            accelerator = self.accelerator,
            **agent_kwargs
        )
        
        self.num_episodes_per_update = num_episodes_per_update

        self.max_timesteps = max_timesteps

        # Parallelizing episode-gene rollouts across distributed processes.
        # Each rollout is an (episode_index, gene_id) pair. With N episodes and G genes,
        # there are N*G total rollouts. These are distributed evenly across P processes.

        num_processes = self.accelerator.num_processes
        process_index = self.accelerator.process_index

        # Create all (episode, gene) pairs via Cartesian product
        genes_arange = arange(self.agent.gene_pool.num_genes if exists(self.agent.gene_pool) else 1)
        episodes_arange = arange(num_episodes_per_update)

        episode_genes = torch.cartesian_prod(episodes_arange, genes_arange)

        num_rollouts = episode_genes.size(0)

        assert episode_genes.size(0) >= num_processes

        # Distribute rollouts evenly across processes with remainder handling.
        # E.g., 5 rollouts across 3 processes -> split sizes (2, 2, 1)

        split_sizes = (
            full((num_processes,), num_rollouts // num_processes) +
            (arange(num_processes) < (num_rollouts % num_processes))
        )

        sharded_episode_genes = episode_genes.split(split_sizes.tolist(), dim = 0)

        # Each process only runs its assigned subset of (episode, gene) rollouts
        self.episode_genes_for_process = sharded_episode_genes[process_index].tolist()

        # environment

        self.num_actions = num_actions
        self.continuous_actions = continuous_actions
        self.continuous_actions_clamp = continuous_actions_clamp

        # reward dropout for the world models

        self.reward_dropout_prob = reward_dropout_prob

        # action dropout for world models

        self.action_dropout_prob = action_dropout_prob

        # weight for curiosity reward, based on entropy of state prediction

        self.curiosity_reward_weight = curiosity_reward_weight

        # saving agent

        self.save_every = save_every

        # move to device

        self.to(self.device)

    @property
    def device(self):
        return self.accelerator.device

    def forward(
        self,
        env: object,
        num_learning_updates: int,
        seed = None,
        max_timesteps = None
    ):
        """Main training loop: collect episodes, compute advantages, update agent.

        This is the top-level entry point for training. For each learning update:
        1. Sync random seeds across distributed processes for reproducibility
        2. Precompute per-episode reward/action dropout masks
        3. Roll out the EMA behavior policy in the environment to collect episodes
        4. For each timestep: query the model for action + value, step environment,
           store memory, handle truncation/termination
        5. After all episodes: synchronize across processes, compute GAE, run PPO

        The method handles both evolutionary and non-evolutionary training modes.
        In evolutionary mode, each gene is evaluated on the same set of episode seeds,
        and fitness scores are aggregated across processes for gene pool evolution.

        Args:
            env: Gymnasium-compatible environment with reset() and step() methods.
            num_learning_updates: Total number of collect-and-learn cycles to run.
            seed: Optional random seed for reproducibility.
            max_timesteps: Override for maximum episode length (defaults to self.max_timesteps).
        """
        has_curiosity_reward = self.curiosity_reward_weight > 0.
        max_timesteps = default(max_timesteps, self.max_timesteps)

        # Unpack frequently-used references for cleaner code
        agent, device, num_episodes_per_update, is_main = self.agent, self.device, self.num_episodes_per_update, self.accelerator.is_main_process

        # Accumulate memories across all episodes before each learning update
        memories = []          # list[list[Memory]] - outer=episodes, inner=timesteps
        episode_lens = []      # actual length of each episode
        gene_ids = []          # which gene was used for each episode
        one_update_reward_dropouts = []   # per-episode reward dropout flags
        one_update_action_dropouts = []   # per-episode action dropout flags

        if exists(seed):
            torch.manual_seed(seed)
            np.random.seed(seed)

        # Use the EMA model as behavior policy for more stable rollouts
        agent.eval()
        model = agent.ema_model

        # Evolutionary mode: track fitness of each gene across episodes

        num_genes = 1
        fitnesses = None

        # === Main training loop: collect experience then learn ===

        for learning_update in tqdm(range(num_learning_updates), desc = 'updates', position = 0, disable = not is_main):

            # Sync random seed across all processes so dropout masks and episode seeds
            # are identical, ensuring reproducible and consistent behavior
            seed = maybe_sync_seed(device)
            torch.manual_seed(seed)

            if agent.evolutionary:
                num_genes = agent.gene_pool.num_genes

                # Fitness accumulator: tracks total reward per gene across episodes
                fitnesses = zeros((num_genes,), device = device)

                # In evolutionary mode, all genes are evaluated on the same episode seeds
                # for fair comparison. Seeds are synced across processes via the shared RNG.
                episode_seeds = torch.randint(0, int(1e7), (num_episodes_per_update,))

            # Precompute per-episode reward dropouts: a boolean mask indicating which
            # episodes will have their reward input zeroed out. This trains the world
            # model to predict state transitions without relying on reward information.

            reward_dropouts = torch.rand((num_episodes_per_update,), device = device) < self.reward_dropout_prob

            # Precompute per-episode action dropouts: similarly, some episodes will have
            # previous actions zeroed out, forcing the world model to predict without
            # knowing what action was taken (useful for learning environment dynamics).

            action_dropouts = torch.rand((num_episodes_per_update,), device = device) < self.action_dropout_prob

            # === Episode rollout loop ===
            # Each process runs its assigned subset of (episode, gene_id) pairs.
            # The EMA model generates actions; the environment provides transitions.

            for episode, gene_id in tqdm(self.episode_genes_for_process, desc = 'episodes' if not agent.evolutionary else 'episodes-genes', position = 1, disable = not is_main, leave = False):

                # Retrieve the latent gene vector for this episode (if evolutionary)
                latent_gene = None
                reset_kwargs = dict()

                if agent.evolutionary:
                    latent_gene = agent.gene_pool[gene_id]
                    # Use the same seed for this episode across all genes for fair comparison
                    episode_seed = episode_seeds[episode]
                    reset_kwargs.update(seed = episode_seed.item())

                one_episode_memories = []

                # Get the pre-computed dropout flags for this episode
                reward_dropout = reward_dropouts[episode]
                prev_action_dropout = action_dropouts[episode]

                # Reset the environment. Handles both old (state) and new (state, info) APIs.
                reset_out = env.reset(**reset_kwargs)

                if isinstance(reset_out, tuple):
                    state, *_ = reset_out
                else:
                    state = reset_out

                state = from_numpy(state).to(device)

                # Initialize previous action: -1 sentinel for discrete (no previous action),
                # zero vector for continuous
                if self.continuous_actions:
                    prev_action = zeros((self.num_actions,), device = device)
                else:
                    prev_action = -1 if self.num_set_actions == 1 else ([-1] * self.num_set_actions)
                    prev_action = tensor(prev_action, device = device)

                # No reward on the first timestep
                prev_reward = tensor(0.).to(device)

                # KV-cache for the transformer world model. Grows by one token per timestep,
                # enabling O(1) inference per step instead of reprocessing the full history.
                world_model_cache = None

                @torch.no_grad()
                def state_to_pred_action_and_value(state, prev_action, prev_reward, latent_gene = None):
                    """Helper: normalize state+reward, run EMA model, return action dist + value + curiosity.

                    This closure captures world_model_cache from the enclosing scope and
                    updates it each call, enabling efficient KV-cached inference across timesteps.

                    Returns:
                        action_dist: Action distribution (Categorical or Normal) for sampling.
                        values: Distributional critic value bins for GAE computation.
                        state_pred_entropy: Entropy of the world model's state prediction,
                            used as a curiosity signal (high entropy = unfamiliar state).
                    """
                    nonlocal world_model_cache

                    # Pack state and reward, normalize jointly via RSNorm, then unpack
                    state_with_reward, inverse_pack = pack_with_inverse((state, prev_reward), '*')

                    normed_state_reward = self.agent.rsnorm.forward_eval(state_with_reward)

                    normed_state, normed_reward = inverse_pack(normed_state_reward)

                    model.eval()

                    # Add batch dimension for the latent gene if present
                    if exists(latent_gene):
                        latent_gene = rearrange(latent_gene, 'd -> 1 d')

                    # Reshape to (batch=1, seq=1, dim) for single-token inference
                    normed_state = rearrange(normed_state, 'd -> 1 1 d')
                    prev_action = rearrange(prev_action, '... -> 1 1 ...')

                    # Forward pass through EMA model with KV-cache. The cache is updated
                    # in-place, growing by one token each call for efficient inference.
                    raw_actions, values, state_pred, _, world_model_cache = model.forward_eval(
                        normed_state,
                        rewards = normed_reward,
                        reward_dropout = reward_dropout,
                        prev_action_dropout = prev_action_dropout,
                        latent_gene = latent_gene,
                        cache = world_model_cache,
                        actions = prev_action,
                        world_model_embed_mult = agent.world_model_embed_mult
                    )

                    # Remove batch and sequence dimensions
                    raw_actions = rearrange(raw_actions, '1 1 ... -> ...')
                    values = rearrange(values, '1 1 d -> d')

                    # Compute curiosity signal: entropy of the world model's state prediction.
                    # High entropy means the model is uncertain about the next state,
                    # indicating a novel or unfamiliar situation worth exploring.
                    state_pred = state_pred[:, -1] # last token, in the case of sos token added
                    state_pred_entropy = entropy(state_pred).mean(dim = -1)
                    state_pred_entropy = rearrange(state_pred_entropy, '1 ->')

                    # Wrap raw action logits into the appropriate distribution type
                    # (Categorical for discrete, Normal for continuous)
                    return model.action_type_klass(raw_actions), values, state_pred_entropy

                cumulative_rewards = 0.

                # === Inner timestep loop: interact with environment ===
                for timestep in range(max_timesteps):

                    # Get action distribution, value estimate, and curiosity signal
                    # from the EMA world model (with KV-cache for efficiency)
                    dist, value, state_pred_entropy = state_to_pred_action_and_value(state, prev_action, prev_reward, latent_gene)

                    # Sample action from the policy distribution and compute log prob
                    # (log prob is stored for computing importance sampling ratios in PPO)
                    action = dist.sample()
                    action_log_prob = dist.log_prob(action)

                    # Convert action to CPU for environment interaction
                    action_to_env = action.cpu()

                    # If using discretized continuous actions, map discrete bin index
                    # to the corresponding continuous value via the lookup table
                    if exists(self.discrete_to_continuous):
                        action_to_env = self.discrete_to_continuous[action_to_env]

                    elif self.continuous_actions and exists(self.continuous_actions_clamp):
                        # For native continuous actions, clamp to valid range
                        # (temporary until squashed Gaussian is fully integrated)

                        clamp_min, clamp_max = self.continuous_actions_clamp
                        action.clamp_(clamp_min, clamp_max)

                    # Step the environment with the selected action
                    env_step_out = env.step(action_to_env.tolist())

                    # Handle both Gymnasium (5-tuple) and older Gym (3-tuple) return formats
                    if len(env_step_out) >= 4:
                        next_state, reward, terminated, truncated, *_ = env_step_out
                    elif len(env_step_out) == 3:
                        next_state, reward, terminated = env_step_out
                        truncated = False
                    else:
                        raise RuntimeError('invalid number of returns from environment .step')

                    next_state = from_numpy(next_state).to(device)

                    reward = float(reward)

                    # Add curiosity reward: world model prediction entropy encourages
                    # the agent to visit states where its world model is uncertain
                    if has_curiosity_reward:
                        reward += state_pred_entropy.item() * self.curiosity_reward_weight

                    cumulative_rewards += reward

                    # Update previous action and reward for the next timestep's input.
                    # The reward is fed as a raw scalar token to the transformer
                    # (xVal paper shows pre-norm transformers handle scaled tokens well)
                    prev_action = action
                    prev_reward = tensor(reward).to(device)

                    # Store this timestep's data as a Memory namedtuple for later training.
                    # Includes: state, action, log_prob, reward, termination flag, value estimate.
                    memory = create_memory(state, action, action_log_prob, tensor(reward), tensor(terminated), value)

                    one_episode_memories.append(memory)

                    state = next_state

                    # Determine if the episode ended (either by environment termination
                    # or by hitting a time limit / truncation)

                    done = terminated or truncated

                    # Handle truncation properly for GAE: when an episode is truncated
                    # (time limit hit, but not actually terminal), we need to bootstrap
                    # the value of the next state. We append a special "boundary" memory
                    # with is_boundary=True and the bootstrapped next-state value.
                    # This prevents GAE from treating truncation as zero-value terminal.

                    if done and not terminated:
                        _, next_value, *_ = state_to_pred_action_and_value(state, prev_action, prev_reward, latent_gene)

                        bootstrap_value_memory = memory._replace(
                            state = state,
                            is_boundary = tensor(True),
                            value = next_value
                        )

                        memories.append(bootstrap_value_memory)

                    # Exit the timestep loop if the episode is done

                    if done:
                        break

                # Accumulate total reward for this gene's fitness evaluation.
                # Higher cumulative reward = higher fitness for evolutionary selection.

                if agent.evolutionary:
                    fitnesses[gene_id] += cumulative_rewards

                # Record metadata for this episode: actual length, gene used,
                # and the dropout flags applied during this rollout

                episode_lens.append(timestep + 1)
                gene_ids.append(gene_id)
                one_update_reward_dropouts.append(reward_dropout)
                one_update_action_dropouts.append(prev_action_dropout)

                # Append this episode's memories to the collection.
                # memories is list[list[Memory]]: outer=episodes, inner=timesteps

                memories.append(one_episode_memories)

            # === Learning phase: update the agent using collected experience ===

            # Synchronize all distributed processes before learning. This ensures
            # every process has finished its rollouts before we all-gather the data.
            self.accelerator.wait_for_everyone()

            # In evolutionary mode, reduce (sum) fitness scores across processes
            # so that each gene's total fitness reflects all episodes across all processes
            if agent.evolutionary:
                fitnesses = self.accelerator.reduce(fitnesses)

            # Run PPO training: processes episode memories, computes GAE returns,
            # all-gathers data across processes, and runs multiple epochs of mini-batch
            # updates on the actor, critic, and world model
            agent.learn(
                memories,
                tensor(episode_lens, device = device),
                tensor(gene_ids, device = device),
                stack(one_update_reward_dropouts),
                stack(one_update_action_dropouts),
                fitnesses
            )

            # Clear all episode data for the next learning update cycle.
            # This frees memory and prevents stale data from leaking across updates.
            memories.clear()
            episode_lens.clear()
            gene_ids.clear()
            one_update_reward_dropouts.clear()
            one_update_action_dropouts.clear()

            # Periodically save model checkpoint
            if divisible_by(learning_update, self.save_every):
                self.agent.save()

        # Final save after all training is complete
        self.agent.save()

        print(f'training complete')
