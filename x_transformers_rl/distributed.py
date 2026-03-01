"""
Distributed training utilities for PyTorch DDP (DistributedDataParallel).

This module provides helper functions for multi-GPU / multi-node training using
PyTorch's ``torch.distributed`` package.  It covers four areas:

1. **General-purpose helpers** – ``exists``, ``default``, ``divisible_by``,
   ``pad_dim_to`` – small utilities used throughout the codebase.
2. **Distribution detection** – ``is_distributed``, ``get_world_and_rank`` –
   query whether the current process is part of a distributed group and, if so,
   retrieve its world size and rank.
3. **Distributed communication helpers** – ``maybe_distributed_mean``,
   ``maybe_sync_seed``, ``maybe_barrier`` – thin wrappers around collective
   operations that gracefully no-op when running in a single-process setting.
4. **Variable-dimension all-gather** – ``all_gather_same_dim``,
   ``gather_sizes``, ``gather_sizes_and_pad_to``, ``all_gather_variable_dim``
   – routines for gathering tensors across ranks even when a particular
   dimension may differ in size from rank to rank (e.g. variable-length
   sequences).
"""

import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd import Function

import torch.distributed as dist

import einx
from einops import rearrange


# ---------------------------------------------------------------------------
# General-purpose helpers
# ---------------------------------------------------------------------------

def exists(val):
    """Check whether *val* is not ``None``.

    Parameters
    ----------
    val : Any
        The value to test.

    Returns
    -------
    bool
        ``True`` if *val* is not ``None``, ``False`` otherwise.
    """
    return val is not None


def default(val, d):
    """Return *val* if it is not ``None``, otherwise return the default *d*.

    Parameters
    ----------
    val : Any
        The primary value to use.
    d : Any
        The fallback value used when *val* is ``None``.

    Returns
    -------
    Any
        *val* when it exists, *d* otherwise.
    """
    return val if exists(val) else d


def divisible_by(num, den):
    """Check whether *num* is evenly divisible by *den*.

    Parameters
    ----------
    num : int
        The numerator.
    den : int
        The denominator.

    Returns
    -------
    bool
        ``True`` if ``num % den == 0``.
    """
    return (num % den) == 0


def pad_dim_to(t, length, dim = 0, value = 0):
    """Pad tensor *t* along dimension *dim* so that its size becomes *length*.

    The padding is appended (i.e. added to the end of the dimension).  All
    other dimensions are left unchanged.

    Parameters
    ----------
    t : torch.Tensor
        The input tensor.
    length : int
        The desired size of *t* along *dim* after padding.
    dim : int, optional
        The dimension to pad (supports negative indexing). Default is ``0``.
    value : scalar, optional
        The constant value used for padding. Default is ``0``.

    Returns
    -------
    torch.Tensor
        The padded tensor.  If *t* already has size *length* along *dim*,
        it is returned unchanged.
    """
    pad_length = length - t.shape[dim]

    # ``F.pad`` expects a flat tuple of (left, right) pairs listed in
    # *reverse* dimension order (innermost dimension first).  We need to
    # put ``(0, pad_length)`` at the position corresponding to *dim* and
    # ``(0, 0)`` for every dimension that comes after it (in storage order).
    zero_pairs = (-dim - 1) if dim < 0 else (t.ndim - dim - 1)
    return F.pad(t, (*((0, 0) * zero_pairs), 0, pad_length), value = value)


# ---------------------------------------------------------------------------
# Distribution detection
# ---------------------------------------------------------------------------

def is_distributed():
    """Return ``True`` if the current process is part of a distributed group
    with more than one participant.

    This is the canonical guard used throughout this module: when it returns
    ``False``, all collective-operation wrappers become no-ops so the code can
    run seamlessly on a single GPU.

    Returns
    -------
    bool
        ``True`` when ``torch.distributed`` is initialised **and** the world
        size is greater than 1.
    """
    return dist.is_initialized() and dist.get_world_size() > 1


def get_world_and_rank():
    """Return the ``(world_size, rank)`` tuple for the current process.

    When not running in a distributed setting, returns ``(1, 0)`` so that
    callers can use the values unconditionally.

    Returns
    -------
    tuple[int, int]
        ``(world_size, rank)`` – e.g. ``(8, 3)`` means 8 total processes
        and this one is rank 3.
    """
    if not is_distributed():
        return 1, 0

    return dist.get_world_size(), dist.get_rank()


# ---------------------------------------------------------------------------
# Distributed communication helpers
# ---------------------------------------------------------------------------

def maybe_distributed_mean(t):
    """Compute the mean of tensor *t* across all distributed ranks.

    Performs an in-place ``all_reduce`` (sum) followed by division by the
    world size.  If the process is not running in a distributed context the
    tensor is returned as-is.

    Parameters
    ----------
    t : torch.Tensor
        A tensor (typically a scalar loss or metric) to average.

    Returns
    -------
    torch.Tensor
        The averaged tensor (modified in-place when distributed).
    """
    if not is_distributed():
        return t

    # Sum across all ranks in-place, then divide to get the mean.
    dist.all_reduce(t)
    t = t / dist.get_world_size()
    return t


def maybe_sync_seed(device, max_size = int(1e6)):
    """Generate a random integer and synchronise it across all ranks.

    Each rank draws a random integer in ``[0, max_size)``.  When running
    distributed, the values are summed via ``all_reduce`` so that every rank
    ends up with the same deterministic seed (the sum of all individual random
    draws).

    Parameters
    ----------
    device : torch.device
        The device on which to create the random tensor (must match the
        distributed backend's expected device).
    max_size : int, optional
        Upper bound (exclusive) for the random integer. Default is ``1_000_000``.

    Returns
    -------
    int
        A synchronised integer that is identical on every rank.
    """
    rand_int = torch.randint(0, max_size, (), device = device)

    if is_distributed():
        # Sum all ranks' random values so every rank sees the same result.
        dist.all_reduce(rand_int)

    return rand_int.item()


def maybe_barrier():
    """Execute a distributed barrier if running in a distributed context.

    A barrier blocks each rank until all ranks have reached the same point,
    ensuring synchronisation.  In single-process mode this is a no-op.
    """
    if not is_distributed():
        return

    dist.barrier()


# ---------------------------------------------------------------------------
# Variable-dimension all-gather operations
# ---------------------------------------------------------------------------

def all_gather_same_dim(t):
    """All-gather *t* across ranks, assuming every rank's tensor has the
    **same shape**.

    Parameters
    ----------
    t : torch.Tensor
        The local tensor to gather.  It is made contiguous before the
        collective operation (required by NCCL).

    Returns
    -------
    list[torch.Tensor]
        A list of length ``world_size`` containing each rank's tensor.
    """
    # Contiguity is required by many distributed backends (e.g. NCCL).
    t = t.contiguous()
    world_size = dist.get_world_size()

    # Pre-allocate output buffers with the same shape/dtype/device as *t*.
    gathered_tensors = [torch.empty_like(t, device = t.device, dtype = t.dtype) for i in range(world_size)]
    dist.all_gather(gathered_tensors, t)
    return gathered_tensors


def gather_sizes(t, *, dim):
    """Gather the size of *t* along *dim* from every rank.

    This is a building block for ``all_gather_variable_dim``: before we can
    gather tensors whose sizes differ along *dim*, we first need to know each
    rank's size so we can determine the padding target.

    Parameters
    ----------
    t : torch.Tensor
        The local tensor.
    dim : int
        The dimension whose size to gather.

    Returns
    -------
    torch.Tensor
        A 1-D ``int64`` tensor of length ``world_size`` containing each
        rank's size along *dim*.
    """
    size = torch.tensor(t.shape[dim], device = t.device, dtype = torch.long)
    sizes = all_gather_same_dim(size)
    return torch.stack(sizes)


def gather_sizes_and_pad_to(t, *, dim, value = 0):
    """Gather per-rank sizes along *dim* and pad *t* to the maximum size.

    This combines ``gather_sizes`` and ``pad_dim_to`` into a single call.

    Parameters
    ----------
    t : torch.Tensor
        The local tensor to pad.
    dim : int
        The dimension along which to measure and pad.
    value : scalar, optional
        Padding value. Default is ``0``.

    Returns
    -------
    torch.Tensor
        *t* padded along *dim* so that its size equals the maximum across
        all ranks.
    """
    sizes = gather_sizes(t, dim = dim)
    max_size = sizes.amax().item()
    return  pad_dim_to(t, max_size, dim = dim, value = value)


def has_only_one_value(t):
    """Check whether every element of *t* is equal to the first element.

    Used to detect the common case where all ranks happen to have the same
    size along a given dimension, allowing a faster (non-padded) gather path.

    Parameters
    ----------
    t : torch.Tensor
        A 1-D tensor of values to compare.

    Returns
    -------
    bool
        ``True`` if all elements are identical.
    """
    return (t == t[0]).all()


def all_gather_variable_dim(t, dim = 0, sizes = None):
    """All-gather tensors across ranks when the size along *dim* may differ.

    Algorithm
    ---------
    1. Gather the per-rank sizes along *dim*.
    2. **Fast path** – if all sizes are equal, delegate to
       ``all_gather_same_dim`` and concatenate.
    3. **General path** – pad every rank's tensor to the maximum size,
       all-gather the padded tensors, concatenate, then strip out the
       padding entries using a boolean mask so that only the original
       (non-padded) data remains.

    Parameters
    ----------
    t : torch.Tensor
        The local tensor.  All dimensions except *dim* must already be
        equal across ranks.
    dim : int, optional
        The dimension that may vary in size. Default is ``0``.
    sizes : torch.Tensor or None, optional
        Pre-computed per-rank sizes (from ``gather_sizes``).  If ``None``
        they are gathered internally.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        - **gathered_tensors** – The concatenated result with all padding
          removed, of shape ``[sum(sizes), ...]`` along *dim*.
        - **sizes** – A 1-D ``int64`` tensor of per-rank sizes (useful for
          downstream splitting).
    """
    device = t.device

    if not exists(sizes):
        sizes = gather_sizes(t, dim = dim)

    # Fast path: if every rank has the same size we can skip padding entirely.
    if has_only_one_value(sizes):
        gathered_tensors = all_gather_same_dim(t)
        gathered_tensors = torch.cat(gathered_tensors, dim = dim)
        return gathered_tensors, sizes

    # --- General path: pad, gather, then strip padding -----------------------

    max_size = sizes.amax().item()

    # Pad each rank's tensor to *max_size* along *dim* so that all tensors
    # share the same shape and can be gathered with ``all_gather_same_dim``.
    padded_t = pad_dim_to(t, max_size, dim = dim)
    gathered_tensors = all_gather_same_dim(padded_t)

    # Concatenate all padded tensors along *dim*.  The result contains
    # interleaved real data and padding that we need to remove.
    gathered_tensors = torch.cat(gathered_tensors, dim = dim)

    # Build a boolean mask that identifies the non-padding positions.
    #   ``seq``   has shape (max_size,)  – column indices within each rank's block
    #   ``sizes`` has shape (world_size,) – the valid length for each rank
    # The einx expression broadcasts: for rank *i* and position *j*,
    # the entry is valid iff j < sizes[i].  The result is flattened to
    # ``(world_size * max_size,)`` in row-major order matching the
    # concatenated tensor layout.
    seq = torch.arange(max_size, device = device)
    mask = einx.less('j, i -> (i j)', seq, sizes)

    # ``indices`` contains the absolute positions of valid (non-padding)
    # entries along *dim* in the concatenated tensor.
    seq = torch.arange(mask.shape[-1], device = device)
    indices = seq[mask]

    # Select only the valid entries, effectively removing all padding.
    gathered_tensors = gathered_tensors.index_select(dim, indices)

    return gathered_tensors, sizes
