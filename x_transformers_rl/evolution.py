"""
Evolutionary Strategy for Reinforcement Learning — Latent Gene Pool

This module implements a genetic-algorithm-based evolutionary strategy for
conditioning RL agent behavior, inspired by the Evolutionary Policy
Optimization (EPO) paper by Wang et al. (https://arxiv.org/abs/2503.19037).

Core idea:
    A population of latent "gene" vectors lives on the unit hypersphere.
    Each gene conditions the policy network, so different genes produce
    different behavioral strategies.  After collecting rollouts the genes
    are ranked by fitness (e.g. episodic return) and a classic genetic
    algorithm—tournament selection, crossover, mutation—breeds the next
    generation.

Key mechanisms:
    * **Island model** — The gene pool is partitioned into independent
      sub-populations ("islands") that evolve in isolation.  Periodic
      *migration* exchanges a fraction of genes between islands to
      maintain genetic diversity while allowing local specialisation.
    * **Tournament selection** — For each child slot two parents are
      chosen by sampling a small tournament from the surviving genes and
      picking the two fittest.
    * **Crossover** — A child is produced by a stochastic interpolation
      (``lerp`` with a sigmoid-tempered random weight) between its two
      parents, blending their traits.
    * **Mutation** — Gaussian noise is added to all non-elite genes with
      a configurable probability, encouraging exploration.
    * **Elitism** — A small number of top-performing genes are shielded
      from both mutation and migration, guaranteeing that the best
      strategies survive intact.

After each evolutionary step the gene vectors are re-normalised to the
unit sphere (L2-norm) so that the conditioning signal to the policy
network remains well-scaled.
"""

import torch
from torch import nn
from torch import cat, tensor
from torch.nn import Module
import torch.nn.functional as F

import einx
from einops.layers.torch import Rearrange
from einops import rearrange, repeat

from x_transformers_rl.distributed import (
    is_distributed,
    maybe_sync_seed
)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def divisible_by(num, den):
    """Return True when *num* is exactly divisible by *den*."""
    return (num % den) == 0

def l2norm(t):
    """L2-normalise the last dimension of tensor *t* (project onto unit sphere)."""
    return F.normalize(t, dim = -1)

# ---------------------------------------------------------------------------
# Latent Gene Pool
# ---------------------------------------------------------------------------

# Proposed by Wang et al. in Evolutionary Policy Optimization (EPO)
# https://arxiv.org/abs/2503.19037

class LatentGenePool(Module):
    """A differentiable population of latent gene vectors evolved with a
    genetic algorithm.

    Each gene is a ``dim``-dimensional vector on the unit hypersphere.
    The population is optionally split across multiple *islands* that
    evolve independently, with periodic migration to exchange genetic
    material.

    During training an external fitness signal (e.g. mean episodic
    return) is supplied for every gene, and :meth:`evolve_` performs one
    generation of selection → crossover → mutation → (migration) in
    place.

    Parameters
    ----------
    dim : int
        Dimensionality of each latent gene vector.
    num_genes_per_island : int
        Size of the sub-population on each island.
    num_selected : int
        How many of the fittest genes survive selection each generation.
        Must satisfy ``2 <= num_selected < num_genes_per_island``.
    tournament_size : int
        Number of candidates drawn per tournament when choosing parents.
    num_elites : int, optional
        Number of top genes exempt from mutation and migration (default 1).
    mutation_prob : float, optional
        Probability that a non-elite gene receives mutation noise (default 0.25).
    mutation_std_dev : float, optional
        Standard deviation of the Gaussian mutation noise (default 0.1).
    num_islands : int, optional
        Number of independent sub-populations (islands) (default 1).
    migrate_genes_every : int, optional
        Perform migration between islands every this many evolution steps
        (default 10).
    num_frac_migrate : float, optional
        Fraction of the non-elite selected genes that migrate between
        islands each migration event (default 0.1 = 10 %).
    fitness_var_threshold : float, optional
        Evolution is skipped when the variance of the fitness scores is
        at or below this value, preventing unnecessary churn when all
        genes perform similarly (default 0.0).
    """

    def __init__(
        self,
        dim,
        num_genes_per_island,
        num_selected,
        tournament_size,
        num_elites = 1,             # exempt from genetic mutation and migration
        mutation_prob = 0.25,
        mutation_std_dev = 0.1,
        num_islands = 1,
        migrate_genes_every = 10,   # every number of evolution step to do a migration between islands, if using multi-islands for increasing diversity
        num_frac_migrate = 0.1,     # migrate 10 percent of the bottom population
        fitness_var_threshold = 0.  # the threshold of variance of the fitness scores until which breeding of genes can occur
    ):
        super().__init__()
        assert num_islands >= 1
        assert num_genes_per_island > 2

        self.num_islands = num_islands

        # Total gene count is the product of islands × genes-per-island.
        num_genes = num_genes_per_island * num_islands
        self.num_genes = num_genes
        self.num_genes_per_island = num_genes_per_island

        # Need at least 2 selected genes so that crossover (two parents) is
        # possible, and fewer than the full island so there is room for children.
        assert 2 <= num_selected < num_genes_per_island, f'must select at least 2 genes for mating'

        self.num_selected = num_selected
        # Children fill the remaining slots that were *not* selected.
        self.num_children = num_genes_per_island - num_selected
        self.tournament_size = tournament_size

        self.dim_gene = dim
        # Initialise genes as random unit vectors (L2-normalised).
        self.genes = nn.Parameter(l2norm(torch.randn(num_genes, dim)))

        # --- Island reshaping helpers ---
        # split_islands: (num_islands * genes_per_island, ...) → (num_islands, genes_per_island, ...)
        # merge_islands: inverse of split_islands
        self.split_islands = Rearrange('(i g) ... -> i g ...', i = num_islands)
        self.merge_islands = Rearrange('i g ... -> (i g) ...')

        self.num_elites = num_elites # todo - redo with affinity maturation algorithm from artificial immune system field

        # --- Mutation hyper-parameters ---

        self.mutation_prob = mutation_prob
        self.mutation_std_dev = mutation_std_dev

        # --- Fitness variance gate ---
        # When fitness variance is below this threshold all genes are
        # performing roughly the same, so we skip evolution to avoid
        # unnecessary perturbation.
        self.fitness_var_threshold = fitness_var_threshold

        # --- Migration hyper-parameters ---

        assert 0. <= num_frac_migrate <= 1.

        self.num_frac_migrate = num_frac_migrate
        self.migrate_genes_every = migrate_genes_every

        # Persistent step counter (survives checkpointing via register_buffer).
        self.register_buffer('step', tensor(0))

    def __getitem__(self, idx):
        """Return the L2-normalised gene at position *idx*.

        Normalisation is re-applied on access so that downstream consumers
        always see unit-length conditioning vectors, even between evolution
        steps.
        """
        return l2norm(self.genes[idx])

    @torch.inference_mode()
    def evolve_(
        self,
        fitnesses,
        temperature = 1.5
    ):
        """Perform one in-place evolutionary step on the gene pool.

        The method implements a full generation of a genetic algorithm:

        1. **Selection** — genes are ranked by fitness within each island
           and the top ``num_selected`` survive.
        2. **Tournament & crossover** — pairs of parents are selected via
           tournament competition among the survivors and children are
           produced by stochastic interpolation.
        3. **Migration** (periodic) — a fraction of non-elite genes are
           rotated between islands to inject diversity.
        4. **Mutation** — Gaussian noise is added to all non-elite genes
           with probability ``mutation_prob``.
        5. **Normalisation** — all genes are re-projected onto the unit
           sphere.

        Parameters
        ----------
        fitnesses : Tensor, shape ``(num_genes,)``
            Scalar fitness value for each gene (higher is better).
        temperature : float, optional
            Temperature for the sigmoid that controls crossover
            interpolation (default 1.5).  Higher values make the
            interpolation weight closer to 0.5 (uniform blend); lower
            values make it more binary (closer to one parent or the
            other).

        Returns
        -------
        selected_gene_ids : Tensor or None
            Indices (within each island) of the genes that survived
            selection, or ``None`` if evolution was skipped due to low
            fitness variance.
        """

        device, num_selected = fitnesses.device, self.num_selected
        assert fitnesses.ndim == 1 and fitnesses.shape[0] == self.num_genes

        # ---------------------------------------------------------------
        # 0. Fitness variance gate — skip evolution when the population
        #    has converged (all genes perform about the same).
        # ---------------------------------------------------------------
        fitness_var = fitnesses.var().item()

        if fitness_var <= self.fitness_var_threshold:
            return

        # In distributed training every process must use the same random
        # draws for evolution so that gene pools stay synchronised.
        if is_distributed():
            seed = maybe_sync_seed(device)
            torch.manual_seed(seed)

        # ---------------------------------------------------------------
        # 1. Partition genes into islands
        # ---------------------------------------------------------------
        # Each island evolves its own sub-population independently.

        genes = self.genes
        num_islands = self.num_islands
        has_elites = self.num_elites > 0

        # Reshape flat fitness / gene tensors → (num_islands, genes_per_island, ...)
        fitnesses = self.split_islands(fitnesses)
        genes = self.split_islands(genes)

        # ---------------------------------------------------------------
        # 2. Selection — keep the top `num_selected` genes per island
        # ---------------------------------------------------------------
        # Sort genes by fitness in descending order so that the fittest
        # genes come first.  The top `num_selected` survive; the rest
        # will be replaced by children.

        sorted_fitness, sorted_gene_ids = fitnesses.sort(dim = -1, descending = True)

        # Indices of the surviving (selected) genes within each island.
        selected_gene_ids = sorted_gene_ids[:, :num_selected]

        # Expand indices for gathering along the gene-dimension axis.
        selected_gene_ids_for_gather = repeat(selected_gene_ids, '... -> ... d', d = self.dim_gene)

        # Gather the actual gene vectors for the selected survivors.
        selected_genes = genes.gather(1, selected_gene_ids_for_gather)

        # ---------------------------------------------------------------
        # 3. Tournament selection — choose two parents for each child
        # ---------------------------------------------------------------
        # For every child slot we run a small tournament: sample
        # `tournament_size` genes from the selected pool and pick the
        # two with the highest fitness as parents.

        num_children = self.num_children

        # Create random permutations to draw tournament candidates.
        # batch_randperm shape: (num_islands, num_children, num_selected)
        # We take the first `tournament_size` elements from each
        # permutation as the tournament participants.
        batch_randperm = torch.randn((num_islands, num_children, num_selected), device = device).argsort(dim = -1)
        tourn_ids = batch_randperm[..., :self.tournament_size]

        # Look up the fitness of each tournament participant.
        sorted_fitness = repeat(sorted_fitness, '... -> ... d', d = tourn_ids.shape[-1])

        tourn_fitness_ids = sorted_fitness.gather(1, tourn_ids)

        # Pick the two fittest within each tournament as parents.
        parent_ids = tourn_fitness_ids.topk(2, dim = -1).indices

        # Flatten the two-parent dimension so we can gather gene vectors.
        parent_ids = rearrange(parent_ids, 'i g parents -> i (g parents)')

        parent_ids = repeat(parent_ids, '... -> ... d', d = self.dim_gene)

        # Gather parent gene vectors and separate into parent1 / parent2.
        parents = selected_genes.gather(1, parent_ids)
        parents = rearrange(parents, 'i (g parents) d -> parents i g d', parents = 2)

        # ---------------------------------------------------------------
        # 4. Crossover — produce children by interpolating parents
        # ---------------------------------------------------------------
        # Each child is a stochastic blend of its two parents.  A random
        # weight is drawn from N(0,1), passed through a temperature-
        # scaled sigmoid, and used as the interpolation factor for
        # `lerp`.  The temperature controls how "uniform" the blend is:
        #   - High temperature → sigmoid output ≈ 0.5 → equal mix
        #   - Low temperature  → sigmoid output ≈ 0 or 1 → one parent dominates

        parent1, parent2 = parents

        children = parent1.lerp(parent2, (torch.randn_like(parent1) / temperature).sigmoid())

        # ---------------------------------------------------------------
        # 5. Migration — periodically exchange genes between islands
        # ---------------------------------------------------------------
        # Every `migrate_genes_every` steps, the bottom fraction
        # (`num_frac_migrate`) of the non-elite selected genes are
        # rotated to the neighbouring island (via torch.roll).  This
        # injects foreign genetic material and helps prevent premature
        # convergence within any single island.

        if (
            divisible_by(self.step.item() + 1, self.migrate_genes_every) and
            self.num_islands > 1 and
            self.num_frac_migrate > 0.
        ):

            # Temporarily peel off the elites — they are exempt from migration.
            if has_elites:
                elites, selected_genes = selected_genes[:, :1], selected_genes[:, 1:]

            num_can_migrate = selected_genes.shape[1]

            # At least one gene migrates if migration is enabled.
            num_migrate = max(1, num_can_migrate * self.num_frac_migrate)

            # Fixed migration pattern — what i observe to work best, for now
            # todo - option to make it randomly selected with a mask
            #
            # Split the selected (non-elite) genes into two groups:
            #   • migrants  — the bottom `num_migrate` genes (worst of survivors)
            #   • stayers   — the remaining top genes
            # The migrants are cyclically shifted by one island position
            # (torch.roll along the island dimension), so island 0's
            # migrants go to island 1, island 1's to island 2, etc.
            # The last island wraps around to island 0.
            selected_genes, migrants = selected_genes[:, -num_migrate:], selected_genes[:, :-num_migrate]

            # Roll migrants to the next island (cyclic shift by 1).
            migrants = torch.roll(migrants, 1, dims = (1,))

            # Re-assemble: stayers + incoming migrants.
            selected_genes = cat((selected_genes, migrants), dim = 1)

            # Re-attach elites at the front.
            if has_elites:
                selected_genes = cat((elites, selected_genes), dim = 1)

        # ---------------------------------------------------------------
        # 6. Form the next generation — survivors + children
        # ---------------------------------------------------------------

        genes = torch.cat((selected_genes, children), dim = 1)

        # ---------------------------------------------------------------
        # 7. Mutation — add Gaussian noise to non-elite genes
        # ---------------------------------------------------------------
        # Elites are again peeled off so they stay unperturbed.  Every
        # remaining gene receives noise ~ N(0, mutation_std_dev) with
        # probability `mutation_prob`.  This encourages continued
        # exploration in gene space.

        if self.mutation_std_dev > 0:

            if has_elites:
                elites, genes = genes[:, :1], genes[:, 1:]

            # Sample Gaussian noise scaled by the configured std dev.
            noise = torch.randn_like(genes) * self.mutation_std_dev

            # Stochastic masking — only mutate a random subset of genes.
            if self.mutation_prob < 1.:
                should_mutate = torch.rand(genes.shape[0], device = device) <= self.mutation_prob

                # Zero out the noise for genes that should not mutate.
                noise = einx.where('p, p ...,', should_mutate, noise, 0.)

            # Apply mutation noise in-place.
            genes.add_(noise)

            # Re-attach the elite genes that were exempt from mutation.
            if has_elites:
                genes = torch.cat((elites, genes), dim = 1)

        # ---------------------------------------------------------------
        # 8. Merge islands back into a flat gene tensor & normalise
        # ---------------------------------------------------------------
        # Flatten (num_islands, genes_per_island, dim) → (num_genes, dim)
        genes = self.merge_islands(genes)

        # Re-project all genes onto the unit hypersphere so the
        # conditioning signal to the policy network stays well-scaled.
        self.genes.copy_(l2norm(genes))

        # Increment the evolution step counter (used for migration scheduling).
        self.step.add_(1)

        # Return the indices of genes that survived selection so callers
        # can track which genes were retained.
        return selected_gene_ids # return the selected gene ids
