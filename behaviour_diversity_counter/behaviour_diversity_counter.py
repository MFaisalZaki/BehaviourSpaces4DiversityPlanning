import math

import numpy as np

from functools import partial

from unified_planning.shortcuts import SequentialSimulator

from behaviour_diversity_counter.simulation import InapplicablePlanError, simulate
from behaviour_diversity_counter.dimensions.goal_predicate_ordering import GoalPredicatesOrderingDimension
from behaviour_diversity_counter.dimensions.cost_bound_makespan_optimal import MakespanOptimalCostDimension
from behaviour_diversity_counter.dimensions.resources import ResourceCountDimension, ResourceUsedDimension
from behaviour_diversity_counter.dimensions.cost_bin import CostBinDimension
from behaviour_diversity_counter.dimensions.utility_value import UtilityValueDimension
from behaviour_diversity_counter.dimensions.functions import NumericFunctionDimension
from behaviour_diversity_counter.dimensions.stability import StabilityDimension

dimensions_map = {
    'go': GoalPredicatesOrderingDimension,
    'cb': MakespanOptimalCostDimension,
    'rc': ResourceCountDimension,
    'ru': ResourceUsedDimension,
    'uv': UtilityValueDimension,
    'fn': NumericFunctionDimension,
    'cbin': CostBinDimension,
    'stability': StabilityDimension,
}

#: The neighbourhood size kappa of B-Novelty (Def. 4.7) when the caller names
#: none. The paper fixes no value: its examples use kappa = 1 and its results
#: hold for every kappa >= 1.
#:
#: Novelty search takes 15 (Lehman and Stanley) and NSLC 20, but those count
#: neighbours in a population and archive of thousands, where 15 is a genuinely
#: local neighbourhood. Here the neighbours are drawn from the *distinct
#: behaviours* of one plan pool -- tens, not thousands -- and ``kappa`` is
#: clamped to ``b - 1``. At 15, every pool with 16 or fewer behaviours has every
#: behaviour averaging over all the others, which is the mean pairwise
#: dissimilarity: B-MaxSum over C(b, 2), reported under another name. At 3 that
#: does not happen for any pool with more than four behaviours.
DEFAULT_KAPPA = 3

#: Scores agreeing to this many decimals count as tied.
#:
#: Greedy compares sums of the same dissimilarities taken in different orders,
#: so two mathematically equal candidates routinely differ in the last bit.
#: Letting that decide the pick is reproducible but not stable: an unrelated
#: change to how a score is accumulated, or a different numpy, silently returns
#: a different selection.
#:
#: Nine decimals: the noise being absorbed is of order 1e-15, and a coarser
#: tolerance declares candidates tied that are not, which lets the greedy take
#: a plan that is not the maximiser the paper's rule names.
TIE_DECIMALS = 9


def best_index(scores):
    """The highest-scoring entry, ties falling to the earliest.

    The paper breaks ties arbitrarily; the implementation takes the lowest plan
    index. Callers pass scores in ascending plan-index order, and ``np.argmax``
    takes the first maximum, so the earliest entry of a tied group wins.
    """
    return int(np.argmax(np.round(scores, TIE_DECIMALS)))


class BehaviourDiversityCounter:
    """A diversity model over one task, and the paper's four indicators on it.

    ``dimensions`` is an iterable of ``(key, addinfo)`` pairs, one feature
    ``<Delta, extract, psi>`` each in the sense of Def. feature: the key
    names the dimension and its extracting function, the dimension class
    supplies the per-dimension dissimilarity, and ``addinfo`` carries
    whatever else the dimension needs. Together they are the diversity model
    M of Def. diversity-model, whose dissimilarity ``psi_M`` is defined on
    two plans: each dimension compares the value it extracts from one plan
    with the value it extracts from the other, and ``psi_M`` is the mean of
    those per-dimension dissimilarities,
    ``psi_M(pi, pi') = (1/n) * sum_i psi_i(extract_i(pi), extract_i(pi'))``.
    Each ``psi_i`` lies in ``[0, 1]``, so ``psi_M`` does too.
    """

    def __init__(self, task, dimensions, trace_cache=None):
        """``trace_cache`` is an optional ``{id(plan): (states, cost)}`` mapping
        shared between counters over the same task: a plan is simulated by
        whichever counter meets it first and replayed by none of the others.
        The caller keeps the plans alive, as the mapping is keyed by identity.
        """
        dimensions = list(dimensions)
        unknown = [name for name, _ in dimensions if name not in dimensions_map]
        if unknown:
            raise ValueError(f'unknown dimension(s) {unknown}; valid keys: {sorted(dimensions_map)}')
        self.task = task
        self.dimensions = {name: dimensions_map[name](task, addinfo) for name, addinfo in dimensions}
        self._simulator = SequentialSimulator(problem=task)
        self._trace_cache = trace_cache
        self._behaviour_cache = {}
        self._cost_cache = {}
        self._dissimilarity_cache = {}
        
    # ------------------------------------------------------------------
    # Indicators (Defs. 4.4 to 4.7)
    # ------------------------------------------------------------------

    def behaviours(self, plans):
        """B_M(plans): the set of distinct behaviours the plans exhibit."""
        return set(self._plan_behaviours(plans))

    def dissimilarity(self, plan1, plan2):
        """psi_M(plan1, plan2): the mean, over the dimensions, of each
        dimension's dissimilarity between the two plans' behaviours."""
        b1, b2 = self._plan_behaviours([plan1, plan2])
        return self._dissimilarity(b1, b2)

    def b_coverage(self, plans):
        """B-Coverage: the number of distinct behaviours, |B_M(plans)|."""
        return len(self.behaviours(plans))

    def b_maxsum(self, plans):
        """B-MaxSum: the sum of psi_M over the unordered pairs of distinct
        behaviours; 0 below two."""
        return float(self._pairwise(plans).sum())

    def b_maxmin(self, plans):
        """B-MaxMin: the smallest psi_M over the unordered pairs of distinct
        behaviours; 0 below two."""
        pairs = self._pairwise(plans)
        return float(pairs.min()) if pairs.size else 0.0

    def b_novelty(self, plans, kappa=DEFAULT_KAPPA):
        """B-Novelty: the mean, over the distinct behaviours, of each
        behaviour's mean dissimilarity to its neighbourhood N_kappa, the
        ``min(kappa, b - 1)`` closest other behaviours; 0 below two.
        """
        unique = self._unique_behaviours(plans)
        if len(unique) < 2: return 0.0
        return self._novelty(self._dissimilarity_matrix(unique), kappa)

    @staticmethod
    def _novelty(psi, kappa):
        """Def. bnovelty on ``psi``, the b x b matrix of psi_M over b >= 2
        distinct behaviours."""
        psi = psi.copy()
        # A behaviour is not its own neighbour; inf keeps the diagonal out of
        # every k-smallest without excluding it index by index.
        np.fill_diagonal(psi, np.inf)
        k_prime = min(kappa, len(psi) - 1)
        nearest = np.partition(psi, k_prime - 1, axis=1)[:, :k_prime]
        return float(nearest.mean(axis=1).mean())

    def _pairwise(self, plans):
        """psi_M over the unordered pairs of distinct behaviours, as a vector."""
        unique = self._unique_behaviours(plans)
        return self._dissimilarity_matrix(unique)[np.triu_indices(len(unique), k=1)]

    # ------------------------------------------------------------------
    # Selection: extract_lambda(M, Psi_C, k) of Alg. 1
    # ------------------------------------------------------------------

    def extract(self, plans, k, indicator='bcoverage', kappa=DEFAULT_KAPPA):
        """Select k plans from the candidate pool for the chosen indicator.

        ``'bcoverage'`` is Alg. 2 (extract_B-Coverage) and ``'bmaxsum'`` is
        Alg. 3 (extract_B-MaxSum). The paper states no selection function for
        B-MaxMin and B-Novelty; ``'bmaxmin'`` and ``'bnovelty'`` run Alg. 3
        with the sum replaced by that indicator.

        Every rule follows Section 4.1 in letting the cheapest plan of the pool
        stand for a behaviour, and the final lines of Algs. 2 and 3 in filling
        any slots left once every behaviour is held with the cheapest remaining
        plans. Ties fall to the earliest plan in pool order.

        k plans come back whenever the pool holds that many, however the
        indicator moves across the steps -- B-MaxMin can only fall as the
        selection grows, a minimum over pairs never rising when a pair is
        added. The rule returns the k plans the greedy selects rather than
        truncating to the best-scoring prefix: the indicator is to certify a
        set of the requested size, not to choose that size.
        """
        plans = list(plans)
        selections = {
            'bcoverage': self._extract_bcoverage,
            'bmaxsum':   partial(self._extract_greedy, gain=self._gain_aggregate(np.sum)),
            'bmaxmin':   partial(self._extract_greedy, gain=self._gain_aggregate(np.min)),
            'bnovelty':  partial(self._extract_greedy, gain=self._gain_novelty(kappa)),
        }
        if indicator not in selections:
            raise ValueError(f"unknown indicator '{indicator}'; valid indicators: {sorted(selections)}")
        if k <= 0 or not plans:
            return []
        # Every plan of the pool gets its `behaviour` attribute, whichever rule
        # runs and whichever early return it takes.
        self._plan_behaviours(plans)
        return selections[indicator](plans, k)

    def _extract_bcoverage(self, plans, k):
        """Alg. 2: while a behaviour of the pool is unheld and fewer than k
        plans are held, add the cheapest plan of an unheld behaviour, taking
        the behaviours in the order the pool first exhibits them; then fill
        with the cheapest remaining plans. No dissimilarity is read.
        """
        cheapest = self._cheapest_per_behaviour(plans)
        return self._fill(plans, list(cheapest.values())[:k], k)

    def _extract_greedy(self, plans, k, *, gain):
        """Alg. 3 (``gain`` scoring the sum): open on the farthest pair, keeping
        the cheapest plan of each of its two behaviours; while a behaviour of
        the pool is unheld, add the cheapest plan of the unheld behaviour that
        maximises the indicator over the combined set; then fill with the
        cheapest remaining plans.

        The greedy runs over the pool's distinct behaviours: psi_M reads a plan
        only through its behaviour, so the farthest pair of plans is a pair of
        their behaviours, and a held behaviour adds nothing to any indicator.
        ``gain(psi, held, unheld)`` scores each unheld behaviour against the
        held ones, on ``psi``, psi_M over the distinct behaviours.

        B-MaxMin and B-Novelty are not monotone, so the fresh behaviour is
        taken even when it lowers the value; the indicator reported for the
        returned set makes that fall visible.
        """
        if k < 2:
            return self._fill(plans, [], k)
        cheapest = list(self._cheapest_per_behaviour(plans).values())
        psi = self._dissimilarity_matrix(self._unique_behaviours(plans))
        # The farthest pair (line 1), ties to the earliest; under one
        # behaviour the "pair" is that behaviour alone (line 2).
        rows, cols = np.triu_indices(len(psi), k=1)
        if rows.size:
            best = best_index(psi[rows, cols])
            held = [int(rows[best]), int(cols[best])]
        else:
            held = [0]
        unheld = np.setdiff1d(np.arange(len(psi)), held)
        while len(held) < k and unheld.size:
            position = best_index(gain(psi, np.array(held), unheld))
            held.append(int(unheld[position]))
            unheld = np.delete(unheld, position)
        return self._fill(plans, [cheapest[b] for b in held], k)

    @staticmethod
    def _gain_aggregate(aggregate):
        """B-MaxSum (``np.sum``) or B-MaxMin (``np.min``) of the combined set,
        up to a term common to every candidate: the aggregate of each unheld
        behaviour's dissimilarities to the held ones."""
        def gain(psi, held, unheld):
            return aggregate(psi[np.ix_(unheld, held)], axis=1)
        return gain

    @classmethod
    def _gain_novelty(cls, kappa):
        """B-Novelty of the held behaviours plus each unheld one in turn."""
        def gain(psi, held, unheld):
            return [cls._novelty(psi[np.ix_(np.append(held, b), np.append(held, b))], kappa)
                    for b in unheld.tolist()]
        return gain

    def _cheapest_per_behaviour(self, plans):
        """``{behaviour: index of its cheapest plan}``, the representative of
        Section 4.1, as MAP-Elites retains the best solution per cell. Keys
        come in the order the pool first exhibits each behaviour, matching the
        behaviour codes of ``_unique_behaviours``; ties fall to the earliest plan.
        """
        cheapest = {}
        costs = self._costs_of(plans)
        for idx, (behaviour, cost) in enumerate(zip(self._plan_behaviours(plans), costs)):
            if behaviour not in cheapest or cost < costs[cheapest[behaviour]]:
                cheapest[behaviour] = idx
        return cheapest

    def _fill(self, plans, selected, k):
        """The final loop of Algs. 2 and 3: pad ``selected`` (plan indices) to
        k with the cheapest plans not yet held, ties to the earliest."""
        costs = self._costs_of(plans)
        held = set(selected)
        rest = sorted((idx for idx in range(len(plans)) if idx not in held),
                      key=lambda idx: (costs[idx], idx))
        return [plans[idx] for idx in (list(selected) + rest)[:k]]

    # ------------------------------------------------------------------
    # Behaviours, costs and dissimilarities
    # ------------------------------------------------------------------

    def _plan_behaviours(self, plans):
        """PBehaviour_M of each plan (Def. plan-beh): the value every
        dimension extracts from it, one token each, joined into one string."""
        result = []
        for plan in plans:
            if id(plan) not in self._behaviour_cache:
                states, cost = self._simulate(plan)
                setattr(plan, 'states', states)
                setattr(plan, 'cost', cost)
                behaviour = ' $$ '.join(dim.extract(plan) for dim in self.dimensions.values())
                delattr(plan, 'states')  # the trace is only needed while the tokens are built
                setattr(plan, 'behaviour', behaviour)
                self._behaviour_cache[id(plan)] = behaviour
                self._cost_cache[id(plan)] = cost
            result.append(self._behaviour_cache[id(plan)])
        return result

    def _unique_behaviours(self, plans):
        """B_M(plans) in first-occurrence order. It stands in for U_M(plans)
        of Def. plan-beh: psi_M reads a plan only through its behaviour, so
        every indicator is computed on the behaviours themselves."""
        return list(dict.fromkeys(self._plan_behaviours(plans)))

    def _costs_of(self, plans):
        """Each plan's cost (Def. plans), simulated alongside its behaviour."""
        self._plan_behaviours(plans)
        return [self._cost_cache[id(plan)] for plan in plans]

    def _simulate(self, plan):
        """``(states, cost)``; raises InapplicablePlanError when the plan
        cannot be replayed against the task."""
        if self._trace_cache is None:
            return simulate(self.task, plan, self._simulator)
        if id(plan) not in self._trace_cache:
            self._trace_cache[id(plan)] = simulate(self.task, plan, self._simulator)
        return self._trace_cache[id(plan)]

    def _dissimilarity(self, b1, b2):
        """psi_M evaluated on two behaviours. A plan enters psi_M only through
        its behaviour, so the indicators evaluate it once per pair of distinct
        behaviours rather than once per pair of plans; each dimension reads
        its own token out of the two strings and scores them in [0, 1]."""
        if len(self.dimensions) == 0: return 0.0
        if (b1, b2) not in self._dissimilarity_cache:
            self._dissimilarity_cache[(b1, b2)] = (
                sum(dim.dissimilarity(b1, b2) for dim in self.dimensions.values())
                / len(self.dimensions))
            self._dissimilarity_cache[(b2, b1)] = self._dissimilarity_cache[(b1, b2)]
        return self._dissimilarity_cache[(b1, b2)]

    def _dissimilarity_matrix(self, unique):
        """psi_M over the given distinct behaviours, as a fresh b x b array:
        callers write into it -- b_novelty fills the diagonal with inf -- and
        the values themselves are cached, so a second call re-reads them."""
        rows, cols = np.triu_indices(len(unique), k=1)
        compact    = np.zeros((len(unique), len(unique)))
        compact[rows, cols] = np.fromiter(
            (self._dissimilarity(unique[i], unique[j])
             for i, j in zip(rows.tolist(), cols.tolist())),
            dtype=float, count=rows.size)
        # Out-of-place: `compact += compact.T` reads cells the same statement
        # is writing.
        return compact + compact.T
