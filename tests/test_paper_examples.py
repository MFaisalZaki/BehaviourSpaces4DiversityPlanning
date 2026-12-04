"""The worked numbers of the paper, reproduced by the library.

Behaviours are injected straight into the counter, so the Mars rover domain
need not be modelled: the rover feature f1 is ``rc`` with ``min-count`` 1 and
the communication order f2 is ``go``, as in Sections 2, 3.1 and 5.
"""
from types import SimpleNamespace

import pytest

from behaviour_spaces import BehaviourSpace
from behaviour_spaces.dimensions.goal_predicate_ordering import GoalPredicatesOrderingDimension
from behaviour_spaces.dimensions.resources import ResourceCountDimension


def counter(rovers):
    task = SimpleNamespace(all_objects=[SimpleNamespace(name=f'r{i}') for i in range(rovers)], goals=[])
    c = BehaviourSpace.__new__(BehaviourSpace)
    c.task, c._trace_cache = task, None
    c._behaviour_cache, c._cost_cache, c._dissimilarity_cache = {}, {}, {}
    rc = {'resources': [f'(:resource r{i} 0 1 1)' for i in range(rovers)], 'min-count': 1}
    c.dimensions = {'rc': ResourceCountDimension(task, rc), 'go': GoalPredicatesOrderingDimension(task, None)}
    return c


def plans(c, *behaviours, costs=None):
    """One stand-in plan per ``(name, rovers, order)``; every plan costs 10 unless ``costs`` says otherwise."""
    out = []
    for name, rovers, order in behaviours:
        plan = SimpleNamespace(name=name)
        c._behaviour_cache[id(plan)] = f'rc:{rovers} $$ go:' + '->'.join(order)
        c._cost_cache[id(plan)] = (costs or {}).get(name, 10)
        out.append(plan)
    return out


def names(selection):
    return sorted(plan.name for plan in selection)


def test_running_example_sections_3_and_4():
    c = counter(2)
    X, Y, Z = plans(c, ('X', 2, 'RIS'), ('Y', 1, 'RIS'), ('Z', 1, 'RIS'))
    assert c.dissimilarity(X, Y) == pytest.approx(1 / 2)
    assert c.dissimilarity(Y, Z) == 0
    assert c.b_coverage([X, Y, Z]) == 2
    assert c.b_maxsum([X, Y, Z]) == pytest.approx(1 / 2)
    assert c.b_maxmin([X, Y, Z]) == pytest.approx(1 / 2)
    assert c.b_novelty([X, Y, Z], kappa=1) == pytest.approx(1 / 2)
    a, b, d = plans(c, ('a', 1, 'RSI'), ('b', 1, 'RIS'), ('d', 2, 'SIR'))
    assert c.b_maxsum([a, b]) == pytest.approx(1 / 3)
    assert c.b_novelty([a, b, d], kappa=1) == pytest.approx(1 / 2)


def test_section_5_1_coverage_against_maxsum():
    c = counter(3)
    psi1 = plans(c, ('p1', 2, 'SIR'), ('p2', 1, 'RSI'), ('p3', 1, 'IRS'), ('p4', 3, 'RSI'))
    psi2 = plans(c, ('p5', 2, 'IRS'), ('p6', 1, 'SRI'), ('p7', 2, 'SRI'), ('p8', 3, 'IRS'))
    assert c.b_coverage(psi1) == c.b_coverage(psi2) == 4
    assert c.b_maxsum(psi1) == pytest.approx(17 / 4)
    assert c.b_maxsum(psi2) == pytest.approx(17 / 6)


TABLE_7 = [(1, 'RSI'), (1, 'IRS'), (1, 'SRI'), (2, 'RSI'), (2, 'RIS'), (2, 'IRS'),
           (2, 'SRI'), (2, 'SIR'), (3, 'RSI'), (3, 'ISR'), (3, 'IRS')]


def pis(*indices):
    return sorted(f'p{i}' for i in indices)


@pytest.mark.parametrize('k, coverage, maxsum', [
    (2, pis(30, 31), pis(30, 40)),
    (3, pis(30, 31, 32), pis(30, 37, 40)),
    (5, pis(*range(30, 35)), pis(30, 31, 37, 38, 40)),
    (10, pis(*range(30, 40)), pis(*range(30, 35), *range(36, 41))),
    (11, pis(*range(30, 41)), pis(*range(30, 41))),
])
def test_section_5_3_table_8(k, coverage, maxsum):
    c = counter(3)
    pool = plans(c, *((f'p{30 + i}', r, o) for i, (r, o) in enumerate(TABLE_7)))
    assert names(c.extract(pool, k, 'bcoverage')) == coverage
    assert names(c.extract(pool, k, 'bmaxsum')) == maxsum


@pytest.mark.parametrize('indicator', ['bcoverage', 'bmaxsum'])
def test_cheapest_representative_and_cheapest_fill(indicator):
    """Algs. 2 and 3: a behaviour enters through its cheapest plan, and spare
    slots go to the cheapest remaining plans rather than to pool order."""
    c = counter(3)
    pool = plans(c, ('e1', 1, 'RSI'), ('e2', 1, 'RSI'), ('e3', 3, 'SIR'), ('e4', 3, 'SIR'), ('e5', 1, 'RSI'),
                 costs={'e1': 12, 'e2': 11, 'e3': 14, 'e4': 13, 'e5': 10})
    assert names(c.extract(pool, 2, indicator)) == ['e4', 'e5']
    assert names(c.extract(pool, 3, indicator)) == ['e2', 'e4', 'e5']


@pytest.mark.parametrize('indicator', ['bmaxmin', 'bnovelty'])
def test_no_selection_outside_the_paper(indicator):
    c = counter(2)
    with pytest.raises(ValueError):
        c.extract(plans(c, ('a', 1, 'RSI')), 1, indicator)
