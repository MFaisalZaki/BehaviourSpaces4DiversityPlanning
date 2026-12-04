from behaviour_diversity_counter.dimensions.base import BehaviourDimension

#: Joins the action strings inside the token. ' $$ ' separates dimensions, so
#: it cannot also separate actions within this one.
SEPARATOR = ' ; '


class StabilityDimension(BehaviourDimension):
    """``stability``: the literature's model, stated as one feature. Its
    extracting function reads a plan's set of actions, its dimension is the
    set of such sets, and its dissimilarity is the stability distance of
    Srivastava et al. (2007), one minus the Jaccard measure of two action
    sets. It is definite on action sets, as Def. 3.3 requires, so two
    plans share a behaviour exactly when they have the same action set. It
    is a metric-based model (Def. 3.5) but not a plan-level one (Appendix
    A.7): two orderings of one action set are at distance zero. B-MaxSum
    selection under it is the run of Section 5.2, after the post-hoc
    selection of Katz and Sohrabi (2020).
    """

    def __init__(self, task, addinfo=None):
        super().__init__(task, 'stability', addinfo)

    def extract(self, plan):
        value = SEPARATOR.join(sorted({str(action) for action in plan.actions}))
        self.domain.add(value)
        return f'{self.name}:{value}'

    def _actions(self, behaviour):
        return set(filter(None, self.payload(behaviour).split(SEPARATOR)))

    def dissimilarity(self, b1, b2):
        a1, a2 = self._actions(b1), self._actions(b2)
        if not a1 and not a2:
            return 0.0
        return 1.0 - len(a1 & a2) / len(a1 | a2)
