"""The pair classifier and the three-way decision policy.

A probability is not a decision. The policy turns it into one of three:

    p >= t_merge             merge automatically
    t_review <= p < t_merge  ask a person (the review queue)
    p < t_review             leave apart

`t_merge` is chosen on a labelled validation world for a precision target (default
99.5% of merged pairs right), because a wrong merge is the expensive error. `t_review`
is chosen so that the queue still catches nearly all remaining true pairs.

Clustering joins auto-merge edges from the most to the least confident and refuses a
join when the two groups contain a pair the model is sure is different (p < t_never),
or when the joined group would carry two different valid tax ids. That stops A~B and
B~C from gluing A to C when A and C are clearly two customers.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import pairs as pr
from .rules import Groups


@dataclass
class Data:
    world: object
    ix: pr.Index
    pairs: list
    X: np.ndarray
    y: np.ndarray


def build(world, columns=pr.FEATURES):
    ix = pr.Index(world.records)
    p, _ = pr.candidates(ix)
    return Data(world, ix, p, pr.matrix(ix, p, columns), pr.labels(ix, p))


def make(kind="gbm", seed=0):
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=seed)
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler(),
                             LogisticRegression(max_iter=2000))
    raise ValueError(kind)


def fit(X, y, kind="gbm", seed=0, weight=None):
    m = make(kind, seed)
    if weight is not None and kind == "gbm":
        m.fit(X, y, sample_weight=weight)
    else:
        m.fit(X, y)
    return m


def proba(m, X):
    return m.predict_proba(X)[:, 1]


def threshold_for_precision(p, y, target=0.995):
    """The lowest threshold whose merged pairs reach the precision target (1.0 if none)."""
    prec, _, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= target)[0]
    return float(thr[ok[0]]) if len(ok) else 1.0


def threshold_for_recall(p, y, target=0.98):
    order = np.sort(p[y == 1])
    if not len(order):
        return 0.5
    return float(order[int((1 - target) * len(order))])


def recall_at_precision(p, y, target=0.995):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target
    return float(rec[ok].max()) if ok.any() else 0.0


def average_precision(p, y):
    return float(average_precision_score(y, p))


@dataclass
class Policy:
    t_merge: float
    t_review: float
    t_never: float = 0.02
    tax_guard: bool = True
    persons_need_tax_id: bool = True


def risky(data):
    """Pairs that are never merged automatically, whatever the score: two persons whose
    tax ids do not match. People share names; companies, by law, do not."""
    i_tax, i_co, i_mix = (pr.FEATURES.index(c) for c in ("tax_equal", "both_company", "company_mismatch"))
    return (data.X[:, i_tax] == 0) & (data.X[:, i_co] == 0) & (data.X[:, i_mix] == 0)


def decide(data, p, policy, held=None):
    """Clusters (rid -> label) and the review queue. `held`: a mask of pairs that never merge
    automatically; by default, `risky(data)` when the policy asks for it."""
    order = np.argsort(-p)
    cannot = [data.pairs[i] for i in np.where(p < policy.t_never)[0]]
    g = Groups([r["rid"] for r in data.world.records], cannot, data.ix.tax if policy.tax_guard else None)
    if held is not None:
        hold = held
    elif policy.persons_need_tax_id:
        hold = risky(data)
    else:
        hold = np.zeros(len(p), dtype=bool)
    for i in order:
        if p[i] < policy.t_merge:
            break
        if not hold[i]:
            g.union(*data.pairs[i])
    labels = g.labels()
    queue = [(data.pairs[i], float(p[i])) for i in np.where(p >= policy.t_review)[0]
             if labels[data.pairs[i][0]] != labels[data.pairs[i][1]]]
    return labels, queue
