"""How good a clustering is, counted the way the business feels it.

- false merges: predicted clusters that hold more than one real customer. Each one
  silently mixes two purchase histories. The number that must stay at zero.
- pairwise precision / recall over record pairs.
- recall of the links that matter: of the real customers that exist in more than one
  record, how many are fully joined.
"""

from collections import defaultdict
from itertools import combinations


def _pairs(labels):
    by = defaultdict(list)
    for rid, c in labels.items():
        by[c].append(rid)
    out = set()
    for ids in by.values():
        out.update(combinations(sorted(ids), 2))
    return out


def evaluate(labels, truth, named=None):
    """`labels`: rid -> predicted cluster; `truth`: rid -> real customer. `named`: the rids
    that carry a name; pairs where either side has no name cannot be linked by name,
    so recall is also reported over the pairs that can."""
    pred, real = _pairs(labels), _pairs(truth)
    tp = len(pred & real)
    linkable = {p for p in real if named is None or (p[0] in named and p[1] in named)}
    clusters = defaultdict(set)
    for rid, c in labels.items():
        clusters[c].add(truth[rid])
    false_merges = sum(1 for ids in clusters.values() if len(ids) > 1)
    by_customer = defaultdict(set)
    for rid, t in truth.items():
        by_customer[t].add(labels[rid])
    multi = [t for t, rids in _members(truth).items() if len(rids) > 1]
    joined = sum(1 for t in multi if len(by_customer[t]) == 1 and len(clusters[next(iter(by_customer[t]))]) == 1)
    return {
        "pairs_predicted": len(pred),
        "pairs_true": len(real),
        "precision": tp / len(pred) if pred else 1.0,
        "recall": tp / len(real) if real else 1.0,
        "recall_linkable": len(pred & linkable) / len(linkable) if linkable else 1.0,
        "false_merges": false_merges,
        "customers_multi": len(multi),
        "customers_fully_joined": joined,
    }


def _members(labels):
    by = defaultdict(set)
    for rid, c in labels.items():
        by[c].add(rid)
    return by
