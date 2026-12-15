"""The rule-based resolver: the baseline, and the one in production before any model.

Its contract is "never merge on a doubt": a customer split in two is fixed later, two
customers merged by mistake corrupt the history without anyone noticing. So it merges
only on

1. a human decision ("same" merges, "different" forbids a merge whatever else matches);
2. the same valid tax id AND compatible names with every record already in the group;
3. an interim record whose name equals that of exactly one *company* elsewhere
   (a person with the same name is not enough).

Everything that looks related but fails those tests goes to a review queue.
"""

import difflib
from collections import defaultdict
from dataclasses import dataclass

from .text import compatible, is_company, norm, valid_tax_id


class Groups:
    """Union-find that refuses a union when a cannot-link pair would end up together, or,
    given `exclusive` (rid -> value or None), when the group would hold two different values:
    one customer has one tax id."""

    def __init__(self, nodes, cannot=(), exclusive=None):
        self.of = {k: k for k in nodes}
        self.members = {k: {k} for k in nodes}
        self.cannot = set(cannot) | {(b, a) for a, b in cannot}
        self.exclusive = exclusive or {}
        self.values = {k: {self.exclusive[k]} if self.exclusive.get(k) else set() for k in nodes}

    def find(self, k):
        return self.of[k]

    def blocked(self, a, b):
        ga, gb = self.of[a], self.of[b]
        return any((x, y) in self.cannot for x in self.members[ga] for y in self.members[gb])

    def union(self, a, b):
        ga, gb = self.of[a], self.of[b]
        if ga == gb:
            return True
        if len(self.values[ga] | self.values[gb]) > 1 or self.blocked(a, b):
            return False
        if len(self.members[ga]) < len(self.members[gb]):
            ga, gb = gb, ga
        for k in self.members.pop(gb):
            self.of[k] = ga
            self.members[ga].add(k)
        self.values[ga] |= self.values.pop(gb)
        return True

    def labels(self):
        return dict(self.of)


@dataclass
class RuleResult:
    labels: dict      # rid -> cluster id
    method: dict      # rid -> how it joined its cluster
    queue: dict       # (rid, rid) -> (reason, similarity)


def resolve(records, decisions=()):
    """`decisions`: (rid_a, rid_b, "same" | "different") answered by a person."""
    rec = {r["rid"]: r for r in records}
    tax = {rid: valid_tax_id(r["tax_id"]) for rid, r in rec.items()}
    nn = {rid: norm(r["name"]) if r["name"] else "" for rid, r in rec.items()}
    different = [(a, b) for a, b, d in decisions if d == "different"]
    g = Groups(rec, different)
    method, queue = {}, {}

    def to_queue(a, b, reason, sim=None):
        pair = tuple(sorted((a, b)))
        if pair not in queue and (a, b) not in g.cannot and g.find(a) != g.find(b):
            queue[pair] = (reason, sim)

    for a, b, d in decisions:
        if d == "same" and g.union(a, b):
            method.setdefault(b, "human")

    by_tax = defaultdict(list)
    for rid, t in tax.items():
        if t:
            by_tax[t].append(rid)
    order = {"legacy": 0, "odoo": 1, "interim": 2}
    for ids in by_tax.values():
        ids.sort(key=lambda k: (order[rec[k]["system"]], k))
        for i, k in enumerate(ids):
            for other in ids[:i]:
                if g.find(k) == g.find(other):
                    break
                group = g.members[g.find(other)]
                if all(compatible(rec[k]["name"], rec[x]["name"]) for x in group if rec[x]["name"]):
                    if g.union(other, k):
                        method.setdefault(k, "tax_id")
                        break
        for i, k in enumerate(ids):
            for other in ids[:i]:
                if g.find(k) != g.find(other):
                    to_queue(other, k, "same tax id, different name")

    by_name = defaultdict(set)
    for rid, n in nn.items():
        if n and rec[rid]["system"] != "interim":
            by_name[n].add(rid)
    for rid, r in rec.items():
        if r["system"] != "interim" or not nn[rid]:
            continue
        equal = by_name.get(nn[rid], set())
        if not equal:
            continue
        if len({g.find(x) for x in equal}) == 1 and is_company(r["name"]) and g.union(next(iter(equal)), rid):
            method.setdefault(rid, "company_name")
        else:
            reason = "person: same name" if not is_company(r["name"]) else "company: name in several customers"
            for x in equal:
                to_queue(rid, x, reason, 1.0)

    # Look-alikes: a lone interim record, or an Odoo record without tax id, against names
    # in other systems that start with the same word.
    by_first = defaultdict(list)
    for n, ids in by_name.items():
        by_first[n.split()[0]].extend((n, x) for x in ids)
    for rid, r in rec.items():
        n = nn[rid]
        alone = len(g.members[g.find(rid)]) == 1
        if not n or not ((r["system"] == "interim" and alone) or (r["system"] == "odoo" and not tax[rid])):
            continue
        for other_n, x in by_first.get(n.split()[0], ()):
            if rec[x]["system"] == r["system"] or g.find(x) == g.find(rid):
                continue
            s = difflib.SequenceMatcher(None, n, other_n).ratio()
            if s >= 0.88:
                to_queue(rid, x, "look-alike" if s < 1 else "same name, no tax id", round(s, 3))

    for rid in rec:
        method.setdefault(rid, "own")
    return RuleResult(g.labels(), method, queue)
