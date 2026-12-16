"""Candidate pairs (blocking) and the features of each pair.

Comparing every record with every other is n² and mostly pointless. Two records
become a candidate pair when they share a valid tax id, or a first or last name
token (first *or* last, because one system stores persons surname-first). Blocks
larger than `max_block` are skipped: a token like JUAN says nothing.

Features fall in three groups, so that an ablation can drop any of them:
- identity: tax ids (equal, conflicting, missing), legal form, person vs company;
- name: string similarities, the rule's "compatible" test, and how rare the shared
  words are (two records called GONZALEZ JUAN are weaker evidence than two called
  VILLALBA NOEMI);
- behaviour: what each record bought, when, and how much. Customers keep their
  ticket size and product mix across systems, and the gap between the last purchase
  in one system and the first in the next is short for the same customer.
"""

import math
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from .synth import FAMILIES, SYSTEMS
from .text import compatible, is_company, legal_form, norm, tokens, valid_tax_id

IDENTITY = ["tax_equal", "tax_conflict", "tax_one_missing", "tax_both_missing", "both_company",
            "company_mismatch", "form_equal", "same_system"]
NAME = ["jaro_winkler", "token_sort", "token_set", "partial", "compatible", "shared_idf", "missing_idf",
        "name_freq", "len_diff", "first_initial_equal"]
BEHAVIOUR = ["gap_days", "overlap", "ticket_diff", "mix_cosine", "rate_diff", "n_min"]
ERA = ["era_legacy_interim", "era_legacy_odoo", "era_interim_odoo"]
FEATURES = IDENTITY + NAME + BEHAVIOUR + ERA


class Index:
    """Everything about the records that the pair features need, computed once."""

    def __init__(self, records):
        self.rec = {r["rid"]: r for r in records}
        self.tax = {rid: valid_tax_id(r["tax_id"]) for rid, r in self.rec.items()}
        self.norm = {rid: norm(r["name"]) if r["name"] else "" for rid, r in self.rec.items()}
        self.tok = {rid: tokens(r["name"]) if r["name"] else [] for rid, r in self.rec.items()}
        df = Counter(t for ts in self.tok.values() for t in set(ts))
        n = max(len(records), 1)
        self.idf = {t: math.log(n / c) for t, c in df.items()}
        self.name_count = Counter(v for v in self.norm.values() if v)
        self.company = {rid: bool(r["name"]) and is_company(r["name"]) for rid, r in self.rec.items()}
        self.form = {rid: legal_form(r["name"]) if r["name"] else "" for rid, r in self.rec.items()}
        self.beh = {rid: _behaviour(r["purchases"]) for rid, r in self.rec.items()}


def _behaviour(purchases):
    days = [p[0] for p in purchases]
    usd = [p[1] for p in purchases]
    mix = np.zeros(len(FAMILIES))
    for p in purchases:
        mix[p[2]] += 1
    first, last = min(days), max(days)
    return {"first": first, "last": last, "n": len(days), "ticket": math.log(float(np.median(usd)) + 1),
            "mix": mix / mix.sum(), "rate": math.log(len(days) / (last - first + 30))}


def candidates(ix, max_block=400, named_only=True):
    blocks = defaultdict(set)
    for rid, ts in ix.tok.items():
        if ts:
            blocks["n:" + ts[0]].add(rid)
            blocks["n:" + ts[-1]].add(rid)
        if ix.tax[rid]:
            blocks["t:" + ix.tax[rid]].add(rid)
    out, skipped = set(), 0
    for ids in blocks.values():
        if len(ids) > max_block:
            skipped += 1
            continue
        out.update(combinations(sorted(ids), 2))
    if named_only:
        out = {(a, b) for a, b in out if ix.norm[a] and ix.norm[b]}
    return sorted(out), skipped


def features(ix, a, b):
    ra, rb = ix.rec[a], ix.rec[b]
    ta, tb = ix.tax[a], ix.tax[b]
    f = {
        "tax_equal": float(bool(ta) and ta == tb),
        "tax_conflict": float(bool(ta) and bool(tb) and ta != tb),
        "tax_one_missing": float(bool(ta) != bool(tb)),
        "tax_both_missing": float(not ta and not tb),
        "both_company": float(ix.company[a] and ix.company[b]),
        "company_mismatch": float(ix.company[a] != ix.company[b]),
        "form_equal": float(bool(ix.form[a]) and ix.form[a] == ix.form[b]),
        "same_system": float(ra["system"] == rb["system"]),
    }
    f.update(name_features(ix, a, b))
    f.update(behaviour_features(ix, a, b))
    era = tuple(sorted((ra["system"], rb["system"]), key=SYSTEMS.index))
    f["era_legacy_interim"] = float(era == ("legacy", "interim"))
    f["era_legacy_odoo"] = float(era == ("legacy", "odoo"))
    f["era_interim_odoo"] = float(era == ("interim", "odoo"))
    return f


def name_features(ix, a, b):
    """The NAME group. `ix` needs: rec (with "name"), norm, tok, idf, name_count."""
    na, nb = ix.norm[a], ix.norm[b]
    if not (na and nb):
        return {k: np.nan for k in NAME}
    sa, sb = set(ix.tok[a]), set(ix.tok[b])
    shared, diff = sa & sb, sa ^ sb
    total = sum(ix.idf.get(t, 0) for t in sa | sb) or 1.0
    return {
        "jaro_winkler": JaroWinkler.similarity(na, nb),
        "token_sort": fuzz.token_sort_ratio(na, nb) / 100,
        "token_set": fuzz.token_set_ratio(na, nb) / 100,
        "partial": fuzz.partial_ratio(na, nb) / 100,
        "compatible": float(compatible(ix.rec[a]["name"], ix.rec[b]["name"])),
        "shared_idf": sum(ix.idf.get(t, 0) for t in shared) / total,
        "missing_idf": sum(ix.idf.get(t, 0) for t in diff) / total,
        "name_freq": math.log(ix.name_count[na]) if na == nb else 0.0,
        "len_diff": abs(len(sa) - len(sb)),
        "first_initial_equal": float(min(sa or {""})[:1] == min(sb or {""})[:1]),
    }


def behaviour_features(ix, a, b):
    ba, bb = ix.beh[a], ix.beh[b]
    early, late = (ba, bb) if ba["first"] <= bb["first"] else (bb, ba)
    gap = late["first"] - early["last"]
    num = float(np.dot(ba["mix"], bb["mix"]))
    den = float(np.linalg.norm(ba["mix"]) * np.linalg.norm(bb["mix"])) or 1.0
    return {
        "gap_days": float(max(gap, 0)),
        "overlap": float(max(-gap, 0)),
        "ticket_diff": abs(ba["ticket"] - bb["ticket"]),
        "mix_cosine": num / den,
        "rate_diff": abs(ba["rate"] - bb["rate"]),
        "n_min": float(min(ba["n"], bb["n"])),
    }


def matrix(ix, pairs, columns=FEATURES):
    rows = []
    for a, b in pairs:
        f = features(ix, a, b)
        rows.append([f[c] for c in columns])
    return np.array(rows, dtype=float).reshape(len(rows), len(columns))


def labels(ix, pairs):
    return np.array([ix.rec[a]["true_id"] == ix.rec[b]["true_id"] for a, b in pairs], dtype=int)
