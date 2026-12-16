"""Benchmark on public data: which fuel stations belong to the same owner?

Argentina's Energy Secretariat publishes the pump prices that every fuel station
declares (Resolución 314/2016), one row per station, product and time band. Each
station carries the owner's company name as typed in its own registration, and the
owner's tax id (CUIT). The same owner shows up written many ways: legal forms in
every spelling, cooperatives, a station code glued to the name, a person's surname
first or last. Different owners sometimes share a name.

That is the synthetic problem with real names. The tax id is the ground truth and is
**hidden from every method**: the question is how far names, place, brand and prices
get without it.

Source: Secretaría de Energía de la Nación, "Precios en surtidor - Resolución 314/2016",
https://datos.energia.gob.ar (Creative Commons Attribution 4.0). The file is not part
of this repository; `python -m linkage --benchmark --download` fetches it.
"""

import csv
import math
import re
import urllib.request
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from . import metrics, model
from . import pairs as pr
from .rules import Groups
from .text import canonical_form, is_company, legal_form, norm, tokens

URL = ("https://datos.energia.gob.ar/dataset/ae44cdea-0226-4a9d-8821-b32e719de6af/resource/"
       "3805dd67-4b26-456f-8d9f-261ccd37bb4a/download/precios_en_surtidor_resolucion_3142016_237.csv")
SOURCE = ("Secretaría de Energía de la Nación, «Precios en surtidor - Resolución 314/2016», "
          "datos.energia.gob.ar, CC BY 4.0")
DEFAULT_PATH = Path("data/fuel_stations/precios_en_surtidor.csv")

IDENTITY = ["both_company", "company_mismatch", "form_equal"]
GEO = ["same_brand", "same_province", "same_locality", "log_km"]
PRICE = ["common_products", "price_equal_share", "price_rel_diff", "same_update_share"]
FEATURES = pr.NAME + IDENTITY + GEO + PRICE


def download(path=DEFAULT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, path)
    return path


def load(path=DEFAULT_PATH):
    """One record per station. `true_id` is the owner's tax id: used to score, never as input."""
    stations = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            s = stations.get(r["idempresa"])
            if s is None:
                try:
                    lat, lon = float(r["latitud"]), float(r["longitud"])
                except ValueError:
                    lat = lon = None
                s = stations[r["idempresa"]] = {
                    "rid": len(stations), "name": r["empresa"].strip(), "true_id": re.sub(r"\D", "", r["cuit"]),
                    "province": r["provincia"].strip().upper(), "locality": r["localidad"].strip().upper(),
                    "brand": r["empresabandera"].strip().upper(), "lat": lat, "lon": lon, "prices": {},
                }
            try:
                s["prices"][(r["idproducto"], r["idtipohorario"])] = (float(r["precio"]), r["fecha_vigencia"][:16])
            except ValueError:
                pass
    return [s for s in stations.values() if s["name"] and s["true_id"]]


class Index:
    def __init__(self, records):
        self.rec = {r["rid"]: r for r in records}
        self.norm = {rid: norm(r["name"]) for rid, r in self.rec.items()}
        self.tok = {rid: tokens(r["name"]) for rid, r in self.rec.items()}
        df = Counter(t for ts in self.tok.values() for t in set(ts))
        n = max(len(records), 1)
        self.idf = {t: math.log(n / c) for t, c in df.items()}
        self.df = df
        self.name_count = Counter(v for v in self.norm.values() if v)
        self.company = {rid: is_company(r["name"]) for rid, r in self.rec.items()}
        self.form = {rid: legal_form(r["name"]) for rid, r in self.rec.items()}
        self.kind = {rid: canonical_form(r["name"]) for rid, r in self.rec.items()}
        self.tax = {rid: None for rid in self.rec}       # hidden: no method sees it


def candidates(ix, max_block=150):
    """Pairs that share any name word used by at most `max_block` stations."""
    blocks = defaultdict(set)
    for rid, ts in ix.tok.items():
        for t in set(ts):
            if ix.df[t] <= max_block:
                blocks[t].add(rid)
    out = set()
    for ids in blocks.values():
        out.update(combinations(sorted(ids), 2))
    return sorted(out)


def _km(a, b):
    if a["lat"] is None or b["lat"] is None:
        return np.nan
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dp, dl = p2 - p1, math.radians(b["lon"] - a["lon"])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(min(1.0, math.sqrt(h)))


def features(ix, a, b):
    ra, rb = ix.rec[a], ix.rec[b]
    f = pr.name_features(ix, a, b)
    f.update({
        "both_company": float(ix.company[a] and ix.company[b]),
        "company_mismatch": float(ix.company[a] != ix.company[b]),
        "form_equal": float(bool(ix.form[a]) and ix.form[a] == ix.form[b]),
        "same_brand": float(ra["brand"] == rb["brand"]),
        "same_province": float(ra["province"] == rb["province"]),
        "same_locality": float(ra["locality"] == rb["locality"] and ra["province"] == rb["province"]),
        "log_km": math.log1p(_km(ra, rb)),
    })
    common = ra["prices"].keys() & rb["prices"].keys()
    if common:
        pa, pb = ([ra["prices"][k] for k in common], [rb["prices"][k] for k in common])
        f.update({
            "common_products": float(len(common)),
            "price_equal_share": float(np.mean([x[0] == y[0] for x, y in zip(pa, pb)])),
            "price_rel_diff": float(np.mean([abs(x[0] - y[0]) / max(x[0], y[0], 1e-9) for x, y in zip(pa, pb)])),
            # Owners often change all their stations' prices in one sitting.
            "same_update_share": float(np.mean([x[1] == y[1] for x, y in zip(pa, pb)])),
        })
    else:
        f.update({"common_products": 0.0, "price_equal_share": np.nan, "price_rel_diff": np.nan,
                  "same_update_share": np.nan})
    return f


def never_alone(ix, a, b):
    """Pairs that go to review whatever the score, because the domain already says they are
    probably two taxpayers: two persons (without a tax id, homonyms cannot be told apart), a
    person and a company (never the same tax id), or two companies of different legal types."""
    ca, cb = ix.company[a], ix.company[b]
    if not ca and not cb:
        return True
    if ca != cb:
        return True
    ka, kb = ix.kind[a], ix.kind[b]
    return bool(ka and kb and ka != kb)


class Fold:
    """One slice of owners, shaped like `model.Data` so `model.decide` can run on it."""

    def __init__(self, records):
        self.records = records
        self.ix = Index(records)
        self.pairs = candidates(self.ix)
        rows = [features(self.ix, a, b) for a, b in self.pairs]
        self.X = np.array([[f[c] for c in FEATURES] for f in rows], dtype=float).reshape(len(rows), len(FEATURES))
        self.y = np.array([self.ix.rec[a]["true_id"] == self.ix.rec[b]["true_id"] for a, b in self.pairs], dtype=int)
        self.world = self
        self.held = np.array([never_alone(self.ix, a, b) for a, b in self.pairs], dtype=bool)

    def truth(self):
        return {r["rid"]: r["true_id"] for r in self.records}


MAX_PER_OWNER = 10


def cap(records, n=MAX_PER_OWNER, seed=0):
    """At most `n` stations per owner, keeping one of each spelling of its name first.

    The two largest networks have more than a hundred stations under one name each; left
    whole, they would be most of the same-owner pairs and every number would measure them.
    The tax id is used here only to build the benchmark, never as an input."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in records:
        by[r["true_id"]].append(r)
    out = []
    for owner in sorted(by):
        rs = by[owner]
        if len(rs) <= n:
            out += rs
            continue
        order = [rs[i] for i in rng.permutation(len(rs))]
        first, rest, seen = [], [], set()
        for r in order:
            (rest if r["name"] in seen else first).append(r)
            seen.add(r["name"])
        out += (first + rest)[:n]
    return [{**r, "rid": i} for i, r in enumerate(sorted(out, key=lambda r: r["rid"]))]


def split(records, k=3, seed=0):
    """Owners, not stations, go to folds: no owner is in two of them."""
    owners = sorted({r["true_id"] for r in records})
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(owners, rng.permutation(len(owners)) % k))
    return [Fold([r for r in records if fold_of[r["true_id"]] == i]) for i in range(k)]


def rule_labels(fold):
    """What a careful rule can do without the tax id: two companies with the same name and the
    same legal type are one owner; persons stay apart."""
    g = Groups([r["rid"] for r in fold.records])
    first = {}
    for rid, n in fold.ix.norm.items():
        if n and fold.ix.company[rid]:
            key = (n, fold.ix.kind[rid])
            if key in first:
                g.union(first[key], rid)
            else:
                first[key] = rid
    return g.labels()


def hard_recall(labels, fold):
    """Recall over same-owner pairs whose names differ after normalisation."""
    by = defaultdict(list)
    for r in fold.records:
        by[r["true_id"]].append(r["rid"])
    hard = [(a, b) for ids in by.values() for a, b in combinations(ids, 2) if fold.ix.norm[a] != fold.ix.norm[b]]
    return (sum(labels[a] == labels[b] for a, b in hard) / len(hard) if hard else 1.0), len(hard)


def blocking_recall(fold):
    by = defaultdict(list)
    for r in fold.records:
        by[r["true_id"]].append(r["rid"])
    true = {tuple(sorted(p)) for ids in by.values() for p in combinations(ids, 2)}
    return len(true & set(fold.pairs)) / len(true) if true else 1.0


METHODS = {
    "logistic regression": ("logreg", FEATURES),
    "gradient boosting": ("gbm", FEATURES),
    "  names only": ("gbm", pr.NAME + IDENTITY),
    "  without prices": ("gbm", pr.NAME + IDENTITY + GEO),
    "  without place and brand": ("gbm", pr.NAME + IDENTITY + PRICE),
}


def _score(labels, fold, queue=None):
    ev = metrics.evaluate(labels, fold.truth())
    hr, n_hard = hard_recall(labels, fold)
    out = {"precision": ev["precision"], "recall": ev["recall"], "hard_recall": hr, "n_hard": n_hard,
           "false_merges": ev["false_merges"], "owners_multi": ev["customers_multi"],
           "owners_joined": ev["customers_fully_joined"], "queue": len(queue) if queue is not None else 0}
    if queue is not None:
        truth = fold.truth()
        out["queue_true"] = sum(truth[a] == truth[b] for (a, b), _ in queue)
    return out


def run(path=DEFAULT_PATH, out="docs", seed=0, log=print):
    full = load(path)
    records = cap(full, seed=seed)
    log(f"{len(full)} stations, {len({r['true_id'] for r in full})} owners; {len(records)} after the cap")
    folds = split(records, seed=seed)
    rows = defaultdict(list)
    for i in range(3):
        train, val, test = folds[i], folds[(i + 1) % 3], folds[(i + 2) % 3]
        rows["rules (same name and legal type)"].append({**_score(rule_labels(test), test), "queue_true": 0})
        for name, (kind, columns) in METHODS.items():
            c = [FEATURES.index(x) for x in columns]
            m = model.fit(train.X[:, c], train.y, kind)
            pv = model.proba(m, val.X[:, c])
            pol = model.Policy(model.threshold_for_precision(pv, val.y, 0.995),
                               model.threshold_for_recall(pv, val.y, 0.98), tax_guard=False)
            labels, queue = model.decide(test, model.proba(m, test.X[:, c]), pol, held=test.held)
            rows[name].append(_score(labels, test, queue))
    report = _report(full, records, folds, rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "benchmark.md").write_text(report, encoding="utf-8", newline="\n")
    log(f"written to {out}/benchmark.md")
    return rows


def _report(full, records, folds, rows):
    owners = Counter(r["true_id"] for r in full)
    multi = sum(1 for n in owners.values() if n > 1)
    capped = sum(1 for n in owners.values() if n > MAX_PER_OWNER)
    lines = [
        "# Benchmark on public data: fuel stations and their owners", "",
        f"Source: {SOURCE}. Snapshot of {len(full):,} stations and {len(owners):,} owners "
        f"({multi:,} owners with more than one station). The owner's tax id is the ground truth and is hidden "
        "from every method.", "",
        f"The {capped} owners with more than {MAX_PER_OWNER} stations keep {MAX_PER_OWNER}, one of each spelling of "
        f"their name first; otherwise the two largest networks (over a hundred stations each, almost all under one "
        f"name) would be most of the same-owner pairs. {len(records):,} stations remain.", "",
        "Owners are split in three folds; each row trains on one, picks thresholds on the next and is measured on "
        "the third, rotating. Mean over the three (min–max). Some pairs never merge automatically and go to "
        "review whatever the score: two persons (without a tax id homonyms cannot be told apart), a person and a "
        "company, and two companies of different legal types (an SA and an SRL are two legal persons).", "",
        f"Blocking keeps {np.mean([blocking_recall(f) for f in folds]):.1%} of the same-owner pairs.", "",
        "| Method | Precision | Recall | Recall, pairs whose names differ | Wrong merges | Owners fully joined "
        "| Review queue | True pairs in queue |", "|-|-|-|-|-|-|-|-|",
    ]

    def fmt(v, pct=True):
        mean, lo, hi = statistics(v)
        if pct:
            return f"{mean:.1%}" + ("" if hi - lo < 0.0005 else f" ({lo:.1%}–{hi:.1%})")
        return f"{mean:.1f}" + ("" if hi == lo else f" ({lo:g}–{hi:g})")

    for name, runs in rows.items():
        label = ("↳ " + name.strip()) if name.startswith("  ") else name
        col = lambda k: [r[k] for r in runs]  # noqa: E731
        queue = "—" if name.startswith("rules") else fmt(col("queue"), False)
        qtrue = "—" if name.startswith("rules") else fmt(col("queue_true"), False)
        lines.append(f"| {label} | {fmt(col('precision'))} | {fmt(col('recall'))} | {fmt(col('hard_recall'))} | "
                     f"{fmt(col('false_merges'), False)} | {fmt(col('owners_joined'), False)} of "
                     f"{np.mean(col('owners_multi')):.0f} | {queue} | {qtrue} |")
    return "\n".join(lines) + "\n"


def statistics(values):
    return float(np.mean(values)), float(min(values)), float(max(values))
