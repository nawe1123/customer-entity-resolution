"""Every number in the README comes from here: `python -m linkage`.

Worlds are generated from separate seeds: the model trains on one, thresholds are
chosen on a second, and results are reported on three more it has never seen.

1. Rules vs models, with ablations (which group of features earns its place).
2. Few labels: in production the review queue had no answers yet. How far do labels
   derived from the rules alone get, and how many human answers close the gap?
3. Interim codes without a name: can buying behaviour alone point a reviewer to the
   right legacy customer?
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import metrics, model, rules, synth
from . import pairs as pr
from .synth import WINDOWS

TARGET_PRECISION = 0.995
TARGET_REVIEW_RECALL = 0.98
# name: (model, feature columns, hold person pairs without a matching tax id for review)
METHODS = {
    "logistic regression": ("logreg", pr.FEATURES, True),
    "gradient boosting": ("gbm", pr.FEATURES, True),
    "  threshold only, no person hold": ("gbm", pr.FEATURES, False),
    "  without behaviour": ("gbm", pr.IDENTITY + pr.NAME + pr.ERA, True),
    "  without word rarity": ("gbm", [c for c in pr.FEATURES if c not in ("shared_idf", "missing_idf",
                                                                           "name_freq")], True),
}


def cols(columns):
    return [pr.FEATURES.index(c) for c in columns]


def named(world):
    return {r["rid"] for r in world.records if r["name"]}


def true_in(queue, truth):
    return sum(truth[a] == truth[b] for a, b in queue)


# ------------------------------------------------------------------ 1. main comparison

def compare(train, val, tests):
    rows = defaultdict(list)
    for t in tests:
        truth = t.world.truth()
        r = rules.resolve(t.world.records)
        ev = metrics.evaluate(r.labels, truth, named(t.world))
        rows["rules (baseline)"].append({**ev, "queue": len(r.queue), "queue_true": true_in(r.queue, truth)})
    policies = {}
    for name, (kind, columns, hold) in METHODS.items():
        c = cols(columns)
        m = model.fit(train.X[:, c], train.y, kind)
        pv = model.proba(m, val.X[:, c])
        pol = model.Policy(model.threshold_for_precision(pv, val.y, TARGET_PRECISION),
                           model.threshold_for_recall(pv, val.y, TARGET_REVIEW_RECALL),
                           persons_need_tax_id=hold)
        policies[name] = pol
        for t in tests:
            truth = t.world.truth()
            pt = model.proba(m, t.X[:, c])
            labels, queue = model.decide(t, pt, pol)
            ev = metrics.evaluate(labels, truth, named(t.world))
            rows[name].append({**ev, "queue": len(queue), "queue_true": true_in([q for q, _ in queue], truth),
                               "ap": model.average_precision(pt, t.y)})
    return rows, policies


def summarise(rows):
    out = {}
    for name, runs in rows.items():
        out[name] = {k: (statistics.mean(r[k] for r in runs), min(r[k] for r in runs), max(r[k] for r in runs))
                     for k in runs[0]}
    return out


SWEEP = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]


def sweep(train, tests, kind="gbm"):
    """Wrong merges and recall summed over the test worlds, for a range of merge
    thresholds, with and without holding person pairs for review."""
    m = model.fit(train.X, train.y, kind)
    scores = [model.proba(m, t.X) for t in tests]
    points = []
    for th in SWEEP:
        row = [th]
        for hold in (False, True):
            wrong, rec = 0, []
            for t, pt in zip(tests, scores):
                labels, _ = model.decide(t, pt, model.Policy(th, th, persons_need_tax_id=hold))
                ev = metrics.evaluate(labels, t.world.truth(), named(t.world))
                wrong += ev["false_merges"]
                rec.append(ev["recall_linkable"])
            row += [wrong, float(np.mean(rec))]
        points.append(tuple(row))
    return points


# ------------------------------------------------------------------ 2. few labels

WEAK_NEGATIVE_TOKEN_SET = 0.7


def weak_labels(data):
    """Labels a team has on day one without answering anything, from two labelling
    functions that only speak when they are sure, and abstain otherwise:

    - positive: the rules merged the pair (same valid tax id and compatible names, or a
      unique company name);
    - negative: both tax ids are valid and different, or the names share too little
      (token-set similarity below 0.7).

    Everything else, including the whole review queue, stays unlabelled. Calling every
    unmerged pair negative would teach the model the rules' blind spots as truth."""
    r = rules.resolve(data.world.records)
    i_conflict = pr.FEATURES.index("tax_conflict")
    i_set = pr.FEATURES.index("token_set")
    y, keep = [], []
    for i, (a, b) in enumerate(data.pairs):
        if r.labels[a] == r.labels[b]:
            y.append(1)
            keep.append(i)
        elif data.X[i, i_conflict] == 1 or data.X[i, i_set] < WEAK_NEGATIVE_TOKEN_SET:
            y.append(0)
            keep.append(i)
    return np.array(keep), np.array(y)


def label_budget(train, tests, budgets, strategy, seed=0, batch=25, weight=5.0):
    """Start from weak labels, ask a simulated reviewer `batch` pairs at a time, retrain.
    Returns, per budget, AP and recall at the target precision averaged over `tests`.
    Uncertainty sampling only asks about pairs the labelling functions abstained on."""
    rng = np.random.default_rng(seed)
    keep, y_weak = weak_labels(train)
    known = {int(i): int(v) for i, v in zip(keep, y_weak)}
    human = {}
    out = {}
    target = max(budgets)
    while True:
        idx = np.array(sorted(known))
        X = train.X[idx]
        y = np.array([human.get(i, known[i]) for i in idx])
        w = np.array([weight if i in human else 1.0 for i in idx])
        m = model.fit(X, y, "gbm", weight=w)
        if len(human) in budgets:
            scores = []
            for t in tests:
                pt = model.proba(m, t.X)
                scores.append((model.average_precision(pt, t.y), model.recall_at_precision(pt, t.y, TARGET_PRECISION)))
            out[len(human)] = tuple(float(np.mean(v)) for v in zip(*scores))
        if len(human) >= target:
            return out
        weak = set(int(i) for i in keep)
        pool = np.array([i for i in range(len(train.pairs)) if i not in human
                         and (strategy == "random" or i not in weak)])
        if strategy == "uncertainty":
            p = model.proba(m, train.X[pool])
            pick = pool[np.argsort(np.abs(p - 0.5))[:batch]]
        else:
            pick = rng.choice(pool, size=batch, replace=False)
        for i in pick:
            human[int(i)] = int(train.y[i])
            known[int(i)] = int(train.y[i])


# ------------------------------------------------------------------ 3. nameless codes

BEH_COLS = pr.BEHAVIOUR + ["from_legacy"]


def nameless_candidates(world, only_nameless):
    """For each interim record: legacy records whose last purchase falls in the two years
    before it starts, and every Odoo record."""
    ix = pr.Index(world.records)
    legacy = [r for r in world.records if r["system"] == "legacy"]
    odoo = [r for r in world.records if r["system"] == "odoo"]
    out = {}
    for r in world.records:
        if r["system"] != "interim" or (only_nameless and r["name"]):
            continue
        first = ix.beh[r["rid"]]["first"]
        cands = [x["rid"] for x in legacy if first - 730 <= ix.beh[x["rid"]]["last"] <= first]
        cands += [x["rid"] for x in odoo]
        out[r["rid"]] = cands
    return ix, out


def _beh_matrix(ix, rid, cands):
    rows = []
    for c in cands:
        f = pr.behaviour_features(ix, rid, c)
        rows.append([f[k] for k in pr.BEHAVIOUR] + [float(ix.rec[c]["system"] == "legacy")])
    return np.array(rows, dtype=float).reshape(len(rows), len(BEH_COLS))


def nameless(train_world, test_worlds):
    ix, cand = nameless_candidates(train_world, only_nameless=False)
    X, y = [], []
    for rid, cs in cand.items():
        if cs:
            X.append(_beh_matrix(ix, rid, cs))
            y += [ix.rec[c]["true_id"] == ix.rec[rid]["true_id"] for c in cs]
    m = model.fit(np.vstack(X), np.array(y, dtype=int), "gbm")
    results = []
    for w in test_worlds:
        ix, cand = nameless_candidates(w, only_nameless=True)
        hits1 = hits5 = reachable = has_match = 0
        sizes, scores, truth_flags = [], [], []
        others = defaultdict(set)
        for r in w.records:
            if r["system"] != "interim":
                others[r["true_id"]].add(r["rid"])
        for rid, cs in cand.items():
            tid = ix.rec[rid]["true_id"]
            if others[tid]:
                has_match += 1
            if not cs:
                continue
            sizes.append(len(cs))
            p = model.proba(m, _beh_matrix(ix, rid, cs))
            flags = [ix.rec[c]["true_id"] == tid for c in cs]
            scores += list(p)
            truth_flags += flags
            if not any(flags):
                continue
            reachable += 1
            rank = [flags[i] for i in np.argsort(-p)]
            hits1 += rank[0]
            hits5 += any(rank[:5])
        scores, truth_flags = np.array(scores), np.array(truth_flags, dtype=int)
        results.append({
            "nameless": len(cand), "with_a_match_elsewhere": has_match, "match_in_candidates": reachable,
            "median_candidates": float(np.median(sizes)) if sizes else 0.0,
            "hit_at_1": hits1 / reachable if reachable else 0.0,
            "hit_at_5": hits5 / reachable if reachable else 0.0,
            "recall_at_99_precision": model.recall_at_precision(scores, truth_flags, 0.99),
            "recall_at_90_precision": model.recall_at_precision(scores, truth_flags, 0.90),
        })
    return results


# ------------------------------------------------------------------ report

def _fmt(v, pct=True):
    mean, lo, hi = v
    if pct:
        return f"{mean:.1%}" + ("" if hi - lo < 0.0005 else f" ({lo:.1%}–{hi:.1%})")
    return f"{mean:.1f}" + ("" if hi == lo else f" ({lo:g}–{hi:g})")


def write_report(out, summary, policies, points, budget, nl, sizes):
    lines = ["# Results", "",
             f"Generated by `python -m linkage`. Worlds of {sizes['customers']} invented customers; "
             f"train seed {sizes['train']}, validation seed {sizes['val']}, test seeds {sizes['tests']}. "
             "Each cell: mean over the test worlds (min–max).", "",
             "## 1. Rules vs models", "",
             "| Method | Precision | Recall (all pairs) | Recall (pairs with names) | Wrong merges | "
             "Customers fully joined | Review queue | True pairs in queue |",
             "|-|-|-|-|-|-|-|-|"]
    for name, s in summary.items():
        lines.append(f"| {name.strip() if not name.startswith('  ') else '↳ ' + name.strip()} | "
                     f"{_fmt(s['precision'])} | {_fmt(s['recall'])} | {_fmt(s['recall_linkable'])} | "
                     f"{_fmt(s['false_merges'], False)} | {_fmt(s['customers_fully_joined'], False)} | "
                     f"{_fmt(s['queue'], False)} | {_fmt(s['queue_true'], False)} |")
    lines += ["", f"Model thresholds come from the validation world: merge at precision ≥ {TARGET_PRECISION:.1%}, "
              f"send to review down to {TARGET_REVIEW_RECALL:.0%} recall. Unless marked, two persons whose tax ids "
              "do not match are never merged automatically: they go to review whatever the score.", "",
              "| Method | Merge if p ≥ | Review if p ≥ |", "|-|-|-|"]
    for name, p in policies.items():
        lines.append(f"| {name.strip()} | {p.t_merge:.4f} | {p.t_review:.4f} |")
    lines += ["", "## 2. Few labels", "",
              f"Day one: {budget['n_weak']:,} of {budget['n_train_pairs']:,} training pairs get a weak label from "
              "the rules (merged → same; conflicting tax ids or very different names → different); the rest stay "
              "unlabelled. Then a simulated reviewer answers 25 pairs at a time and the model is retrained. "
              f"Mean over {budget['n_worlds']} test worlds of recall at {TARGET_PRECISION:.1%} precision, "
              "with the threshold chosen in hindsight (an upper bound for each model). "
              "Random sampling: mean of 3 runs.", "",
              "| Human answers | Uncertainty: AP | Uncertainty: recall | Random: AP | Random: recall |", "|-|-|-|-|-|"]
    for k in sorted(budget["uncertainty"]):
        u, r = budget["uncertainty"][k], budget["random"][k]
        lines.append(f"| {k} | {u[0]:.3f} | {u[1]:.1%} | {r[0]:.3f} | {r[1]:.1%} |")
    f = budget["full"]
    lines.append(f"| all ({budget['n_train_pairs']:,} pairs) | {f[0]:.3f} | {f[1]:.1%} | | |")
    lines += ["", "## 3. Interim codes without a name", "",
              "| Test world | Nameless codes | With a match in another system | Match among candidates | "
              "Median candidates | Right one ranked 1st | In the top 5 | Recall at 90% precision | "
              "Recall at 99% precision |", "|-|-|-|-|-|-|-|-|-|"]
    for seed, r in zip(sizes["tests"], nl):
        lines.append(f"| {seed} | {r['nameless']} | {r['with_a_match_elsewhere']} | {r['match_in_candidates']} | "
                     f"{r['median_candidates']:.0f} | {r['hit_at_1']:.1%} | {r['hit_at_5']:.1%} | "
                     f"{r['recall_at_90_precision']:.1%} | {r['recall_at_99_precision']:.1%} |")
    lines += ["", f"## Threshold sweep (gradient boosting, wrong merges summed over the {len(sizes['tests'])} "
              "test worlds)", "",
              "| Merge if p ≥ | Threshold only: wrong merges | Threshold only: recall | "
              "With person hold: wrong merges | With person hold: recall |", "|-|-|-|-|-|"]
    for t, w0, r0, w1, r1 in points:
        lines.append(f"| {t} | {w0} | {r0:.1%} | {w1} | {r1:.1%} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def charts(out, summary, points, budget, ntests):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([p[2] for p in points], [p[1] for p in points], marker="o", color="#9AA6B5",
            label="model, threshold only")
    ax.plot([p[4] for p in points], [p[3] for p in points], marker="o", color="#1D4E5F",
            label="model, persons need a matching tax id")
    r = summary["rules (baseline)"]
    ax.scatter([r["recall_linkable"][0]], [r["false_merges"][0] * ntests], color="#B4432A", s=80, zorder=3,
               label="rules")
    ax.set_xlabel("recall over pairs where both records have a name")
    ax.set_ylabel(f"wrong merges, summed over {ntests} test worlds")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=-0.5)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("Each point is a merge threshold")
    fig.tight_layout()
    fig.savefig(out / "precision_recall.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for strategy, color in (("uncertainty", "#1D4E5F"), ("random", "#9AA6B5")):
        ks = sorted(budget[strategy])
        ax.plot(ks, [budget[strategy][k][1] for k in ks], marker="o", color=color,
                label=f"{strategy} sampling")
    ax.axhline(budget["full"][1], color="#1D4E5F", ls="--", lw=1, label="all labels")
    ax.set_xlabel("pairs answered by a person")
    ax.set_ylabel(f"recall at {TARGET_PRECISION:.1%} precision")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Starting from the rules' own labels")
    fig.tight_layout()
    fig.savefig(out / "label_budget.png", dpi=150)
    plt.close(fig)


def run(out="results", customers=2500, train_seed=1, val_seed=2, test_seeds=(3, 4, 5, 6, 7),
        budgets=(0, 25, 50, 100, 200, 400, 800), log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log("building worlds")
    train = model.build(synth.generate(customers, seed=train_seed))
    val = model.build(synth.generate(customers, seed=val_seed))
    tests = [model.build(synth.generate(customers, seed=s)) for s in test_seeds]
    log("1. rules vs models")
    rows, policies = compare(train, val, tests)
    summary = summarise(rows)
    points = sweep(train, tests)
    log("2. few labels")
    few = tests[:3]   # the label-budget curves retrain dozens of times; three worlds are enough
    budget = {"uncertainty": label_budget(train, few, set(budgets), "uncertainty")}
    runs = [label_budget(train, few, set(budgets), "random", seed=s) for s in range(3)]
    budget["random"] = {k: tuple(float(np.mean(v)) for v in zip(*(r[k] for r in runs))) for k in runs[0]}
    full_m = model.fit(train.X, train.y, "gbm")
    full = [(model.average_precision(model.proba(full_m, t.X), t.y),
             model.recall_at_precision(model.proba(full_m, t.X), t.y, TARGET_PRECISION)) for t in few]
    budget["full"] = tuple(float(np.mean(v)) for v in zip(*full))
    keep, _ = weak_labels(train)
    budget["n_weak"] = len(keep)
    budget["n_train_pairs"] = len(train.pairs)
    budget["n_worlds"] = len(few)
    log("3. nameless codes")
    nl = nameless(train.world, [t.world for t in tests])
    sizes = {"customers": customers, "train": train_seed, "val": val_seed, "tests": list(test_seeds)}
    write_report(out, summary, policies, points, budget, nl, sizes)
    charts(out, summary, points, budget, len(tests))
    (out / "results.json").write_text(json.dumps(
        {"summary": summary, "policies": {k: vars(v) for k, v in policies.items()}, "sweep": points,
         "label_budget": {k: v for k, v in budget.items()}, "nameless": nl, "sizes": sizes},
        indent=1, default=str), encoding="utf-8")
    log(f"written to {out}/")
    return summary


assert WINDOWS  # the windows define the candidate rules above
