import numpy as np

from linkage import experiments, metrics, model, pairs, rules, synth


def test_blocking_keeps_nearly_all_true_named_pairs(small_data):
    named = {r["rid"] for r in small_data.world.records if r["name"]}
    truth = small_data.world.truth()
    true_named = {(a, b) for a in named for b in named if a < b and truth[a] == truth[b]}
    assert len(true_named & set(small_data.pairs)) / len(true_named) > 0.95


def test_features_are_finite_where_names_exist(small_data):
    X = small_data.X
    assert X.shape == (len(small_data.pairs), len(pairs.FEATURES))
    assert not np.isnan(X).any()


def test_metrics_count_a_wrong_merge():
    truth = {0: "a", 1: "a", 2: "b"}
    assert metrics.evaluate({0: 0, 1: 0, 2: 2}, truth)["false_merges"] == 0
    ev = metrics.evaluate({0: 0, 1: 0, 2: 0}, truth)
    assert ev["false_merges"] == 1 and ev["recall"] == 1.0 and ev["precision"] == 1 / 3


def test_cannot_link_stops_transitive_glue(small_data):
    a, b, c = (r["rid"] for r in small_data.world.records[:3])
    g = rules.Groups([a, b, c], cannot=[(a, c)])
    assert g.union(a, b)
    assert not g.union(b, c)


def test_model_beats_rules_on_an_unseen_world(small_data):
    test = model.build(synth.generate(500, seed=12))
    m = model.fit(small_data.X, small_data.y, "logreg")
    p = model.proba(m, test.X)
    pol = model.Policy(model.threshold_for_precision(model.proba(m, small_data.X), small_data.y), 0.1)
    labels, queue = model.decide(test, p, pol)
    ev = metrics.evaluate(labels, test.world.truth())
    base = metrics.evaluate(rules.resolve(test.world.records).labels, test.world.truth())
    assert ev["recall"] > base["recall"]
    assert ev["precision"] > 0.97


def test_weak_labels_abstain_and_are_mostly_right(small_data):
    keep, y = experiments.weak_labels(small_data)
    assert 0 < len(keep) < len(small_data.pairs)
    assert (y == small_data.y[keep]).mean() > 0.99


def test_quick_run_writes_report(tmp_path):
    experiments.run(tmp_path, customers=300, test_seeds=(3,), budgets=(0, 25), log=lambda *_: None)
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "Rules vs models" in text and (tmp_path / "precision_recall.png").exists()


def test_one_customer_one_tax_id():
    g = rules.Groups([0, 1, 2], exclusive={0: "A", 1: None, 2: "B"})
    assert g.union(0, 1)
    assert not g.union(1, 2)          # 1 already sits with A; joining B would give two tax ids
    assert g.find(2) == 2


def test_person_pairs_without_matching_tax_id_are_held(small_data):
    p = np.ones(len(small_data.pairs))       # a model that is sure of everything
    held = model.risky(small_data)
    assert held.any() and not held.all()
    free, _ = model.decide(small_data, p, model.Policy(0.5, 0.1, persons_need_tax_id=False))
    kept, queue = model.decide(small_data, p, model.Policy(0.5, 0.1))
    assert len(set(kept.values())) > len(set(free.values()))
    i = int(np.where(held)[0][0])
    a, b = small_data.pairs[i]
    lonely = {a, b} - {x for j, pair in enumerate(small_data.pairs) if not held[j] for x in pair}
    if lonely:                                # no other route joins them
        assert kept[a] != kept[b] and (small_data.pairs[i], 1.0) in queue
