from collections import Counter

from linkage import synth, text


def test_same_seed_same_world():
    a, b = synth.generate(200, seed=5), synth.generate(200, seed=5)
    assert [(r["name"], r["tax_id"]) for r in a.records] == [(r["name"], r["tax_id"]) for r in b.records]
    assert synth.generate(200, seed=6).records != a.records


def test_each_system_keeps_its_habits(small_world):
    by = Counter()
    for r in small_world.records:
        by[r["system"], "valid" if text.valid_tax_id(r["tax_id"]) else "no", "named" if r["name"] else "nameless"] += 1
        a, b = synth.WINDOWS[r["system"]]
        assert all(a <= p[0] <= b for p in r["purchases"])
        assert r["purchases"]
    assert by["interim", "valid", "named"] == by["interim", "valid", "nameless"] == 0   # no tax id in interim
    assert by["legacy", "no", "nameless"] == by["odoo", "no", "nameless"] == 0           # always a name there
    legacy = [r for r in small_world.records if r["system"] == "legacy"]
    assert all(r["name"] == r["name"].upper() and r["name"].isascii() for r in legacy)
    assert sum(bool(text.valid_tax_id(r["tax_id"])) for r in legacy) / len(legacy) > 0.9


def test_customers_span_systems(small_world):
    per = Counter(r["true_id"] for r in small_world.records)
    assert sum(1 for n in per.values() if n > 1) > 0.2 * len(per)
