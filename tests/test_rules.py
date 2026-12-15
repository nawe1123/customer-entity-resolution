from linkage import metrics, rules, text


def rec(rid, system, name, tax=None, true_id=None):
    return {"rid": rid, "system": system, "key": str(rid), "name": name, "tax_id": tax,
            "purchases": [(738000, 100.0, 0)], "true_id": true_id if true_id is not None else rid}


T1 = next(t for t in (text.make_tax_id("20", b) for b in range(20_000_000, 20_000_050)) if t)
T2 = next(t for t in (text.make_tax_id("27", b) for b in range(30_000_000, 30_000_050)) if t)


def test_merges_same_tax_id_and_compatible_names():
    r = rules.resolve([rec(0, "legacy", "PEREZ JUAN", T1), rec(1, "odoo", "Juan Pérez", T1)])
    assert r.labels[0] == r.labels[1] and r.method[1] == "tax_id"


def test_same_tax_id_different_name_goes_to_review_not_merged():
    r = rules.resolve([rec(0, "legacy", "LUNA SILVIA", T1), rec(1, "odoo", "Silvio Luna", T1)])
    assert r.labels[0] != r.labels[1]
    assert (0, 1) in r.queue


def test_person_with_same_name_is_never_merged_by_name():
    r = rules.resolve([rec(0, "legacy", "GOMEZ ANA", T1), rec(1, "interim", "GOMEZ ANA")])
    assert r.labels[0] != r.labels[1] and (0, 1) in r.queue


def test_unique_company_name_is_merged():
    r = rules.resolve([rec(0, "legacy", "OBRAS DEL SUR SRL", T1), rec(1, "interim", "OBRAS DEL SUR S.R.L.")])
    assert r.labels[0] == r.labels[1] and r.method[1] == "company_name"


def test_human_decisions_win():
    recs = [rec(0, "legacy", "PEREZ JUAN", T1), rec(1, "odoo", "Juan Pérez", T1), rec(2, "odoo", "J Perez", T2)]
    r = rules.resolve(recs, decisions=[(0, 1, "different"), (0, 2, "same")])
    assert r.labels[0] != r.labels[1] and r.labels[0] == r.labels[2]


def test_rules_are_precise_on_a_world(small_world):
    r = rules.resolve(small_world.records)
    ev = metrics.evaluate(r.labels, small_world.truth())
    assert ev["precision"] > 0.95
    assert ev["recall"] < 0.5   # and they leave most links undone: the point of the project
