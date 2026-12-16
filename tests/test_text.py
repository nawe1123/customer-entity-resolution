from linkage import text


def test_tax_id_check_digit():
    t = text.make_tax_id("20", 12345678)
    assert t is None or text.valid_tax_id(t) == t
    good = next(text.make_tax_id("30", b) for b in range(50_000_000, 50_000_100) if text.make_tax_id("30", b))
    assert text.valid_tax_id(good) == good
    assert text.valid_tax_id(good[:-1] + str((int(good[-1]) + 1) % 10)) is None
    assert text.valid_tax_id("30-" + good[2:10] + "-" + good[10]) == good
    assert text.valid_tax_id("11111111111") is None
    assert text.valid_tax_id(None) is None


def test_legal_forms_are_ignored_when_comparing():
    assert text.norm("Metalúrgica Ríos S.R.L.") == text.norm("METALURGICA RIOS SRL") == "METALURGICA RIOS"
    assert text.is_company("Obras del Sur S. A.") and not text.is_company("Pérez Juan")
    assert text.legal_form("Arias y Ferrari S R L") == "SRL"


def test_compatible_names():
    assert text.compatible("PEREZ JUAN CARLOS", "Juan C. Pérez")
    assert text.compatible("GOMEZ HNOS SRL", "Gómez Hnos")
    assert not text.compatible("LUNA SILVIA", "SILVIO LUNA")
    assert not text.compatible("", "JUAN")


def test_legal_types():
    assert text.canonical_form("EL CRUCE S.A.") == "SA" != text.canonical_form("EL CRUCE S.R.L.")
    assert text.canonical_form("AVANZAR S.A. (Ex AVANZAR S.R.L.)") == "SA"
    assert text.canonical_form("Coop. Sur Soc. Coop. Ltda.") == text.canonical_form("COOP SUR S.C.L.") == "COOP"
    assert text.canonical_form("Deheza SAICFEI") == "SA"
    assert text.canonical_form("Pérez Juan") == ""
    assert text.norm("AUTOSUR RÍO GRANDE S.A. (APIES 1887)") == "AUTOSUR RIO GRANDE"
