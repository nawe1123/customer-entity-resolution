"""The benchmark code on a handful of invented stations (the real file is not in the repo)."""
import csv

import numpy as np

from linkage import fuel

HEADER = ["indice_tiempo", "idempresa", "cuit", "empresa", "direccion", "localidad", "provincia", "region",
          "idproducto", "producto", "idtipohorario", "tipohorario", "precio", "fecha_vigencia",
          "idempresabandera", "empresabandera", "latitud", "longitud", "geojson"]
STATIONS = [  # id, tax id, name, locality, brand, lat, lon, price
    (1, "30-11111111-1", "PETROLERA DEL VALLE S.R.L.", "TANDIL", "ALFA", -37.30, -59.13, 1000.0),
    (2, "30-11111111-1", "PETROLERA DEL VALLE SRL", "AZUL", "ALFA", -36.78, -59.86, 1000.0),
    (3, "30-11111111-1", "PETROLERA DEL VALLE S.R.L. (EST. 12)", "TANDIL", "ALFA", -37.31, -59.14, 1000.0),
    (4, "30-22222222-2", "PETROLERA DEL VALLE S.A.", "SALTA", "BETA", -24.78, -65.41, 1200.0),
    (5, "20-33333333-3", "GARCIA JUAN", "TANDIL", "ALFA", -37.32, -59.12, 1000.0),
    (6, "20-44444444-4", "JUAN GARCIA", "SALTA", "BETA", -24.79, -65.40, 1200.0),
    (7, "30-55555555-5", "COOPERATIVA AGRICOLA SUR SOC. COOP. LTDA.", "AZUL", "GAMA", -36.77, -59.85, 990.0),
    (8, "30-55555555-5", "COOPERATIVA AGRICOLA SUR S.C.L.", "AZUL", "GAMA", -36.76, -59.84, 990.0),
]


def write(path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for sid, tax, name, loc, brand, lat, lon, price in STATIONS:
            for band in ("2", "3"):
                w.writerow(["2026-11", sid, tax, name, "Calle 1", loc, "BUENOS AIRES", "PAMPEANA", "19", "Gas Oil",
                            band, "Diurno", price, "2026-11-02 13:23:00", "1", brand, lat, lon, ""])
    return path


def test_load_one_record_per_station_and_hidden_tax_id(tmp_path):
    recs = fuel.load(write(tmp_path / "s.csv"))
    assert len(recs) == len(STATIONS)
    fold = fuel.Fold(recs)
    assert set(fold.ix.tax.values()) == {None}
    assert not any("tax" in c for c in fuel.FEATURES)
    assert fold.X.shape == (len(fold.pairs), len(fuel.FEATURES))


def test_domain_holds_and_rule(tmp_path):
    fold = fuel.Fold(fuel.load(write(tmp_path / "s.csv")))
    rid = {r["name"]: r["rid"] for r in fold.records}
    ix = fold.ix
    assert fuel.never_alone(ix, rid["PETROLERA DEL VALLE S.R.L."], rid["PETROLERA DEL VALLE S.A."])   # SRL vs SA
    assert fuel.never_alone(ix, rid["GARCIA JUAN"], rid["JUAN GARCIA"])                                  # persons
    assert not fuel.never_alone(ix, rid["PETROLERA DEL VALLE S.R.L."], rid["PETROLERA DEL VALLE SRL"])
    labels = fuel.rule_labels(fold)
    assert labels[rid["PETROLERA DEL VALLE S.R.L."]] == labels[rid["PETROLERA DEL VALLE SRL"]]
    assert labels[rid["PETROLERA DEL VALLE S.R.L."]] == labels[rid["PETROLERA DEL VALLE S.R.L. (EST. 12)"]]
    assert labels[rid["PETROLERA DEL VALLE S.R.L."]] != labels[rid["PETROLERA DEL VALLE S.A."]]
    assert labels[rid["GARCIA JUAN"]] != labels[rid["JUAN GARCIA"]]
    assert labels[rid["COOPERATIVA AGRICOLA SUR SOC. COOP. LTDA."]] == labels[rid["COOPERATIVA AGRICOLA SUR S.C.L."]]


def test_cap_keeps_every_spelling(tmp_path):
    recs = fuel.load(write(tmp_path / "s.csv"))
    capped = fuel.cap(recs, n=2)
    owner = [r["name"] for r in capped if r["true_id"] == "30111111111"]
    assert len(owner) == 2 and len(set(owner)) == 2
    assert sorted(r["rid"] for r in capped) == list(range(len(capped)))
    assert np.isfinite(fuel.Fold(capped).X[:, fuel.FEATURES.index("log_km")]).all()
