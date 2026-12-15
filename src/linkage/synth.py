"""A synthetic world: customers of a building-materials distributor across three ERPs.

The shape follows a real migration: twelve years in a legacy ERP, eighteen months in
an interim one, then Odoo. Every customer is invented. What is copied from reality is
the *kind* of mess each system leaves:

- legacy: upper case, persons stored surname-first, names cut at 30 characters,
  almost every record with a tax id, and a few customers keyed twice because the
  company ran two databases.
- interim: the export kept a customer code and, for about half the codes, a name.
  No tax id at all.
- odoo: free text with accents, a tax id on most companies and under half the
  persons, and some duplicated partners.

On top of that: typos, legal forms written five ways, homonyms (two people with the
same name), and a handful of records carrying another customer's tax id.
"""

import unicodedata
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .text import make_tax_id

SYSTEMS = ("legacy", "interim", "odoo")
WINDOWS = {
    "legacy": (date(2013, 1, 1).toordinal(), date(2024, 12, 31).toordinal()),
    "interim": (date(2025, 1, 1).toordinal(), date(2026, 6, 30).toordinal()),
    "odoo": (date(2026, 7, 1).toordinal(), date(2026, 11, 30).toordinal()),
}
FAMILIES = ("sheet", "tube", "rebar", "profile", "mesh", "fasteners", "insulation", "flashing")

FIRST = ["Juan", "Carlos", "José", "Luis", "Jorge", "Miguel", "Daniel", "Roberto", "Ricardo", "Sergio",
         "Pablo", "Diego", "Martín", "Gustavo", "Marcelo", "Alejandro", "Fernando", "Héctor", "Raúl", "Oscar",
         "Eduardo", "Walter", "Rubén", "Hugo", "Mario", "Néstor", "Claudio", "Ramón", "Ángel", "Cristian",
         "Leandro", "Matías", "Nicolás", "Facundo", "Gastón", "Hernán", "Mauricio", "Ariel", "Fabián", "Rodrigo",
         "María", "Ana", "Laura", "Silvia", "Graciela", "Patricia", "Mónica", "Claudia", "Verónica", "Andrea",
         "Gabriela", "Marcela", "Lucía", "Carolina", "Valeria", "Romina", "Natalia", "Florencia", "Soledad",
         "Beatriz", "Noemí", "Liliana", "Susana", "Norma", "Alicia", "Cecilia", "Paula", "Julieta", "Daniela"]
LAST = ["González", "Rodríguez", "Gómez", "Fernández", "López", "Díaz", "Martínez", "Pérez", "García", "Sánchez",
        "Romero", "Sosa", "Álvarez", "Torres", "Ruiz", "Ramírez", "Flores", "Acosta", "Benítez", "Medina",
        "Suárez", "Herrera", "Aguirre", "Pereyra", "Gutiérrez", "Giménez", "Molina", "Silva", "Castro", "Rojas",
        "Ortiz", "Núñez", "Luna", "Juárez", "Cabrera", "Ríos", "Ferreyra", "Godoy", "Morales", "Domínguez",
        "Moreno", "Peralta", "Vega", "Carrizo", "Quiroga", "Castillo", "Ledesma", "Muñoz", "Ojeda", "Ponce",
        "Vera", "Vázquez", "Villalba", "Cardozo", "Navarro", "Ramos", "Arias", "Coronel", "Córdoba", "Figueroa",
        "Correa", "Cáceres", "Vargas", "Maldonado", "Mendoza", "Farías", "Paz", "Miranda", "Roldán", "Méndez",
        "Lucero", "Cruz", "Hernández", "Agüero", "Páez", "Blanco", "Mansilla", "Ibáñez", "Bustos", "Ayala",
        "Bianchi", "Rossi", "Ferrari", "Russo", "Colombo", "Ricci", "Marino", "Greco", "Bruno", "Gallo",
        "Conti", "De Luca", "Costa", "Giordano", "Mancini", "Rizzo", "Lombardi", "Moretti", "Barbieri", "Fontana",
        "Santoro", "Mariani", "Rinaldi", "Caruso", "Ferrara", "Galli", "Martini", "Leone", "Longo", "Gentile",
        "Acuña", "Albornoz", "Almada", "Alonso", "Amaya", "Andrada", "Arce", "Argañaraz", "Avalos", "Barrios",
        "Bazán", "Bravo", "Brizuela", "Bustamante", "Calvo", "Campos", "Cano", "Carabajal", "Carrasco", "Castaño",
        "Cejas", "Chávez", "Cisneros", "Contreras", "Cordero", "Cuello", "Delgado", "Escobar", "Espinoza",
        "Esquivel", "Fernández Paz", "Frías", "Funes", "Gaitán", "Galarza", "Gallardo", "Garay", "Gauna", "Gil",
        "Guerrero", "Guzmán", "Heredia", "Ibarra", "Iglesias", "Jara", "Lagos", "Lezcano", "Lima", "Lobo",
        "Lozano", "Maidana", "Mansur", "Márquez", "Medrano", "Mercado", "Monzón", "Montenegro", "Montes", "Mora",
        "Moyano", "Nieva", "Novello", "Olmedo", "Orellana", "Ortega", "Pacheco", "Palacios", "Palavecino",
        "Pedernera", "Peña", "Pizarro", "Prieto", "Quintana", "Quiroga Paz", "Rearte", "Reynoso", "Rivero",
        "Robledo", "Rodas", "Salas", "Salazar", "Salinas", "Sandoval", "Santillán", "Segovia", "Serrano", "Soria",
        "Sotelo", "Tapia", "Toledo", "Trejo", "Valdez", "Valenzuela", "Varela", "Velázquez", "Vidal", "Videla",
        "Villarreal", "Zalazar", "Zárate", "Zapata", "Zurita", "Aranda", "Bernal", "Cuevas", "Duarte", "Echeverría",
        "Fuentes", "Galván", "Leiva", "Mena", "Nuñez Vera", "Olivera", "Paredes", "Riquelme", "Saavedra", "Soto",
        "Battaglia", "Bertolini", "Bonetti", "Cattaneo", "Castelli", "D'Angelo", "Esposito", "Fabbri", "Ferraro",
        "Galletti", "Grasso", "Lombardo", "Mazza", "Messina", "Monti", "Orlando", "Palumbo", "Pellegrini",
        "Piras", "Sala", "Sartori", "Testa", "Villa", "Vitale", "Zanetti", "Bianco", "Cirillo", "Coppola"]
ACTIVITY = ["Metalúrgica", "Construcciones", "Herrería", "Corralón", "Estructuras", "Galpones", "Montajes",
            "Ingeniería", "Distribuidora", "Carpintería Metálica", "Cerramientos", "Obras", "Aceros",
            "Desarrollos", "Servicios Industriales"]
PLACE = ["del Valle", "del Sur", "Norte", "del Litoral", "Centro", "del Oeste", "Las Lomas", "del Plata",
         "San Jorge", "La Ribera", "Los Robles", "El Ceibo"]
FORMS = {
    "SRL": ["S.R.L.", "SRL", "S R L", "S. R. L.", "S.R.L"],
    "SA": ["S.A.", "SA", "S A", "S. A.", "Sociedad Anónima"],
    "SAS": ["S.A.S.", "SAS", "S A S"],
    "SH": ["S.H.", "SH", "Sociedad de Hecho"],
}


@dataclass
class Customer:
    true_id: int
    kind: str                       # "person" or "company"
    parts: dict                     # person: first, second, last, last2 · company: words, form
    tax_id: str
    purchases: list = field(default_factory=list)   # (ordinal day, usd, family index)


@dataclass
class World:
    customers: list
    records: list                   # dicts: rid, system, key, name, tax_id, purchases, true_id
    seed: int

    def truth(self):
        return {r["rid"]: r["true_id"] for r in self.records}


class _Gen:
    def __init__(self, seed, typo_rate=0.05):
        self.rng = np.random.default_rng(seed)
        self.typo_rate = typo_rate
        self._used_bodies = set()
        self._company_names = set()

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def chance(self, p):
        return bool(self.rng.random() < p)

    # -- identities

    def tax_id(self, kind, female=False):
        while True:
            if kind == "company":
                prefix, body = self.pick(["30", "30", "30", "33"]), int(self.rng.integers(50_000_000, 72_000_000))
            else:
                prefix = "27" if female else self.pick(["20", "20", "20", "23"])
                body = int(self.rng.integers(10_000_000, 45_000_000))
            t = make_tax_id(prefix, body)
            if t and body not in self._used_bodies:
                self._used_bodies.add(body)
                return t

    def customer(self, i):
        if self.chance(0.35):
            while True:   # the registry does not accept two companies with the same name
                style = int(self.rng.integers(4))
                a, b = self.pick(LAST), self.pick(LAST)
                words = [[self.pick(ACTIVITY), a], [a, "Hnos"], [self.pick(ACTIVITY), self.pick(PLACE)],
                         [a, "y", b]][style]
                if tuple(words) not in self._company_names:
                    self._company_names.add(tuple(words))
                    break
            form = self.pick(["SRL", "SRL", "SRL", "SA", "SA", "SAS", "SH"])
            return Customer(i, "company", {"words": words, "form": form}, self.tax_id("company"))
        first = self.pick(FIRST)
        female = FIRST.index(first) >= 40
        pool = FIRST[40:] if female else FIRST[:40]
        second = self.pick(pool) if self.chance(0.4) else ""
        last = self.pick(LAST)
        last2 = self.pick(LAST) if self.chance(0.2) else ""
        return Customer(i, "person", {"first": first, "second": second, "last": last, "last2": last2},
                        self.tax_id("person", female))

    def buying(self, c):
        """When and what a customer buys. Ticket size, rhythm and product mix belong to the
        customer, not to the system: that is what makes behaviour a signal across eras."""
        lo, hi = date(2009, 1, 1).toordinal(), date(2026, 11, 1).toordinal()
        start = int(self.rng.integers(lo, hi))
        end = start + int(self.rng.exponential(6 * 365))
        rate = float(np.clip(self.rng.lognormal(np.log(0.35), 0.9), 0.02, 6.0)) / 30   # purchases a day
        ticket = float(self.rng.lognormal(np.log(900), 1.0))
        mix = self.rng.dirichlet([0.4] * len(FAMILIES))
        a, b = max(start, WINDOWS["legacy"][0]), min(end, WINDOWS["odoo"][1])
        day = a
        while True:
            day += int(self.rng.exponential(1 / rate)) + 1
            if day > b:
                break
            usd = round(ticket * float(self.rng.lognormal(0, 0.45)), 2)
            c.purchases.append((day, usd, int(self.rng.choice(len(FAMILIES), p=mix))))

    # -- spellings

    def typo(self, s):
        words = s.split(" ")
        idx = [i for i, w in enumerate(words) if len(w) >= 4]
        if not idx:
            return s
        i = self.pick(idx)
        w = words[i]
        j = int(self.rng.integers(1, len(w) - 1))
        op = int(self.rng.integers(3))
        if op == 0:
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:]          # swap
        elif op == 1:
            w = w[:j] + w[j] + w[j:]                          # double
        else:
            w = w[:j] + w[j + 1:]                             # drop
        words[i] = w
        return " ".join(words)

    def spell(self, c, system):
        p = c.parts
        if c.kind == "company":
            form = "" if self.chance(0.1) else self.pick(FORMS[p["form"]])
            words = list(p["words"])
            if words[-1] == "Hnos" and self.chance(0.3):
                words[-1] = "Hermanos"
            name = " ".join(words + ([form] if form else []))
        else:
            first = [p["first"]]
            if p["second"]:
                r = self.rng.random()
                first += [] if r < 0.3 else [p["second"][0] + "."] if r < 0.45 else [p["second"]]
            last = [p["last"]] + ([p["last2"]] if p["last2"] and self.chance(0.6) else [])
            surname_first = self.chance(0.75 if system == "legacy" else 0.25)
            name = " ".join(last + first if surname_first else first + last)
        if self.chance(self.typo_rate):
            name = self.typo(name)
        if system == "legacy":
            plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
            name = plain.upper()[:30].strip()
        elif system == "interim" or self.chance(0.3):
            name = name.upper()
        return name

    def broken_tax_id(self, t):
        d = list(t)
        i = int(self.rng.integers(2, 10))
        d[i] = str((int(d[i]) + int(self.rng.integers(1, 10))) % 10)
        return "".join(d)


def generate(n_customers=2500, seed=0, typo_rate=0.05):
    g = _Gen(seed, typo_rate)
    customers = []
    for i in range(n_customers):
        c = g.customer(i)
        g.buying(c)
        if c.purchases:
            customers.append(c)
    all_ids = [c.tax_id for c in customers]

    records, keys = [], {s: 0 for s in SYSTEMS}

    def add(c, system, purchases, name, tax_id, base=""):
        keys[system] += 1
        prefix = {"legacy": "L" + (base or "1"), "interim": "I", "odoo": "O"}[system]
        records.append({"rid": len(records), "system": system, "key": f"{prefix}:{keys[system]:05d}",
                        "name": name, "tax_id": tax_id, "purchases": purchases, "true_id": c.true_id})

    def tax_for(c, system):
        if system == "interim":
            return None
        if system == "legacy":
            r = g.rng.random()
            if r < 0.025:
                return None
            if r < 0.05:
                return g.broken_tax_id(c.tax_id)
            if r < 0.053:
                return g.pick(all_ids)                         # someone else's
            return c.tax_id
        has = g.chance(0.85 if c.kind == "company" else 0.45)
        if not has:
            return None
        r = g.rng.random()
        if r < 0.015:
            return g.broken_tax_id(c.tax_id)
        if r < 0.018:
            return g.pick(all_ids)
        return c.tax_id

    for c in customers:
        for system in SYSTEMS:
            a, b = WINDOWS[system]
            ps = [p for p in c.purchases if a <= p[0] <= b]
            if not ps:
                continue
            if system == "interim":
                name = g.spell(c, system) if g.chance(0.45) else None
                add(c, system, ps, name, None)
                continue
            # Same customer under two keys: two legacy databases, or a duplicated Odoo partner.
            split = len(ps) >= 2 and g.chance(0.04 if system == "legacy" else 0.03)
            if split:
                cut = int(g.rng.integers(1, len(ps)))
                tax = tax_for(c, system)
                add(c, system, ps[:cut], g.spell(c, system), tax, base="1")
                add(c, system, ps[cut:], g.spell(c, system), tax if g.chance(0.8) else tax_for(c, system),
                    base="2")
            else:
                add(c, system, ps, g.spell(c, system), tax_for(c, system), base="1")
    return World(customers, records, seed)
