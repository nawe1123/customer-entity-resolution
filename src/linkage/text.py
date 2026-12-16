"""Name and tax-id handling shared by the rules, the features and the generator.

Names arrive in three spellings of the same habit: upper case without accents in the
oldest system, free text with accents in the newest, legal forms written any way
("S.R.L.", "SRL", "S R L"). Everything is compared after `norm`.
"""

import re
import unicodedata

LEGAL_FORM = re.compile(
    r"\b(SOC(IEDAD)? COOP(ERATIVA)? (LTDA|LIMITADA)|COOP(ERATIVA)? (LTDA|LIMITADA)|SOC(IEDAD)? (ANONIMA|DE HECHO)"
    r"|S ?A ?I ?C ?(I ?)?F ?(E ?)?I|S ?A ?C ?I ?F ?I?|S ?R ?L|S ?A ?S|S ?C ?L|S ?A|S ?H|S ?C|LTDA|Y CIA|HNOS)\b"
)
FILLER = {"Y", "E", "DE", "DEL", "LA", "EL", "LOS", "LAS"}
# Argentine CUIT: 2-digit type, 8-digit body, mod-11 check digit.
WEIGHTS = (5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
COMPANY_PREFIXES = ("30", "33", "34")


def clean(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().upper()
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", s)).strip()


def norm(s):
    """Upper case, no accents or punctuation, no legal form, nothing in parentheses."""
    s = re.sub(r"\([^)]*\)?", " ", str(s or ""))
    return re.sub(r"\s+", " ", LEGAL_FORM.sub(" ", clean(s))).strip()


def tokens(s):
    return [t for t in norm(s).split() if t not in FILLER]


def is_company(name):
    return bool(LEGAL_FORM.search(clean(name)))


def legal_form(name):
    m = LEGAL_FORM.search(clean(name))
    return m.group(0).replace(" ", "") if m else ""


def canonical_form(name):
    """The legal form as a type of entity: SA, SRL, SAS, SH, COOP or SC ("" when the name has
    none). Spellings collapse ("S.R.L.", "SRL", "S R L"); different types do not. Text in
    parentheses is ignored ("AVANZAR S.A. (Ex AVANZAR S.R.L.)" is an SA)."""
    s = clean(re.sub(r"\([^)]*\)?", " ", str(name or "")))
    for m in LEGAL_FORM.finditer(s):
        f = m.group(0).replace(" ", "")
        if "COOP" in f or f in ("SCL", "LTDA"):
            return "COOP"
        if "ANONIMA" in f or f == "SA" or f.startswith(("SAIC", "SACIF")):
            return "SA"
        if "HECHO" in f or f == "SH":
            return "SH"
        if f in ("SRL", "SAS", "SC"):
            return f
    return ""


def compatible(a, b):
    """Two spellings of the same holder: every word of the shorter name is in the longer
    one, and an initial stands for a word that starts with it."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return False
    short, long_ = sorted((ta, tb), key=len)
    return all(any(t == w or (len(t) == 1 and w.startswith(t)) or (len(w) == 1 and t.startswith(w))
                   for w in long_) for t in short)


def check_digit(first10):
    v = 11 - sum(int(a) * b for a, b in zip(first10, WEIGHTS)) % 11
    return {11: 0, 10: None}.get(v, v)


def valid_tax_id(s):
    """The 11 digits if the check digit is right, else None."""
    d = re.sub(r"\D", "", s or "")
    if len(d) != 11 or len(set(d)) == 1:
        return None
    return d if check_digit(d[:10]) == int(d[10]) else None


def make_tax_id(prefix, body):
    """A valid id for this prefix and 8-digit body, or None when the check digit would be 10."""
    first10 = f"{prefix}{body:08d}"
    c = check_digit(first10)
    return None if c is None else first10 + str(c)
