# Customer entity resolution across three ERPs

**Who is the same customer, when a company has run three systems in fourteen years and none of
them agree on how to write a name? Rules that never merge on a doubt, a model that has to beat
them without merging wrong, and an honest look at what is left when there are almost no labels.**

> Built from a problem I solved in production at a distributor: twelve years of a legacy ERP,
> eighteen months of an interim one, then Odoo, and one purchase history to rebuild. Published
> with **synthetic data only**: every customer, name and tax id here is generated from a seed.
> The rule baseline is the logic I run there; the models, the experiments and the data generator
> are this repo.

![Wrong merges against recall: rules vs model](docs/precision_recall.png)

## The problem

| System | Years | What it leaves behind |
|-|-|-|
| legacy | 2013–2024 | Upper case, no accents, persons stored surname-first, names cut at 30 characters. Almost every record has a tax id; a few customers exist twice because the company ran two databases. |
| interim | 2025–mid 2026 | A customer code and, for about half the codes, a name. **No tax id at all.** |
| odoo | mid 2026 → | Free text with accents. A tax id on most companies and under half the persons. Some duplicated partners. |

Across all three: typos, legal forms written five ways (`S.R.L.`, `SRL`, `S R L`…), two people
with the same name, and a few records carrying **another customer's** tax id.

The business constraint shapes everything: **a customer split in two is fixed later; two
customers merged by mistake corrupt every report built on top, and nobody notices.** So the
metric that matters is not F1. It is *how many true links you make while wrong merges stay at
zero*, and how much work you leave for the person reviewing the rest.

## What is compared

1. **Rules** (`src/linkage/rules.py`) — the production baseline. Merge only on the same *valid*
   tax id (check digit verified) **and** compatible names, or on an interim name equal to exactly
   one *company* elsewhere. Everything else that looks related goes to a review queue.
2. **A pair classifier** (`src/linkage/pairs.py`, `model.py`) on candidate pairs from blocking
   (shared tax id, or shared first/last name token). Three groups of features:
   - *identity*: equal / conflicting / missing tax ids, legal form, person vs company;
   - *name*: Jaro-Winkler, token-sort and token-set similarity, the rules' compatibility test, and
     **how rare the shared words are** (two `GONZALEZ JUAN` are weaker evidence than two `VILLALBA NOEMI`);
   - *behaviour*: the gap between the last purchase in one system and the first in the next, ticket
     size, purchase rate and product mix.
3. **A three-way policy** instead of a 0.5 cut: merge above a threshold chosen on a validation world
   for **99.5% precision**, send to review down to 98% recall, leave the rest apart. Clustering adds
   a **cannot-link** guard, so `A≈B` and `B≈C` never glue `A` to `C` when the model is sure `A≠C`.

Models train on one generated world, thresholds are set on a second, and every number below is
measured on three more worlds the model never saw.

## Results

Mean over five unseen worlds of 2,500 customers. Full tables, ranges and the threshold sweep
in [`docs/results.md`](docs/results.md).

| | Rules | Model, threshold only | Model, persons need a matching tax id |
|-|-|-|-|
| Wrong merges per world | **0.0** | 3.0 | **0.4** |
| Recall, pairs where both records have a name | 37.6% | 90.0% | 46.3% |
| Customers fully joined | 118 | 353 | 151 |
| Review queue | 291 pairs, 91% true | 114 pairs, 67% true | 592 pairs, 93% true |

**1. The threshold alone does not buy zero wrong merges.** Picking the merge threshold on a
validation world for 99.5% pairwise precision gives 90% recall, but three wrong merges per world,
and pushing the threshold up only trades them for recall (the grey curve above). Reading every
remaining error showed one pattern: two people with the same name, one of them without a tax id.
Neither the name nor the buying behaviour separates them, so no threshold will.

**2. A segment rule does what the threshold can't.** Persons whose tax ids do not match are never
merged automatically; one customer never ends up with two valid tax ids. That brings wrong merges
to 0–1 per world while still joining 23% more pairs than the rules. The pairs it holds back are
not lost: they go to a review queue that is 93% true matches, so each answer a person gives is
almost always a merge.

Under this policy the ablations barely move: without the behaviour features, or without word
rarity, recall stays within a point. What those features add is on the person pairs the policy
holds back anyway; they matter for ranking the queue, not for what merges on its own.

**3. Labels: start from the rules, then ask about the doubtful pairs.** The production review
queue had no answers yet, so the model cannot assume labelled data. Labels derived from the rules
alone (merged → same, conflicting tax ids or very different names → different, everything else
unlabelled) reach 37% recall at 99.5% precision. With a simulated reviewer answering the pairs the
model is least sure about, **100 answers reach 73%, 200 reach 83%**, against 48% and 57% for the
same number of random pairs; all 60,910 labels give 88%.

![Recall by number of human answers](docs/label_budget.png)

**4. Behaviour alone can suggest, not decide.** For interim codes that carry no name, a model on
purchase timing, ticket size and product mix puts the right customer first in 23% of cases and in
the top 5 in 40%, out of about 1,500 candidates. Useful to rank suggestions for a reviewer; far
from enough to merge anything.

### What this does not show

- The data is synthetic. The noise rates were set to look like a real migration, but a model
  trained here is not a model for any real company; the method and the policy are what transfer.
- The review is simulated: the "person" always answers right and never gets tired.
- Recall is measured over pairs where both records have a name. Interim codes without a name can
  only be joined by a person, with the suggestions from point 4.

## Run it

```bash
pip install -e ".[dev]"
python -m linkage --out results     # ~5 minutes: all experiments, report and charts
python -m linkage --quick           # small worlds, under a minute
pytest -q
```

`docs/results.md` is the full report of the run shown here, regenerated by the same command.

## Layout

| File | What it does |
|-|-|
| `src/linkage/synth.py` | The world generator: customers, purchases, and how each system misspells them |
| `src/linkage/text.py` | Name normalisation, legal forms, tax-id check digit, the compatibility test |
| `src/linkage/rules.py` | The rule baseline, its review queue, and union-find with cannot-link |
| `src/linkage/pairs.py` | Blocking and pair features |
| `src/linkage/model.py` | Classifiers, thresholds, the three-way policy and clustering |
| `src/linkage/metrics.py` | Precision, recall, wrong merges, fully joined customers |
| `src/linkage/experiments.py` | The three experiments, the report and the charts |
