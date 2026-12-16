# Benchmark on public data: fuel stations and their owners

Source: Secretaría de Energía de la Nación, «Precios en surtidor - Resolución 314/2016», datos.energia.gob.ar, CC BY 4.0. Snapshot of 4,603 stations and 3,116 owners (607 owners with more than one station). The owner's tax id is the ground truth and is hidden from every method.

The 10 owners with more than 10 stations keep 10, one of each spelling of their name first; otherwise the two largest networks (over a hundred stations each, almost all under one name) would be most of the same-owner pairs. 4,237 stations remain.

Owners are split in three folds; each row trains on one, picks thresholds on the next and is measured on the third, rotating. Mean over the three (min–max). Some pairs never merge automatically and go to review whatever the score: two persons (without a tax id homonyms cannot be told apart), a person and a company, and two companies of different legal types (an SA and an SRL are two legal persons).

Blocking keeps 96.9% of the same-owner pairs.

| Method | Precision | Recall | Recall, pairs whose names differ | Wrong merges | Owners fully joined | Review queue | True pairs in queue |
|-|-|-|-|-|-|-|-|
| rules (same name and legal type) | 99.2% (99.0%–99.4%) | 79.8% (75.7%–86.5%) | 0.0% | 4.0 (3–5) | 152.0 (141–163) of 202 | — | — |
| logistic regression | 99.6% (98.8%–100.0%) | 69.7% (51.1%–86.7%) | 2.1% (0.0%–3.2%) | 2.0 (0–5) | 124.3 (70–152) of 202 | 334.3 (207–403) | 193.0 (87–323) |
| gradient boosting | 99.7% (99.3%–100.0%) | 75.6% (64.9%–83.5%) | 7.7% (0.0%–18.5%) | 1.7 (0–4) | 137.3 (95–165) of 202 | 329.0 (198–547) | 147.0 (111–217) |
| ↳ names only | 100.0% | 38.2% (18.7%–55.1%) | 0.0% | 0.0 | 12.7 (5–18) of 202 | 733.7 (625–903) | 444.7 (333–548) |
| ↳ without prices | 99.7% (99.4%–100.0%) | 73.6% (65.2%–78.1%) | 5.6% (0.0%–13.7%) | 1.3 (0–3) | 135.7 (100–162) of 202 | 327.7 (252–429) | 166.0 (129–217) |
| ↳ without place and brand | 99.5% (99.2%–99.8%) | 70.7% (66.8%–75.9%) | 0.0% | 1.3 (1–2) | 113.7 (102–136) of 202 | 579.7 (246–928) | 191.3 (171–207) |
