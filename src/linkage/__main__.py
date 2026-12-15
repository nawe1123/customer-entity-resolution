"""python -m linkage [--out results] [--quick]"""
import argparse

from .experiments import run

ap = argparse.ArgumentParser(description="Customer entity resolution across three ERPs: rules vs models.")
ap.add_argument("--out", default="results")
ap.add_argument("--quick", action="store_true", help="small worlds, for CI")
a = ap.parse_args()
if a.quick:
    run(a.out, customers=600, test_seeds=(3,), budgets=(0, 25, 50))
else:
    run(a.out, budgets=(0, 25, 50, 100, 200, 400, 800))
