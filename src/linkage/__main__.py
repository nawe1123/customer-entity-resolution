"""python -m linkage [--out results] [--quick] | --benchmark [--download]"""
import argparse
import sys

from .experiments import run

ap = argparse.ArgumentParser(description="Customer entity resolution across three ERPs: rules vs models.")
ap.add_argument("--out", default="results")
ap.add_argument("--quick", action="store_true", help="small worlds, for CI")
ap.add_argument("--benchmark", action="store_true", help="the public fuel-station benchmark instead of the worlds")
ap.add_argument("--download", action="store_true", help="with --benchmark: fetch the public file first (~9 MB)")
a = ap.parse_args()
if a.benchmark:
    from . import fuel
    if a.download:
        print(f"downloading {fuel.URL}")
        fuel.download()
    if not fuel.DEFAULT_PATH.exists():
        sys.exit(f"{fuel.DEFAULT_PATH} not found: run with --download to fetch it ({fuel.SOURCE}).")
    fuel.run(out=a.out)
elif a.quick:
    run(a.out, customers=600, test_seeds=(3,), budgets=(0, 25, 50))
else:
    run(a.out, budgets=(0, 25, 50, 100, 200, 400, 800))
