"""Master pipeline: regenerates every number, table and figure in results/ and the models in models/.

    python experiments/run_all.py                       # everything (~45-60 min on 1 CPU core)
    python experiments/run_all.py --stages cleaning explain
    FAST=1 python experiments/run_all.py                # smoke test with tiny grids / few epochs
Stages (in dependency order): benchmark -> cleaning -> lomo -> conformal -> explain
"""
import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
STAGES = {"benchmark": "run_benchmark", "cleaning": "ablation_cleaning", "lomo": "run_lomo", "protocols": "run_protocols", "pimlp": "run_pimlp",
          "conformal": "run_conformal", "explain": "run_explain"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=list(STAGES), choices=list(STAGES))
    for s in ap.parse_args().stages:
        print(f"\n================ stage: {s} ================", flush=True)
        importlib.import_module(STAGES[s]).main()
