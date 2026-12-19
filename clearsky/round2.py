"""Round-2 plan in ONE place, used by notebooks/BD532_Round2.ipynb (Cell R4) and tools/train_round2.py
(GPU workstation), so both write and check the same pre-registration."""
import json
import os
import time

EXP, RUNS, RES = "clearsky-rice-r2", "runs_r2", "results_r2"
CONFIGS = [("direct", ""), ("geo_hybrid", ""), ("geo_hybrid", "--quality"), ("geo_sar", "--quality"),
           ("geo_prior", "--quality")]
SEEDS = [42, 7, 2026]
EPOCHS = 80


def run_name(model, extra, seed):
    return f"{model}{'_q' if extra else ''}_s{seed}"


def plan():
    return {"written": time.strftime("%Y-%m-%d %H:%M"), "experiment": EXP,
            "configs": [m + ("_q" if q else "") for m, q in CONFIGS], "seeds": SEEDS, "epochs": EPOCHS,
            "best_epoch": "lowest validation core SAM averaged over land types (macro), per run",
            "selection": "lowest mean over seeds of the macro validation core SAM; far-lit change 0 for every seed; "
                         "within 0.05 deg prefer fewer parameters; deployed checkpoint = seed with the median score",
            "test": "same 50 chips / 4 regions as round 1 (seen once in round 1 - disclosed); used once after selection",
            "secondary": "noise floor and excess error per chip; paired Wilcoxon + Holm and bootstrap CI vs the "
                         "selected config",
            "reason": "round 1: rice worst and NDVI MAE 0.103; date-to-date change on unshadowed pixels explains the "
                      "error (Spearman 0.52-0.59); harmonisation did not help"}


def preregister(res_dir=RES):
    """Write the plan once; afterwards only check that configs, seeds and epochs are unchanged."""
    path = os.path.join(res_dir, "preregistration.json")
    p = plan()
    if os.path.exists(path):
        old = json.load(open(path))
        if (old["configs"], old["seeds"], old["epochs"]) != (p["configs"], p["seeds"], p["epochs"]):
            raise SystemExit("the plan changed after it was registered - do not change CONFIGS/SEEDS/EPOCHS")
        return path, old, False
    os.makedirs(res_dir, exist_ok=True)
    json.dump(p, open(path, "w"), indent=1)
    return path, p, True


def todo(runs_dir=RUNS):
    """Runs still to train, seed by seed (every config with seed 42 first), so a partial run stays comparable."""
    return [(m, q, s) for s in SEEDS for m, q in CONFIGS
            if not os.path.exists(os.path.join(runs_dir, run_name(m, q, s), "history.csv"))]
