"""Round-2 training on a local GPU workstation (e.g. RTX 5070 Ti under WSL2) instead of Colab.

    python tools/train_round2.py --smoke      # 1 run, 1 epoch, 16 chips, separate folders: checks the setup (~2 min)
    python tools/train_round2.py              # all 15 runs of the pre-registered plan; safe to run again
    python tools/train_round2.py --status     # what is done; changes nothing

Writes runs_r2/, results_r2/preregistration.json and mlflow.db in the repo folder (start from the mlflow.db copied from
Google Drive, so round-1 and round-2 runs stay in one file). Copy the three back to Drive, then run Cells R1, R6-R12
of notebooks/BD532_Round2.ipynb on Colab (Cell R5 skips every run that already exists)."""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from clearsky import round2 as R2                                                  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    left = R2.todo()
    if a.status:
        total = len(R2.SEEDS) * len(R2.CONFIGS)
        print(f"{total - len(left)}/{total} runs done" + ("" if not left else f"; next: {R2.run_name(*left[0])}"))
        for m, q, s in [(m, q, s) for s in R2.SEEDS for m, q in R2.CONFIGS]:
            h = os.path.join(R2.RUNS, R2.run_name(m, q, s), "history.csv")
            mark = "done" if os.path.exists(h) else "-"
            print(f"  {R2.run_name(m, q, s):22s} {mark}")
        return
    import torch
    if not torch.cuda.is_available() and not os.environ.get("CLEARSKY_ALLOW_CPU"):
        raise SystemExit("PyTorch does not see the GPU: check nvidia-smi and the cu128 PyTorch build")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"GPU {gpu} | PyTorch {torch.__version__} | data {a.data}", flush=True)
    splits = json.load(open(os.path.join(a.data, "splits.json")))
    if not a.smoke and not os.environ.get("CLEARSKY_ALLOW_CPU"):
        assert len(splits["test"]) == 50 and len(splits["val"]) == 69, "val/test chips changed!"
    os.makedirs("logs_r2", exist_ok=True)
    if a.smoke:
        cmd = [sys.executable, "-u", "-m", "clearsky.train", "--data", a.data, "--model", "geo_prior", "--quality",
               "--epochs", "1", "--max-train", "16", "--select", "macro", "--experiment", "smoke",
               "--tracking-uri", "sqlite:///smoke.db", "--out", "runs_smoke", "--cache", "/tmp/clearsky_cache_smoke"]
        print("$", " ".join(cmd), flush=True)
        rc = subprocess.call(cmd)
        print("SMOKE OK - the real run can start" if rc == 0 else "SMOKE FAILED - send the last 30 lines")
        return
    path, plan, new = R2.preregister()
    print(("pre-registration written: " if new else "pre-registration found (unchanged): ") + path, plan["written"])
    json.dump({"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
               "started": time.strftime("%Y-%m-%d %H:%M")}, open(os.path.join(R2.RES, "workstation_run.json"), "w"))
    total = len(R2.SEEDS) * len(R2.CONFIGS)
    print(f"{total - len(left)}/{total} runs done, {len(left)} to go", flush=True)
    for k, (m, q, s) in enumerate(left, 1):
        name = R2.run_name(m, q, s)
        cmd = [sys.executable, "-u", "-m", "clearsky.train", "--data", a.data, "--model", m, "--seed", str(s),
               "--epochs", str(R2.EPOCHS), "--select", "macro", "--experiment", R2.EXP, "--out", R2.RUNS] + q.split()
        t0 = time.time()
        print(f"[{k}/{len(left)}] {name} started {time.strftime('%H:%M')} (log: logs_r2/{name}.log)", flush=True)
        with open(os.path.join("logs_r2", name + ".log"), "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        if rc != 0:
            raise SystemExit(f"{name} failed: see logs_r2/{name}.log (run the same command again after fixing)")
        print(f"[{k}/{len(left)}] {name} finished in {(time.time() - t0) / 60:.0f} min", flush=True)
    print("ALL DONE - copy runs_r2, results_r2 and mlflow.db back to Google Drive (docs/WORKSTATION_TH.md, step 6)")


if __name__ == "__main__":
    main()
