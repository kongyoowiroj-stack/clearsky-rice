# ClearSky-Rice

BD532 Term Project — restoring cloud/cloud-shadow-affected Sentinel-2 imagery over Thai rice paddies,
using Sentinel-1 SAR as an auxiliary input. Built on the PAWICH-Geo physics-based shadow model
(cloud-shadow restoration research), extended into a deployable ML service.

## Components

| Path | What it is |
|---|---|
| `clearsky/` | Core Python package: `data.py` (chip loading, splits), `models.py` (DirectNet / GeoNet / GeoHybrid / GeoSAR / GeoPrior architectures), `train.py` (training loop + MLflow logging), `evaluate.py` (metrics, model/config comparison), `fairness.py` (fairness reports by land type/region), `explain.py` (Integrated Gradients / GradientSHAP explainability), `confidence.py` (per-pixel confidence maps), `baseline.py` (non-ML ratio baseline), `stats.py` (paired significance tests) |
| `api/` | FastAPI REST service (`main.py`) serving the deployed checkpoint |
| `tools/` | Operational scripts: `gee_download.py` (pull chips from Google Earth Engine), `batch_restore.py` (batch inference), `drift_report.py` (data-drift check vs. training distribution), `feedback_review.py` (review queue for flagged predictions), `report_numbers.py` / `fill_report.py` (auto-fill the Word report template from results) |
| `postman/` | `ClearSky-Rice.postman_collection.json` — interface test suite (run via `newman`) |
| `tests/` | pytest unit test suite |
| `notebooks/` | Colab notebooks: `BD532_ClearSky_Rice.ipynb` (Round 1: sections 3-4 pipeline — train/evaluate/fairness/explain/deploy), `BD532_Round2_Complete.ipynb` (Round 2+3: more training data, label-quality weighting, v5 `geo_prior_q` model, noise-floor/excess-error evaluation framework, pre-registered experiment plan, confidence-rule refinement) |
| `docs/` | Supporting documentation |
| `samples/` | A few example `.npz` chips (see Data section) for trying the API without downloading the full dataset |
| `results/`, `results_r2/` | Saved metrics, fairness reports, explainability figures and test summaries from Round 1 / Round 2-3 (figures and small CSV/JSON only — raw per-chip prediction arrays are not included) |

## Setup

```bash
git clone https://github.com/<kongyoowiroj-stack>/clearsky-rice.git
cd clearsky-rice
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Training used 438/69/50 train/val/test chips across 20+ regions in Thailand, downloaded from
Google Earth Engine (`S2_SR_HARMONIZED`, `S2_CLOUD_PROBABILITY`, `S1_GRD`, `ESA WorldCover v200`).

- **Sample data**: 3 example chips are included under `samples/` (`sample_sar_dark.npz`,
  `sample_light_shadow.npz`, `sample_nosar.npz`) — enough to try the API and run `tools/batch_restore.py`
  without the full dataset.
- **Full dataset**: not included in this repo (chips are large binary `.npz` files). To regenerate:
  1. Get a Google Earth Engine account/project (https://earthengine.google.com/).
  2. Run `tools/gee_download.py` with a manifest of region/date pairs (see `data/manifest.csv` for the
     exact regions and dates used in this project) — it downloads and caches chips into `data/chips/`.
  3. `data/splits.json` and `data/meta.json` (included in this repo) define the exact train/val/test
     split and region assignments used for all reported results, so a re-download reproduces the same
     experiment setup.

## Running

- **Train / evaluate / reproduce Round 1 results**: open `notebooks/BD532_ClearSky_Rice.ipynb` in
  Google Colab (requires the `data/` folder — see Data above), run cells top to bottom.
- **Round 2-3 (v5 model, noise-floor framework, confidence-rule refinement)**: open
  `notebooks/BD532_Round2_Complete.ipynb`, run cells in order (training requires a GPU runtime and may
  need to be re-run across sessions until it prints `ALL DONE`).
- **Run the API locally**:
  ```bash
  export CLEARSKY_MODEL=runs_r2/<selected_run>/best.pt   # path to a trained checkpoint
  uvicorn api.main:app --host 0.0.0.0 --port 8000
  ```
- **Run interface tests** (requires Node.js + newman: `npm install -g newman`):
  ```bash
  newman run postman/ClearSky-Rice.postman_collection.json --working-dir .
  ```
- **Run unit tests**:
  ```bash
  pytest
  ```

## Using the Application

This section is for anyone who clones the repo and wants to run the restoration
model themselves — a classmate, the instructor grading this project, or anyone
reproducing the results.

### ⚠️ Before you start: download the model checkpoint separately

Model weights (`runs/`, `runs_r2/`) are excluded from this repo via `.gitignore`
because they're large binary files. The trained checkpoint is distributed as a
**GitHub Release** (or a Google Drive link if it exceeds GitHub's 2GB limit) —
see the link below.

**Checkpoint download:** https://github.com/kongyoowiroj-stack/clearsky-rice/releases/tag/v1.0-model

### Step 1 — Prerequisites

- **Python 3.10+** — download from [python.org](https://python.org) if you don't have it
- **Git** — download from [git-scm.com](https://git-scm.com) if you don't have it
- **(Optional, for running the Postman test suite) Node.js** — from [nodejs.org](https://nodejs.org)

### Step 2 — Clone the repository

```bash
git clone https://github.com/<kongyoowiroj-stack>/clearsky-rice.git
cd clearsky-rice
```

### Step 3 — Create a virtual environment and install dependencies

```bash
python -m venv venv
```

Activate it:
- Mac/Linux: `source venv/bin/activate`
- Windows: `venv\Scripts\activate`

```bash
pip install -r requirements.txt
```

### Step 4 — Download the model checkpoint

1. Open the checkpoint link above.
2. Download `best.pt`.
3. Place it at `clearsky-rice/checkpoints/best.pt`.

### Step 5 — Run the API server

**Mac/Linux:**
```bash
export CLEARSKY_MODEL=checkpoints/best.pt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Windows (PowerShell):**
```powershell
$env:CLEARSKY_MODEL="checkpoints/best.pt"
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Wait for `Application startup complete`. Keep this terminal open while using the app.

### Step 6 — Verify the server is running

Go to `http://localhost:8000/health` — look for `"model_loaded": true`.

### Step 7 — Use the application

**Option 1 — Web app:** open `http://localhost:8000/`, upload a sample from `samples/`, click "Restore".

**Option 2 — Postman:** import `postman/ClearSky-Rice.postman_collection.json`, select a request, click "Send".

**Option 3 — newman (automated):**
```bash
npm install -g newman
newman run postman/ClearSky-Rice.postman_collection.json --working-dir .
```

### Step 8 — Shut down

`Ctrl+C` to stop the server, then `deactivate` to exit the virtual environment.

## Report & Presentation

See the full project report and slide deck (submitted separately per course requirements) for the
complete methodology, fairness analysis, explainability cases, and evaluation results.
