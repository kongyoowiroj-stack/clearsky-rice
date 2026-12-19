"""tools/report_numbers.py and tools/fill_report.py: every token of the report template gets a value
from the result files, and figures are inserted only when the image exists."""
import json
import os
import re
import zipfile

import pandas as pd

import fill_report
import report_numbers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "docs", "report_template.docx")
PRELIM = os.path.join(ROOT, "docs", "report_preliminary_template.docx")


def _tokens(docx):
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf-8")
    return set(re.findall(r"\{\{([A-Za-z0-9_\-]+)\}\}", xml)), xml


def _fake_results(d):
    os.makedirs(os.path.join(d, "results"))
    rows = []
    for i, (split, land) in enumerate([("train", "rice"), ("val", "urban"), ("test", "forest")] * 2):
        r = {"file": f"c{i}.npz", "split": split, "region": f"r{i % 3}", "land_type": land, "shadow_frac": 0.1,
             "core_frac": 0.05, "has_sar": i % 2 == 0, "dt_days": 3}
        r.update({"dtype_x": "float16", "H": 512, "W": 512})
        for b in ("B2", "B3", "B4", "B8", "B11", "B12"):
            r[f"{b}_core"], r[f"{b}_core_target"], r[f"{b}_lit"] = 0.05 * (1 + i / 10), 0.1, 0.12
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(d, "results_eda.csv"), index=False)
    runs = ["direct_s42", "geo_s42", "geo_hybrid_s42", "geo_sar_s42", "geo_hybrid_s42_bal-land_type"]
    pd.DataFrame({"run": runs, "version": runs, "n_params": [1000] * 5, "val_core_sam": [5, 6, 4, 4.5, 4.2],
                  "val_ndvi_mae": [0.05] * 5, "far_lit_change": [0.01, 0, 0, 0, 0], "train_min": [10] * 5}) \
        .to_csv(os.path.join(d, "results", "model_comparison.csv"), index=False)
    json.dump({"run": "geo_hybrid_s42", "version": "v3", "val_core_sam": 4.0, "n_params": 1000},
              open(os.path.join(d, "results", "selected_model.json"), "w"))
    pd.DataFrame({"mean_input_core_sam": [10.0], "mean_core_sam": [5.0], "mean_ndvi_mae": [0.07],
                  "mean_core_ergas": [40.0], "mean_core_psnr": [30.0], "far_lit_max_change": [0.0],
                  "confidence_ordering_ok": [True]}, index=["geo_hybrid_s42"]).to_csv(os.path.join(d, "results_test_summary.csv"))
    rep = {"gap_deg": 1.0, "gap_ci95": [0.5, 1.5], "worst_group": "forest", "best_group": "rice", "gain_ratio": 0.8}
    json.dump({"geo_hybrid_s42|land_type": rep, "geo_hybrid_s42_bal-land_type|land_type": dict(rep, gap_deg=0.7)},
              open(os.path.join(d, "results", "fairness.json"), "w"))
    pd.DataFrame({"group": ["optical bands", "shadow field P"], "share": [0.9, 0.1]}) \
        .to_csv(os.path.join(d, "results", "global_group_importance.csv"), index=False)
    json.dump({"physics_share_val": 0.8, "cases": [{"file": f"c{i}.npz", "text": f"case {i}"} for i in range(3)]},
              open(os.path.join(d, "results", "explanations.json"), "w"))
    json.dump({"scenario 1": "ok"}, open(os.path.join(d, "results", "api_scenarios.json"), "w"))
    json.dump({"run": {"stats": {"requests": {"total": 13, "failed": 0}, "assertions": {"total": 27, "failed": 0}},
                       "timings": {"responseAverage": 50}, "executions": []}},
              open(os.path.join(d, "newman_report.json"), "w"))


def test_every_template_token_gets_a_value(tmp_path, monkeypatch):
    _fake_results(str(tmp_path))
    os.makedirs(tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    report_numbers.main(["--data", "data"])
    N = json.load(open(tmp_path / "results" / "report_numbers.json", encoding="utf-8"))
    for tpl in (TEMPLATE, PRELIM):
        toks, _ = _tokens(tpl)
        text_tokens = {t for t in toks if not t.startswith("FIG_")}
        assert not (text_tokens - set(N)), sorted(text_tokens - set(N))
    assert "float16" in N["R1_STATS"] and "0.120" in N["R1_STATS"]
    assert "ใกล้เคียงกันทุกแบนด์" in N["R1_DARK_SPREAD"]
    assert N["R3_v1_FAR"] != "0" and N["R3_v3_FAR"] == "0"
    assert "4.00" in N["R3_SELECTED_TEXT"] and "0.70" in N["R4_MITIGATION"]


def test_fill_report_replaces_tokens_and_marks_missing_figures(tmp_path):
    numbers = tmp_path / "n.json"
    toks, _ = _tokens(TEMPLATE)
    json.dump({t: f"VALUE-{t}" for t in toks if not t.startswith("FIG_")}, open(numbers, "w"))
    out = tmp_path / "filled.docx"
    todo = fill_report.fill(TEMPLATE, str(numbers), str(out), root=str(tmp_path))
    left, xml = _tokens(out)
    assert not left
    assert "VALUE-R1_TEXT" in xml and "ใส่ภาพ" in xml
    assert all(t.startswith("FIG_") for t in (x.split(":")[0] for x in todo))


def test_preliminary_template_has_only_data_tokens():
    toks, xml = _tokens(PRELIM)
    assert toks == {"R1_TEXT", "R1_STATS", "R1_DARK_SPREAD", "FIG_EDA"}
    assert "3.1 Basic Input Data Exploration" in xml and "4.1 UI–Model Interface Design" in xml
    assert "3.2 Model Fairness" not in xml and "4.2 Interface Testing" not in xml
