"""Collect every result the report needs (sections 3.1-4.2) into results/report_numbers.json and .md.

Run from the repository root after notebook cells 4-10 (or the equivalent commands in README):

    python tools/report_numbers.py --data data

Reads (missing files are reported, not fatal):
    results_eda.csv                     cell 4   data exploration
    results/model_comparison.csv        cell 6   MLflow comparison (3.3)
    results/selected_model.json         cell 6   chosen version
    results_test_summary.csv            cell 7   test split (3.1)
    results/fairness.json               cell 8   fairness (3.2)
    results/global_group_importance.csv cell 9   explainability (3.4)
    results/explanations.json          cell 9   prediction reasoning (3.5)
    results/api_scenarios.json          cell 10  API checks from Python (4.2)
    newman_report.json                  cell 10  Postman / newman run (4.2)

The keys of report_numbers.json are the {{TOKENS}} of docs/report_template.docx; tools/fill_report.py puts them
into the report. Every sentence is built from these files only: nothing is typed in by hand.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

VERSION = {"direct_s42": "v1", "geo_s42": "v2", "geo_hybrid_s42": "v3", "geo_sar_s42": "v4",
           "geo_hybrid_s42_bal-land_type": "v3-bal"}
LAND_TH = {"rice": "นาข้าว", "cropland": "พื้นที่เกษตร", "urban": "เมือง", "forest": "ป่า", "water": "แหล่งน้ำ",
           "other": "อื่น ๆ"}
SPLIT_TH = {"train": "train", "val": "val", "test": "test"}


def f(v, d=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if np.isnan(v) else f"{v:.{d}f}"


def pct(v, d=0):
    try:
        return f"{100 * float(v):.{d}f}%"
    except (TypeError, ValueError):
        return "n/a"


def load_json(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def section_data(N, missing, data_dir):
    if not os.path.exists("results_eda.csv"):
        missing.append("results_eda.csv (cell 4)")
        return
    eda = pd.read_csv("results_eda.csv")
    meta = load_json(os.path.join(data_dir, "meta.json")) or {}
    n_split = eda["split"].value_counts().to_dict()
    n_land = eda["land_type"].value_counts().to_dict()
    regions = eda.groupby("split")["region"].nunique().to_dict() if "region" in eda else {}
    bands = [c[:-5] for c in eda.columns if c.endswith("_core") and f"{c}_target" in eda.columns]
    dark = {b: float((eda[f"{b}_core"] / eda[f"{b}_core_target"]).median()) for b in bands}
    N["R1_N_CHIPS"] = str(len(eda))
    N["R1_N_REGIONS"] = str(eda["region"].nunique()) if "region" in eda else "n/a"
    N["R1_SPLIT"] = ", ".join(f"{SPLIT_TH.get(s, s)} {n_split.get(s, 0)} chip ({regions.get(s, '?')} พื้นที่)"
                              for s in ("train", "val", "test"))
    N["R1_LAND"] = ", ".join(f"{LAND_TH.get(k, k)} {v}" for k, v in sorted(n_land.items(), key=lambda kv: -kv[1]))
    N["R1_SAR_SHARE"] = pct(eda["has_sar"].mean())
    N["R1_SHADOW_MEDIAN"] = pct(eda["shadow_frac"].median())
    N["R1_CORE_MEDIAN"] = pct(eda["core_frac"].median(), 1)
    N["R1_DARK"] = ", ".join(f"{b} {pct(v)}" for b, v in dark.items())
    dt = eda["dt_days"].dropna().abs() if "dt_days" in eda else pd.Series(dtype=float)
    N["R1_DT"] = f"{f(dt.median(), 0)} วัน สูงสุด {f(dt.max(), 0)} วัน" if len(dt) else "n/a"
    N["R1_SOURCE"] = str(meta.get("source", "n/a"))
    N["R1_TEXT"] = (f"ชุดข้อมูลมี {N['R1_N_CHIPS']} chip จาก {N['R1_N_REGIONS']} พื้นที่: {N['R1_SPLIT']}; "
                    f"แยกตามชนิดพื้นที่ (ESA WorldCover) {N['R1_LAND']}. chip ที่มี Sentinel-1 ภายใน 12 วัน {N['R1_SAR_SHARE']} "
                    f"(|Δt| มัธยฐาน {N['R1_DT']}). สัดส่วนเงาต่อ chip (มัธยฐาน) {N['R1_SHADOW_MEDIAN']} และแกนเงา "
                    f"{N['R1_CORE_MEDIAN']}. ในแกนเงา ค่าสะท้อนเหลือเป็นสัดส่วนของภาพอ้างอิง (มัธยฐาน) {N['R1_DARK']}.")
    # basic statistics (3.1): data type, chip size, reflectance outside the shadow per band
    N["R1_DTYPE"] = ", ".join(sorted(eda["dtype_x"].astype(str).unique())) if "dtype_x" in eda else "n/a"
    sizes = eda[["H", "W"]].drop_duplicates().values.tolist() if {"H", "W"} <= set(eda.columns) else []
    N["R1_SIZE"] = ", ".join(f"{h} × {w}" for h, w in sizes) or "n/a"
    lit = {b: eda[f"{b}_lit"].dropna() for b in bands if f"{b}_lit" in eda}
    N["R1_STATS"] = (f"ข้อมูลภาพเก็บเป็น {N['R1_DTYPE']} ขนาด chip {N['R1_SIZE']} พิกเซล; ค่าสะท้อนนอกเงาเฉลี่ยต่อ chip "
                     "(มัธยฐาน [Q1–Q3] ข้าม chip): "
                     + ", ".join(f"{b} {f(v.median(), 3)} [{f(v.quantile(.25), 3)}–{f(v.quantile(.75), 3)}]"
                                 for b, v in lit.items()) + ".") if lit else ""
    # does the shadow darken every band and every chip by the same factor? (the non-ML baseline of 1.3 needs this)
    ratio = {b: (eda[f"{b}_core"] / eda[f"{b}_core_target"]).replace([np.inf, -np.inf], np.nan).dropna() for b in bands}
    if ratio:
        med = {b: float(v.median()) for b, v in ratio.items()}
        iqr = {b: float(v.quantile(.75) - v.quantile(.25)) for b, v in ratio.items()}
        between_bands = max(med.values()) - min(med.values())
        between_chips = float(np.mean(list(iqr.values())))
        N["R1_DARK_SPREAD"] = (
            f"ความต่างของอัตราส่วนนี้ระหว่างแบนด์ (สูงสุด − ต่ำสุดของมัธยฐาน) {f(between_bands, 2)} "
            f"และความกว้างระหว่างควอร์ไทล์ข้าม chip เฉลี่ย {f(between_chips, 2)}: "
            + ("เงามืดลงไม่เท่ากันระหว่างแบนด์" if between_bands >= 0.1 else "เงามืดลงใกล้เคียงกันทุกแบนด์")
            + (" และต่างกันมากระหว่าง chip" if between_chips >= 0.2 else " และใกล้เคียงกันระหว่าง chip")
            + (" จึงคาดว่าการคูณด้วยอัตราส่วนคงที่ (non-ML baseline ใน 1.3) จะแก้ได้ไม่ครบ ซึ่งจะวัดตรงในรายงานฉบับสมบูรณ์."
               if between_bands >= 0.1 or between_chips >= 0.2 else
               " ทางเลือกที่ไม่ใช้ ML (อัตราส่วนคงที่ใน 1.3) จึงอาจแข่งได้ และต้องวัดเทียบกับโมเดลในรายงานฉบับสมบูรณ์."))
    else:
        N["R1_DARK_SPREAD"] = ""
    # NDVI bias in raw shadow pixels and the make-up of the test split (what the results section must account for)
    extra = []
    if "B8" in dark and "B4" in dark and dark["B8"] < dark["B4"] - 0.02:
        extra.append(f"B8 (NIR) เหลือ {pct(dark['B8'])} ซึ่งน้อยกว่า B4 (แดง) ที่เหลือ {pct(dark['B4'])} ดังนั้น NDVI ที่คำนวณจาก"
                     "พิกเซลเงาโดยตรงจะต่ำกว่าจริง ซึ่งกระทบ REQ-1 โดยตรง และเป็นเหตุผลเชิงข้อมูลว่าต้องแก้เงาก่อนนำภาพไปใช้.")
    extra.append(f"แกนเงาเป็นเพียงส่วนน้อยของ chip (มัธยฐาน {N['R1_CORE_MEDIAN']}) จึงต้องถ่วงน้ำหนัก loss ด้วย P "
                 "และวัดผลในแกนเงาแยกจากค่าเฉลี่ยทั้ง chip.")
    t = eda[eda["split"] == "test"]["land_type"].value_counts() if "split" in eda else pd.Series(dtype=int)
    if len(t) and t.iloc[0] / t.sum() > 0.5:
        extra.append(f"ชุด test เป็น{LAND_TH.get(t.index[0], t.index[0])} {int(t.iloc[0])} จาก {int(t.sum())} chip ("
                     + ", ".join(f"{LAND_TH.get(k, k)} {int(v)}" for k, v in t.iloc[1:].items())
                     + ") ผลจึงต้องรายงานแยกตามชนิดพื้นที่คู่กับค่าเฉลี่ยรวม.")
    if N["R1_DARK_SPREAD"]:
        N["R1_DARK_SPREAD"] += " " + " ".join(extra)


def section_comparison(N, missing):
    p = os.path.join("results", "model_comparison.csv")
    if not os.path.exists(p):
        missing.append(p + " (cell 6)")
        return None
    t = pd.read_csv(p).set_index("run")
    for run, v in VERSION.items():
        if run in t.index:
            r = t.loc[run]
            N[f"R3_{v}_SAM"] = f(r["val_core_sam"], 2)
            N[f"R3_{v}_NDVI"] = f(r["val_ndvi_mae"], 3)
            N[f"R3_{v}_FAR"] = f(r["far_lit_change"], 4) if float(r["far_lit_change"]) > 0 else "0"
            N[f"R3_{v}_PARAMS"] = f"{int(r['n_params']):,}"
            N[f"R3_{v}_MIN"] = f(r.get("train_min", np.nan), 0)
        else:
            for k in ("SAM", "NDVI", "FAR", "PARAMS", "MIN"):
                N[f"R3_{v}_{k}"] = "ไม่ได้ฝึก"
    sel = load_json(os.path.join("results", "selected_model.json"))
    if sel:
        run = sel["run"]
        N["R3_SELECTED_RUN"] = run
        N["R3_SELECTED_TEXT"] = (f"ผลการเลือก: {VERSION.get(run, run)} ({sel.get('version', run)}) val core SAM "
                                 f"{f(sel.get('val_core_sam'), 2)}° จำนวน parameter {int(sel.get('n_params', 0)):,} "
                                 "ตามกฎข้างต้น และเป็นรุ่นที่ใช้ใน 3.1, 3.2, 3.4–3.6 และส่วนที่ 4.")
    else:
        missing.append("results/selected_model.json (cell 6)")
    return t


def section_test(N, missing):
    if not os.path.exists("results_test_summary.csv"):
        missing.append("results_test_summary.csv (cell 7)")
        return
    t = pd.read_csv("results_test_summary.csv", index_col=0)
    run = N.get("R3_SELECTED_RUN", t.index[0])
    if run not in t.index:
        return
    r = t.loc[run]
    lines = []
    for idx, row in t.iterrows():
        lines.append(f"{VERSION.get(idx.replace(' (SAR withheld)', ''), idx)}"
                     f"{' (ไม่ใช้ SAR)' if 'withheld' in idx else ''} {f(row['mean_core_sam'], 2)}°")
    N["R2_TEST_TEXT"] = (f"บนชุด test ซึ่งเป็นพื้นที่ที่โมเดลไม่เคยเห็น รุ่นที่เลือก ({VERSION.get(run, run)}) ลด core SAM "
                         f"จาก {f(r['mean_input_core_sam'], 2)}° (ภาพไม่แก้) เหลือ {f(r['mean_core_sam'], 2)}°, "
                         f"NDVI MAE {f(r['mean_ndvi_mae'], 3)}, ERGAS {f(r['mean_core_ergas'], 1)}, PSNR "
                         f"{f(r['mean_core_psnr'], 1)} dB และพิกเซลไกลเงาเปลี่ยนสูงสุด "
                         f"{'0' if float(r['far_lit_max_change']) == 0 else f(r['far_lit_max_change'], 6)} "
                         f"(REQ-2). ลำดับความเชื่อมั่นถูกต้อง (ระดับต่ำมีความคลาดเคลื่อนสูงกว่าระดับสูง): "
                         f"{'ใช่' if str(r['confidence_ordering_ok']) in ('True', '1', '1.0') else 'ไม่ใช่'}. "
                         f"core SAM ของทุกรุ่นบน test: {', '.join(lines)}.")
    b = load_json(os.path.join("results", "baseline.json"))
    if b:
        better = b["mean_core_sam"] > float(r["mean_core_sam"])
        txt = (f"Non-ML baseline (1.3 ทางเลือก 2: คูณอัตราส่วนคงที่ต่อแบนด์จากพิกเซลสว่างรอบเงา) บนชุด test เดียวกัน: "
               f"core SAM {f(b['mean_core_sam'], 2)}°, NDVI MAE {f(b['mean_ndvi_mae'], 3)} เทียบกับรุ่นที่เลือก "
               f"{f(r['mean_core_sam'], 2)}° และ {f(r['mean_ndvi_mae'], 3)} ")
        txt += ("ดังนั้น ML ให้ผลดีกว่าวิธีที่ไม่ใช้ ML" if better else
                "ดังนั้นบนข้อมูลชุดนี้ วิธีที่ไม่ใช้ ML ยังดีกว่าหรือเท่ากับโมเดล ซึ่งต้องนำไปพิจารณาว่าคุ้มที่จะใช้ ML หรือไม่")
        by = b.get("by_land_type") or {}
        if by:
            txt += "; แยกตามชนิดพื้นที่ (baseline core SAM / NDVI MAE): " + ", ".join(
                f"{LAND_TH.get(k, k)} {f(v['core_sam'], 2)}° / {f(v['ndvi_mae'], 3)}" for k, v in by.items())
        N["R2_BASELINE"] = txt + "."
    else:
        N["R2_BASELINE"] = ""
        missing.append("results/baseline.json (cell 7B)")
    spec = float(r["mean_core_sam"]) <= 5.9 and float(r["mean_ndvi_mae"]) <= 0.08
    N["R2_SPEC1"] = ("ผ่านเกณฑ์ SPEC-1 (core SAM ≤ 5.9° และ NDVI MAE ≤ 0.08)" if spec else
                     "ยังไม่ผ่านเกณฑ์ SPEC-1 (core SAM ≤ 5.9° และ NDVI MAE ≤ 0.08) ซึ่งตั้งจากการศึกษานำร่องที่ฝึก 80 epoch")


def section_fairness(N, missing):
    rep = load_json(os.path.join("results", "fairness.json"))
    if not rep:
        missing.append("results/fairness.json (cell 8)")
        return
    out = []
    for key in sorted(rep):
        run, by = key.split("|")
        r = rep[key]
        by_th = {"land_type": "ชนิดพื้นที่", "has_sar": "การมี SAR", "region": "พื้นที่"}.get(by, by)
        if "gap_deg" not in r:
            out.append(f"{VERSION.get(run, run)} แยกตาม{by_th}: มีไม่ถึง 2 กลุ่มที่มี chip อย่างน้อย 3 ชิ้น จึงยังเทียบไม่ได้")
            continue
        g = {"True": "มี SAR", "False": "ไม่มี SAR"}
        by_th = {"land_type": "ชนิดพื้นที่", "has_sar": "การมี SAR", "region": "พื้นที่"}.get(by, by)
        r = dict(r, worst_group=g.get(r.get("worst_group"), LAND_TH.get(r.get("worst_group"), r.get("worst_group"))),
                 best_group=g.get(r.get("best_group"), LAND_TH.get(r.get("best_group"), r.get("best_group"))))
        out.append(f"{VERSION.get(run, run)} แยกตาม{by_th}: ช่องว่าง {f(r['gap_deg'], 2)}° (95% CI {f(r['gap_ci95'][0], 2)}"
                   f"–{f(r['gap_ci95'][1], 2)}) กลุ่มแย่สุด {r['worst_group']} กลุ่มดีสุด {r['best_group']}"
                   + (f", gain ratio {f(r['gain_ratio'], 2)}" if "gain_ratio" in r else ""))
    N["R4_TEXT"] = "; ".join(out) + "."
    sel = N.get("R3_SELECTED_RUN")
    base = "geo_hybrid_s42" if sel == "geo_hybrid_s42_bal-land_type" else sel     # compare against the unbalanced run
    a, b = rep.get(f"{base}|land_type", {}), rep.get("geo_hybrid_s42_bal-land_type|land_type", {})
    if "gap_deg" in a and "gap_deg" in b:
        better = b["gap_deg"] < a["gap_deg"]
        N["R4_MITIGATION"] = (f"การสุ่มแบบถ่วงกลุ่ม (v3-bal) {'ลด' if better else 'ไม่ได้ลด'}ช่องว่างตามชนิดพื้นที่ จาก "
                              f"{f(a['gap_deg'], 2)}° ({VERSION.get(base, base)}) เป็น {f(b['gap_deg'], 2)}°.")
    else:
        N["R4_MITIGATION"] = ""


def section_explain(N, missing):
    p = os.path.join("results", "global_group_importance.csv")
    cases = load_json(os.path.join("results", "explanations.json"))
    if os.path.exists(p):
        g = pd.read_csv(p).sort_values("share", ascending=False)
        N["R5_TEXT"] = ("สัดส่วน |Integrated Gradients| ต่อ NDVI ในแกนเงา (val): "
                        + ", ".join(f"{r['group']} {pct(r['share'])}" for _, r in g.iterrows()) + ".")
    else:
        missing.append(p + " (cell 9)")
    if cases:
        ps = cases.get("physics_share_val")
        N["R5_PHYSICS"] = (f"ขั้นฟิสิกส์ (S = O / L) ทำให้เกิดการเปลี่ยนแปลง {pct(ps)} ของทั้งหมดในแกนเงา (val) "
                           "ส่วนที่เหลือมาจาก U-Net ที่แก้ภายในเกตเงา." if ps is not None else "")
        for i, c in enumerate(cases.get("cases", [])[:3], 1):
            N[f"R6_CASE{i}"] = (f"กรณีที่ {i} ({c['file']}"
                                + (", ตัด Sentinel-1 ออกเพื่อจำลองรอบที่ไม่มีภาพ SAR" if c.get("sar_withheld") else "")
                                + f"): {c['text']}")
        for i in range(len(cases.get("cases", [])) + 1, 4):
            N[f"R6_CASE{i}"] = f"กรณีที่ {i}: ไม่มี chip ใน test ที่เข้าเงื่อนไข"
    else:
        missing.append("results/explanations.json (cell 9)")


def section_api(N, missing):
    nm = load_json("newman_report.json")
    if nm:
        st, tm = nm["run"]["stats"], nm["run"].get("timings", {})
        req, ast = st["requests"], st["assertions"]
        N["R7_NEWMAN"] = (f"{req['total']} request, {ast['total']} assertion, ล้มเหลว {ast['failed']} assertion, "
                          f"เวลาตอบเฉลี่ย {f(tm.get('responseAverage'), 0)} ms")
        fails = {}
        for ex in nm["run"].get("executions", []):
            for a in ex.get("assertions", []) or []:
                if a.get("error"):
                    fails[ex["item"]["name"]] = fails.get(ex["item"]["name"], 0) + 1
        N["R7_FAILED_ITEMS"] = ", ".join(fails) if fails else "ไม่มี"
        N["R7_PASS"] = "ผ่าน" if ast["failed"] == 0 else f"ล้มเหลว {ast['failed']}"
        coll = load_json(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "postman",
                                       "ClearSky-Rice.postman_collection.json")) or {"item": []}
        scen = [fo for fo in coll["item"] if "scenario" in fo["name"].lower()]
        ran = {ex["item"]["name"] for ex in nm["run"].get("executions", [])}
        for i, fo in enumerate(scen[:3], 1):
            names = [it["name"] for it in fo.get("item", [])]
            bad = sum(fails.get(nm_, 0) for nm_ in names)
            N[f"R7_S{i}"] = ("ไม่ได้รัน" if not ran & set(names) else "ผ่าน" if bad == 0 else f"ล้มเหลว {bad} assertion")
    else:
        missing.append("newman_report.json (cell 10)")
    sc = load_json(os.path.join("results", "api_scenarios.json"))
    if sc:
        N["R7_SCENARIOS"] = "; ".join(f"{k}: {v}" for k, v in sc.items())
    else:
        missing.append("results/api_scenarios.json (cell 10)")
    if "R7_NEWMAN" in N:
        N["R7_TEXT"] = (f"ผลรอบทดสอบด้วย newman กับโมเดลที่เลือก ({VERSION.get(N.get('R3_SELECTED_RUN'), 'n/a')}): "
                        f"{N['R7_NEWMAN']}; request ที่มี assertion ล้มเหลว: {N['R7_FAILED_ITEMS']}.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("results", "report_numbers"))
    a = ap.parse_args(argv)
    N, missing = {}, []
    section_data(N, missing, a.data)
    section_comparison(N, missing)
    section_test(N, missing)
    section_fairness(N, missing)
    section_explain(N, missing)
    section_api(N, missing)
    N["_MISSING"] = missing
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(N, open(a.out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md = ["# Report numbers (generated by tools/report_numbers.py)\n"]
    md += [f"- **{k}**: {v}" for k, v in N.items() if not k.startswith("_")]
    if missing:
        md.append("\n## Missing inputs\n" + "\n".join(f"- {m}" for m in missing))
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md))
    print(f"{len(N) - 1} values -> {a.out}.json / .md")
    if missing:
        print("missing:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
