"""Round 2: ratio prior (v5), noise floor, label-quality weights, water / cloud-rim confidence, paired statistics,
macro validation, batch restoration, drift check and the feedback loop."""
import json
import os

import numpy as np
import pandas as pd
import torch

from clearsky import config as C, data as D, models as M
from clearsky.confidence import calibrate, confidence_map
from clearsky.metrics import noise_floor
from clearsky.stats import holm, paired_report


def test_ratio_prior_matches_numpy_baseline():
    from clearsky.baseline import ratio_baseline
    rng = np.random.default_rng(1)
    clear = (0.1 + 0.05 * rng.random((6, 64, 64))).astype(np.float32)
    P = np.zeros((64, 64), np.float32); P[20:40, 20:40] = 1.0
    x = clear * (1 - 0.5 * P[None])
    ref, _ = ratio_baseline(x, P, np.ones((64, 64), bool))
    t = M.ratio_prior(torch.from_numpy(x)[None], torch.from_numpy(P)[None, None], torch.ones(1, 1, 64, 64))
    assert np.allclose(t[0].numpy(), np.clip(ref, 0, 4), atol=0.02)


def test_noise_floor_zero_for_identical_dates_and_positive_for_change():
    rng = np.random.default_rng(2)
    x = (0.05 + 0.2 * rng.random((6, 64, 64))).astype(np.float32)
    P = np.zeros((64, 64), np.float32); P[5:10, 5:10] = 1.0
    v = np.ones((64, 64), bool)
    s0, n0 = noise_floor(x, x, P, v)
    s1, n1 = noise_floor(x, x * (1 + 0.3 * rng.random((6, 1, 1))).astype(np.float32), P, v)
    assert s0 < 1e-3 and n0 < 1e-6 and s1 > 0.5


def test_quality_weights_down_weight_noisy_references():
    w = D.quality_weights([1.0, 2.0, 2.0, 8.0, np.nan])
    assert w[3] < w[1] <= w[0] and abs(w.sum() - 1) < 1e-9 and w[3] >= 0.25 * w[0] - 1e-12


def test_confidence_round2_rule_water_low_rim_medium_cloud_excluded():
    P = np.zeros((64, 64), np.float32); P[20:40, 20:40] = 0.6
    L = np.full((6, 64, 64), 0.5, np.float32); z = np.zeros((6, 64, 64), np.float32)
    x = np.full((6, 64, 64), 0.05, np.float32)
    x[1, 20:30, 20:40], x[4, 20:30, 20:40] = 0.06, 0.01                  # top half of the shadow is water (MNDWI > 0)
    cd = np.ones((64, 64), np.float32); cd[38:40, 20:40] = 0.0; cd[35:38, 20:40] = 0.02   # cloud + 20 m rim
    P[35:40, 20:40] = 0.3                                                # the rim rows are penumbra (else high)
    base = confidence_map(P, L, z)
    new = confidence_map(P, L, z, x=x, cloud_dist=cd)
    assert base[25, 30] != 1 and new[25, 30] == 1                       # water: low
    assert new[36, 30] == 2 and new[39, 30] == 0                         # rim: medium; cloud pixel: not restored
    assert base[32, 30] == 2 and new[32, 30] == 1                        # round-1 medium (dark core, no SAR) -> low
    P2 = P.copy(); P2[20:40, 20:40] = 0.3                                # penumbra: high in both rules
    assert confidence_map(P2, L, z, x=np.full_like(x, 0.05), cloud_dist=np.ones_like(cd))[32, 30] == 3
    assert confidence_map(P2, L, z, x=np.full_like(x, 0.05), cloud_dist=np.zeros_like(cd))[32, 30] == 3  # no aux


def test_calibrate_skips_empty_level():
    conf = np.array([[1, 1, 3, 3]]); e = np.array([[8.0, 9.0, 4.0, 5.0]])
    mean, ok = calibrate([(conf, e)])
    assert ok and np.isnan(mean["medium"])
    assert not calibrate([(np.array([[1, 3]]), np.array([[2.0, 5.0]]))])[1]


def test_paired_report_and_holm():
    rng = np.random.default_rng(3)
    t = pd.DataFrame({"sel": rng.normal(6, 1, 50)})
    t["worse"] = t["sel"] + 0.8 + rng.normal(0, 0.2, 50)
    t["same"] = t["sel"] + rng.normal(0, 0.2, 50)
    rep = paired_report(t, "sel").set_index("vs")
    assert rep.loc["worse", "p_holm"] < 0.001 and rep.loc["worse", "ci95_low"] > 0
    assert rep.loc["same", "p_holm"] > 0.01
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_train_round2_macro_quality_and_prior(synth, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                    # MLflow artifacts (./mlruns) go to the temp folder
    from clearsky import train
    ck = train.main(["--data", synth, "--model", "geo_prior", "--epochs", "1", "--crop", "32", "--batch", "2",
                     "--quality", "--select", "macro", "--cache", str(tmp_path / "c"), "--out", str(tmp_path / "r"),
                     "--tracking-uri", f"sqlite:///{tmp_path}/m.db", "--experiment", "r2", "--device", "cpu"])
    assert os.path.exists(ck) and "geo_prior_q_s42" in ck
    from clearsky.evaluate import compare_configs, evaluate
    g, runs, chosen = compare_configs(f"sqlite:///{tmp_path}/m.db", "r2")
    assert chosen["config"] == "geo_prior_q" and len(g) == 1
    df, s = evaluate(ck, synth, "test", "cpu")
    assert {"floor_sam", "excess_sam", "excess_ndvi"} <= set(df.columns) and np.isfinite(s["mean_excess_sam"])


def test_batch_drift_and_feedback(synth, tmp_path):
    import batch_restore, drift_report, feedback_review
    m = M.build("geo_hybrid", 8)
    M.save(m, tmp_path / "m.pt", "geo_hybrid", 8, json.load(open(os.path.join(synth, "meta.json")))["scale"])
    src = os.path.join(synth, "chips")
    df = batch_restore.restore_folder(str(tmp_path / "m.pt"), src, str(tmp_path / "out"))
    assert (df["status"] == "ok").all() and (df["far_lit_changed"] == 0).all()
    ref = drift_report.build_reference(synth)
    rep = drift_report.check(ref, df, by_region=False)
    assert set(rep["status"]) <= {"stable", "watch", "DRIFT"} and len(rep) == len(drift_report.FEATURES) + 1
    rep = drift_report.check(ref, df)                                   # one block per batch region
    assert set(rep["batch_region"]) == set(df["region"]) and rep["reference"].notna().all()
    r, label = drift_report.pick_reference(ref, "never_seen_region", "no_such_type")
    assert label == "all_train" and r is ref
    fb = tmp_path / "fb.jsonl"
    fb.write_text("\n".join(json.dumps(r) for r in [
        {"request_id": "a1b2c3", "verdict": "use", "region": "r1", "scene": "s1"},
        {"request_id": "d4e5f6", "verdict": "reject", "reason": "wrong_colour", "region": "r2", "scene": "s2"}]))
    summary, queue = feedback_review.review(str(fb))
    assert len(queue) == 1 and queue.index[0] == ("r2", "s2")


def test_round2_plan_is_registered_once_and_guarded(tmp_path, monkeypatch):
    from clearsky import round2 as R2
    path, plan, new = R2.preregister(str(tmp_path))
    assert new and json.load(open(path))["configs"][-1] == "geo_prior_q"
    _, old, new2 = R2.preregister(str(tmp_path))
    assert not new2 and old["written"] == plan["written"]
    monkeypatch.setattr(R2, "EPOCHS", 81)
    import pytest
    with pytest.raises(SystemExit):
        R2.preregister(str(tmp_path))
    assert len(R2.todo(str(tmp_path / "none"))) == 15 and R2.todo(str(tmp_path / "none"))[0][2] == 42


def test_level1_confidence_colours_overlay():
    from clearsky.viz import CONF_RGB, conf_overlay, conf_rgb
    conf = np.array([[0, 1], [2, 3]], np.uint8)
    rgb = np.full((2, 2, 3), 100, np.uint8)
    assert (conf_rgb(conf)[0, 0] == CONF_RGB[0]).all() and tuple(CONF_RGB[0]) == (200, 200, 200)   # grey = not restored
    o = conf_overlay(rgb, conf)
    assert (o[0, 0] == 100).all() and (o[1, 1] == 100).all()          # not restored and high: untouched
    assert o[0, 1, 0] > 100 and o[1, 0, 1] > 100                       # low tinted red, medium tinted amber


def test_ensemble_mean_of_seeds_keeps_far_lit(synth, tmp_path):
    from clearsky import data as D
    scale = json.load(open(os.path.join(synth, "meta.json")))["scale"]
    paths = []
    for s in (1, 2):
        torch.manual_seed(s)
        m = M.build("geo_prior", 8)
        M.save(m, tmp_path / f"m{s}.pt", "geo_prior", 8, scale); paths.append(str(tmp_path / f"m{s}.pt"))
    ens, ck = M.load(",".join(paths), "cpu")
    assert isinstance(ens, M.Ensemble) and ck["ensemble"] == paths and "ensemble of 2" in ck["version"]
    c = D.load_chip(D.list_split(synth, "test")[0]); inp = D.make_input(c, scale)
    singles = [M.predict(M.load(q, "cpu")[0], inp, c["x"])["out"] for q in paths]
    r = M.predict(ens, inp, c["x"], parts=True)
    assert np.allclose(r["out"], np.mean(singles, 0), atol=1e-5)
    far = D.far_lit_mask(c["P"])
    assert np.abs(r["out"] - c["x"])[:, far].max() == 0                       # SPEC-2 still holds
    assert {"s_phy", "corr"} <= set(r)
