import json
import os

import numpy as np
import pytest

from clearsky import data as D


def test_make_input_and_dropout(synth):
    c = D.load_chip(D.list_split(synth, "train")[0])
    inp = D.make_input(c, 1.0, use_sar=True)
    assert inp.shape[0] == 16 and inp.dtype == np.float32
    assert not D.make_input(c, 1.0, use_sar=True, drop_sar=True)[10:].any()


@pytest.mark.parametrize("bad,code", [("bands", "INVALID_BANDS"), ("p", "INVALID_SHADOW_FIELD"),
                                      ("nodata", "TOO_MUCH_NODATA")])
def test_validate_rejects(synth, bad, code):
    c = D.load_chip(D.list_split(synth, "train")[0])
    if bad == "bands":
        c["x"] = c["x"][:4]
    elif bad == "p":
        c["P"] = c["P"] + 2
    else:
        c["x"][:, :20, :] = np.nan
    with pytest.raises(ValueError) as e:
        D.validate_chip(c)
    assert e.value.args[0] == code


def test_validate_ignores_reference_mask(synth):
    c = D.load_chip(D.list_split(synth, "train")[0])
    c["valid"] = np.zeros_like(c["valid"], dtype=bool)        # cloudy reference must not block inference
    D.validate_chip(c)


def test_chipset_batch(synth, tmp_path, rng):
    cs = D.ChipSet(D.list_split(synth, "train"), 1.0, str(tmp_path), use_sar=True)
    I, T, V = D.sample_batch(cs, rng, 4, 32, True, p_drop=1.0)
    assert I.shape == (4, 16, 32, 32) and not I[:, 10:].any()          # p_drop = 1 removes SAR


def test_describe(synth):
    df = D.describe(D.list_split(synth, "train"), "train")
    assert {"shadow_frac", "has_sar", "B8_core"} <= set(df.columns) and len(df) > 0


def test_group_weights_do_not_blow_up_tiny_groups():
    class It:
        def __init__(self, lt): self.meta = {"land_type": lt}
    class CS:
        items = [It("cropland")] * 20 + [It("forest")] * 10 + [It("water")]
    w = D.group_weights(CS(), "land_type")
    assert abs(w[:20].sum() - w[20:30].sum()) < 1e-9          # the two real groups get equal total weight
    assert w[30] < w[20]                                       # the single water chip is not up-weighted
