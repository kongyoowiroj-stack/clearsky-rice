import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """12 synthetic 64x64 chips with splits and meta.json."""
    import make_synthetic
    d = tmp_path_factory.mktemp("synth")
    make_synthetic.main(["--out", str(d), "--n", "12", "--size", "64"])
    return str(d)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
