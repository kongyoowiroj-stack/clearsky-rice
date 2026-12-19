import io
import json
import os
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(synth, tmp_path_factory):
    d = tmp_path_factory.mktemp("samples")
    for f in sorted(os.listdir(os.path.join(synth, "chips")))[:2]:
        shutil.copy(os.path.join(synth, "chips", f), d / f)
    os.environ.update({"CLEARSKY_ALLOW_UNTRAINED": "1", "CLEARSKY_SAMPLES": str(d),
                       "CLEARSKY_FEEDBACK": str(d / "fb.jsonl")})
    os.environ.pop("CLEARSKY_MODEL", None)
    from api.main import app
    with TestClient(app) as c:
        yield c


def _npz(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def test_health_and_model(client):
    assert client.get("/health").json()["model_loaded"] is True
    assert client.get("/v1/model").json()["input_bands"][3] == "B8"


def test_scenario1_sample_restore(client):
    name = client.get("/v1/samples").json()[0]["name"]
    r = client.post(f"/v1/restore/sample/{name}")
    j = r.json()
    assert r.status_code == 200 and j["result"]["far_lit_pixels_changed"] == 0
    assert j["previews"]["rgb_after"].startswith("data:image/png;base64,")
    assert abs(j["confidence"]["high"] + j["confidence"]["medium"] + j["confidence"]["low"] - 1) < 1e-6


def test_scenario2_upload_without_sar_with_explanation(client):
    x = np.random.rand(6, 64, 64).astype(np.float32) * 0.3
    P = np.zeros((64, 64), np.float32)
    P[16:48, 16:48] = 0.9
    r = client.post("/v1/restore", files={"file": ("chip.npz", _npz(x=x, P=P), "application/octet-stream")},
                    data={"explain": "true", "return_arrays": "true"})
    j = r.json()
    assert r.status_code == 200 and j["chip"]["has_sar"] is False
    assert "Core shadow" in j["explanation"]["text"] and j["arrays"]["format"] == "npz"


@pytest.mark.parametrize("payload,status,code", [
    (("chip.txt", b"hello"), 415, "UNSUPPORTED_MEDIA_TYPE"),
    (("chip.npz", b"not a zip"), 400, "UNREADABLE_FILE"),
    (("chip.npz", "missing_P"), 400, "MISSING_ARRAY"),
    (("chip.npz", "four_bands"), 422, "INVALID_BANDS"),
])
def test_scenario3_errors(client, payload, status, code):
    name, content = payload
    if content == "missing_P":
        content = _npz(x=np.zeros((6, 64, 64), np.float32))
    elif content == "four_bands":
        content = _npz(x=np.zeros((4, 64, 64), np.float32), P=np.zeros((64, 64), np.float32))
    r = client.post("/v1/restore", files={"file": (name, content, "application/octet-stream")})
    assert r.status_code == status and r.json()["error"]["code"] == code and r.headers["X-Request-ID"]


def test_unknown_sample_404(client):
    r = client.post("/v1/restore/sample/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "SAMPLE_NOT_FOUND"


def test_feedback_flow(client):
    name = client.get("/v1/samples").json()[0]["name"]
    rid = client.post(f"/v1/restore/sample/{name}").json()["request_id"]
    r = client.post("/v1/feedback", json={"request_id": rid, "verdict": "wrong_region", "reason": "thin_cloud"})
    assert r.status_code == 201 and r.json()["stored"] is True
    assert client.post("/v1/feedback", json={"request_id": "zzzzzzzz", "verdict": "use"}).status_code == 404
    assert client.post("/v1/feedback", json={"request_id": rid, "verdict": "maybe"}).status_code == 422


def test_level1_overlay_and_geotiff(client):
    r = client.post("/v1/restore/sample/" + client.get("/v1/samples").json()[0]["name"])
    assert r.status_code == 200 and r.json()["previews"]["confidence_overlay"].startswith("data:image/png")
    name = client.get("/v1/samples").json()[0]["name"]
    pytest.importorskip("rasterio")
    r = client.post(f"/v1/restore/sample/{name}?output=geotiff")
    assert r.status_code == 200 and r.headers["content-type"] == "image/tiff" and r.headers["x-request-id"]
    import rasterio
    with rasterio.MemoryFile(r.content) as mem, mem.open() as ds:
        assert ds.count == 7 and ds.descriptions[-1].startswith("confidence")
    assert client.post(f"/v1/restore/sample/{name}?output=png").status_code == 422
