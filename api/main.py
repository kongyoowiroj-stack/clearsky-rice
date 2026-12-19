"""ClearSky-Rice REST API (sections 3.6 and 4).

    CLEARSKY_MODEL=runs/geo_hybrid_s42/best.pt uvicorn api.main:app --host 0.0.0.0 --port 8000
Interactive documentation: http://localhost:8000/docs (OpenAPI). Web app: http://localhost:8000/

Environment variables
    CLEARSKY_MODEL            checkpoint written by clearsky.train (required unless ALLOW_UNTRAINED)
    CLEARSKY_SAMPLES          folder of sample chips (.npz) served by /v1/samples   (default: samples)
    CLEARSKY_FEEDBACK         JSON-lines file where feedback is appended            (default: feedback.jsonl)
    CLEARSKY_ALLOW_UNTRAINED  1 = start with an untrained geo_hybrid (tests and demos only)
    CLEARSKY_MAX_MB           upload limit in MB (default 30)
"""
import base64
import io
import json
import os
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from clearsky import __version__
from clearsky import config as C
from clearsky import models as M
from clearsky.confidence import confidence_map, shares
from clearsky.data import far_lit_mask, make_input, validate_chip
from clearsky.explain import explain_chip
from clearsky.metrics import ndvi
from clearsky.viz import conf_overlay, conf_rgb, rgb_u8

from .schemas import FeedbackIn, FeedbackOut, Health, ModelInfo, RestoreOut, SampleInfo

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = {"model": None, "ck": None, "device": "cpu", "requests": OrderedDict()}
PROMPT_THRESHOLD = 0.20


class APIError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


def load_model():
    path = os.environ.get("CLEARSKY_MODEL")
    STATE["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if path and all(os.path.exists(q) for q in path.split(",")):
        STATE["model"], STATE["ck"] = M.load(path, STATE["device"])
    elif os.environ.get("CLEARSKY_ALLOW_UNTRAINED") == "1":
        m = M.build("geo_hybrid", 16).to(STATE["device"]).eval()
        STATE["model"], STATE["ck"] = m, {"name": "geo_hybrid", "base": 16, "scale": 1.0,
                                          "version": "UNTRAINED (demo only)", "n_params": M.n_params(m)}


@asynccontextmanager
async def lifespan(app):
    load_model()
    yield


app = FastAPI(title="ClearSky-Rice API", version=__version__, lifespan=lifespan,
              description="Restores cloud-shadowed Sentinel-2 chips with PAWICH-Geo physics-guided models. "
                          "Pixels outside the shadow gate are returned unchanged.")
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


# ---------------------------------------------------------------- errors
def _err(status, code, message, request_id=None):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message},
                                                     "request_id": request_id})


@app.exception_handler(APIError)
async def api_error(request: Request, e: APIError):
    return _err(e.status, e.code, e.message, getattr(request.state, "request_id", None))


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, e: RequestValidationError):
    first = e.errors()[0] if e.errors() else {}
    return _err(422, "VALIDATION_ERROR", f"{'.'.join(map(str, first.get('loc', [])))}: {first.get('msg', '')}",
                getattr(request.state, "request_id", None))


@app.exception_handler(Exception)
async def internal_error(request: Request, e: Exception):
    return _err(500, "INTERNAL_ERROR", f"{type(e).__name__}: {e}", getattr(request.state, "request_id", None))


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Process-Time-ms"] = f"{1000 * (time.perf_counter() - t0):.0f}"
    return response


# ---------------------------------------------------------------- helpers
def _png(rgb_uint8):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _rgb(a):
    return (np.clip(np.nan_to_num(a[[C.RED, C.GREEN, C.BLUE]]).transpose(1, 2, 0) / 0.3, 0, 1) * 255).astype(np.uint8)


def _cmap(v, name, lo, hi):
    from matplotlib import colormaps
    return (colormaps[name](np.clip((v - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)


def _conf_png(conf):
    return conf_rgb(conf)


def _geotiff(out, conf, meta):
    """6 restored bands + the confidence level as one float32 GeoTIFF (EPSG and origin from the chip metadata when
    present; 10 m pixels). Opens in QGIS / ArcGIS."""
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError:
        raise APIError(501, "GEOTIFF_UNAVAILABLE", "GeoTIFF export needs the 'rasterio' package (pip install rasterio)")
    H, W = conf.shape
    geo = all(k in meta for k in ("epsg", "x0", "y1"))
    prof = dict(driver="GTiff", height=H, width=W, count=7, dtype="float32", compress="deflate")
    if geo:
        prof.update(crs=f"EPSG:{int(meta['epsg'])}", transform=from_origin(float(meta["x0"]), float(meta["y1"]), 10, 10))
    buf = io.BytesIO()
    with rasterio.MemoryFile() as mem:
        with mem.open(**prof) as dst:
            dst.write(np.concatenate([out.astype(np.float32), conf[None].astype(np.float32)]))
            for i, name in enumerate(C.BANDS + ["confidence_0none_1low_2medium_3high"], 1):
                dst.set_band_description(i, name)
            dst.update_tags(source="ClearSky-Rice", georeferenced=str(geo))
        buf.write(mem.read())
    return buf.getvalue(), geo


def _read_npz(raw):
    try:
        z = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception:
        raise APIError(400, "UNREADABLE_FILE", "the file is not a readable .npz archive")
    for k in ("x", "P"):
        if k not in z.files:
            raise APIError(400, "MISSING_ARRAY", f"array '{k}' is required (found: {', '.join(z.files)})")
    x = z["x"].astype(np.float32)
    shape = x.shape[1:] if x.ndim == 3 else (0, 0)
    chip = {"x": x, "P": z["P"].astype(np.float32),
            "aux": z["aux"].astype(np.float32) if "aux" in z.files else np.zeros((3,) + shape, np.float32),
            "z": z["z"].astype(np.float32) if "z" in z.files else np.zeros((C.N_SAR,) + shape, np.float32),
            "valid": (z["valid"] > 0) if "valid" in z.files else np.ones(shape, bool),
            "target": None, "meta": json.loads(str(z["meta"])) if "meta" in z.files else {}}
    return chip


def _restore(chip, request_id, explain=False, return_arrays=False, drop_sar=False, output="json"):
    if STATE["model"] is None:
        raise APIError(503, "MODEL_NOT_LOADED", "no model is loaded; set CLEARSKY_MODEL and restart")
    try:
        validate_chip(chip)
    except ValueError as e:
        code, msg = e.args if len(e.args) == 2 else ("INVALID_INPUT", str(e))
        raise APIError(422, code, msg)
    if drop_sar:
        chip["z"] = np.zeros_like(chip["z"])
    t0 = time.perf_counter()
    model, ck = STATE["model"], STATE["ck"]
    inp = make_input(chip, ck["scale"], use_sar=True)
    res = M.predict(model, inp, np.nan_to_num(chip["x"]), STATE["device"])
    out, P = res["out"], chip["P"]
    L = res["aux"] if ck["name"] in M.PHYSICS else np.ones_like(out)
    conf = confidence_map(P, L, inp[M.N_IN:], x=np.nan_to_num(chip["x"]), cloud_dist=chip["aux"][2])
    sh = shares(conf)
    core = (P >= C.CORE_P) & chip["valid"]
    far = far_lit_mask(P)
    resp = {
        "request_id": request_id,
        "model": {"name": ck["name"], "version": ck.get("version", ""), "n_params": int(ck.get("n_params", 0))},
        "chip": {"height": int(P.shape[0]), "width": int(P.shape[1]), "has_sar": bool(chip["z"][C.SAR_MASK].any()),
                 "shadow_fraction": float((P > C.EDGE_P).mean()), "core_pixels": int(core.sum())},
        "result": {"ndvi_before_core": float(ndvi(chip["x"])[core].mean()) if core.any() else None,
                   "ndvi_after_core": float(ndvi(out)[core].mean()) if core.any() else None,
                   "mean_L_core": float(L[:, core].mean()) if core.any() else None,
                   "brightening_core": float((1 / L[:, core]).mean()) if core.any() else None,
                   "far_lit_pixels_changed": int((np.abs(out - chip["x"]).max(0)[far] > 0).sum())},
        "confidence": {**sh, "prompt_user": sh["low"] > PROMPT_THRESHOLD, "threshold": PROMPT_THRESHOLD},
        "previews": {"rgb_before": _png(_rgb(chip["x"])), "rgb_after": _png(_rgb(out)),
                     "ndvi_after": _png(_cmap(ndvi(out), "RdYlGn", -0.2, 0.9)),
                     "illumination": _png(_cmap(L.mean(0), "magma", 0.15, 1.0)),
                     "confidence": _png(_conf_png(conf)),
                     "confidence_overlay": _png(conf_overlay(rgb_u8(out), conf))},
        "processing_ms": None, "arrays": None, "explanation": None,
    }
    STATE["requests"][request_id] = {"time": time.time(), "model": ck["name"],
                                     "region": chip.get("meta", {}).get("region"), "scene": chip.get("meta", {}).get("scene"),
                                     "low_confidence_share": round(float(sh["low"]), 4)}
    if output == "geotiff":
        data, geo = _geotiff(out, conf, chip.get("meta", {}))
        name = (chip.get("meta", {}).get("scene") or "clearsky") + "_restored.tif"
        return Response(data, media_type="image/tiff", headers={
            "Content-Disposition": f'attachment; filename="{name}"', "X-Request-ID": request_id,
            "X-Georeferenced": str(geo).lower(), "X-Low-Confidence-Share": f"{sh['low']:.4f}"})
    if return_arrays:
        buf = io.BytesIO()
        np.savez_compressed(buf, restored=out.astype(np.float32), illumination=L.astype(np.float16), confidence=conf)
        resp["arrays"] = {"format": "npz", "base64": base64.b64encode(buf.getvalue()).decode()}
    if explain:
        e, _ = explain_chip(model, ck, chip, STATE["device"])
        resp["explanation"] = {"text": e["text"], "top_inputs": e.get("top_inputs", []),
                               "physics_share_of_change": e.get("physics_share_of_change")}
    resp["processing_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    while len(STATE["requests"]) > 1000:
        STATE["requests"].popitem(last=False)
    return resp


def _samples_dir():
    return os.environ.get("CLEARSKY_SAMPLES", os.path.join(os.path.dirname(HERE), "samples"))


# ---------------------------------------------------------------- endpoints
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/health", response_model=Health, tags=["service"])
def health():
    return {"status": "ok", "model_loaded": STATE["model"] is not None, "version": __version__}


@app.get("/v1/model", response_model=ModelInfo, tags=["service"])
def model_info():
    if STATE["model"] is None:
        raise APIError(503, "MODEL_NOT_LOADED", "no model is loaded")
    ck = STATE["ck"]
    return {"name": ck["name"], "version": ck.get("version", ""), "n_params": int(ck.get("n_params", 0)),
            "mlflow_run_id": ck.get("mlflow_run_id"), "val_metrics": ck.get("val"), "device": STATE["device"],
            "input_bands": C.BANDS, "max_side_px": 1024, "prompt_threshold": PROMPT_THRESHOLD}


@app.get("/v1/samples", response_model=list[SampleInfo], tags=["restore"])
def list_samples():
    d = _samples_dir()
    out = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".npz") and not f.startswith("bad_"):
            z = np.load(os.path.join(d, f), allow_pickle=False)
            meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
            out.append({"name": f[:-4], "region": meta.get("region"), "has_sar": bool(meta.get("has_sar", False)),
                        "height": int(z["P"].shape[0]), "width": int(z["P"].shape[1])})
    return out


@app.post("/v1/restore", response_model=RestoreOut, tags=["restore"],
          responses={200: {"content": {"image/tiff": {}}, "description": "JSON, or a GeoTIFF when output=geotiff"}})
async def restore(request: Request, file: UploadFile = File(..., description=".npz with x (6,H,W) and P (H,W); "
                                                                            "optional aux, z, valid"),
                  explain: bool = Form(False), return_arrays: bool = Form(False), drop_sar: bool = Form(False),
                  output: str = Form("json", pattern="^(json|geotiff)$")):
    if not (file.filename or "").lower().endswith(".npz"):
        raise APIError(415, "UNSUPPORTED_MEDIA_TYPE", "upload a .npz file")
    raw = await file.read()
    limit = float(os.environ.get("CLEARSKY_MAX_MB", 30))
    if len(raw) > limit * 1024 * 1024:
        raise APIError(413, "FILE_TOO_LARGE", f"file is {len(raw) / 2**20:.1f} MB; limit {limit:.0f} MB")
    return _restore(_read_npz(raw), request.state.request_id, explain, return_arrays, drop_sar, output)


@app.post("/v1/restore/sample/{name}", response_model=RestoreOut, tags=["restore"],
          responses={200: {"content": {"image/tiff": {}}, "description": "JSON, or a GeoTIFF when output=geotiff"}})
def restore_sample(request: Request, name: str, explain: bool = False, return_arrays: bool = False,
                   drop_sar: bool = False, output: str = Query("json", pattern="^(json|geotiff)$")):
    path = os.path.join(_samples_dir(), os.path.basename(name) + ".npz")
    if not os.path.exists(path):
        raise APIError(404, "SAMPLE_NOT_FOUND", f"no sample named '{name}' (see GET /v1/samples)")
    with open(path, "rb") as fh:
        chip = _read_npz(fh.read())
    return _restore(chip, request.state.request_id, explain, return_arrays, drop_sar, output)


@app.post("/v1/feedback", response_model=FeedbackOut, status_code=201, tags=["feedback"])
def feedback(fb: FeedbackIn):
    if fb.request_id not in STATE["requests"]:
        raise APIError(404, "UNKNOWN_REQUEST", "request_id not found (it must come from a recent /v1/restore)")
    req = STATE["requests"][fb.request_id]
    rec = fb.model_dump() | {"received": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": req["model"],
                             **{k: req.get(k) for k in ("region", "scene", "low_confidence_share")}}
    with open(os.environ.get("CLEARSKY_FEEDBACK", "feedback.jsonl"), "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return {"stored": True, "request_id": fb.request_id}
