# UI–Model Interface (section 4.1)

Base URL: `http://<host>:8000`. All responses are JSON. Every response carries the headers `X-Request-ID` and `X-Process-Time-ms`. The OpenAPI schema is served live at `/docs`.

## Endpoints

| Method | Path | Purpose | Success |
|---|---|---|---|
| GET | `/health` | Service is up, model loaded | 200 |
| GET | `/v1/model` | Model name, version, size, validation scores | 200 |
| GET | `/v1/samples` | Demo chips bundled with the service | 200 |
| POST | `/v1/restore` | Restore an uploaded chip (`multipart/form-data`) | 200 |
| POST | `/v1/restore/sample/{name}` | Restore a bundled sample | 200 |
| POST | `/v1/feedback` | Store the analyst's verdict on one result | 201 |

## Request: `POST /v1/restore` (multipart/form-data)

| Field | Type | Required | Meaning |
|---|---|---|---|
| `file` | file `.npz` | yes | Arrays below. Max 30 MB. |
| `explain` | bool | no (false) | Add a GradientSHAP explanation (slower) |
| `return_arrays` | bool | no (false) | Add the restored arrays as base64 `.npz` |
| `drop_sar` | bool | no (false) | Ignore Sentinel-1 even if present |

Arrays inside the `.npz`:

| Array | Shape | dtype | Required | Meaning |
|---|---|---|---|---|
| `x` | (6, H, W) | float | yes | Shadowed Sentinel-2 reflectance, bands B2 B3 B4 B8 B11 B12 |
| `P` | (H, W) | float 0–1 | yes | Shadow field from sun–cloud geometry |
| `aux` | (3, H, W) | float | no (zeros) | Auxiliary geometry channels |
| `z` | (6, H, W) | float | no (zeros = no SAR) | Sentinel-1 features `[m·zVV, m·zVH, m·z(VH−VV), m·zθ, m, m·τ]` |
| `valid` | (H, W) | uint8 | no (all 1) | Usable pixels |

32 ≤ H, W ≤ 1024. At most 5% no-data pixels.

## Request: `POST /v1/feedback` (application/json)

```json
{"request_id": "2489ef3efef6", "verdict": "wrong_region", "reason": "thin_cloud",
 "bbox": [100, 120, 180, 220], "comment": "cloud edge over the canal"}
```

`verdict` ∈ `use | reject | wrong_region`; `reason` ∈ `shadow_misplaced | wrong_colour | thin_cloud | other`; `bbox` = `[row0, col0, row1, col1]`.

## Response: restore (200)

```json
{
  "request_id": "2489ef3efef6",
  "model": {"name": "geo_hybrid", "version": "v3 PAWICH-Geo + hybrid", "n_params": 6712345},
  "chip": {"height": 512, "width": 512, "has_sar": true, "shadow_fraction": 0.153, "core_pixels": 18233},
  "result": {"ndvi_before_core": 0.22, "ndvi_after_core": 0.61, "mean_L_core": 0.43,
             "brightening_core": 2.4, "far_lit_pixels_changed": 0},
  "confidence": {"high": 0.55, "medium": 0.18, "low": 0.27, "prompt_user": true, "threshold": 0.2},
  "previews": {"rgb_before": "data:image/png;base64,...", "rgb_after": "...", "ndvi_after": "...",
               "illumination": "...", "confidence": "..."},
  "processing_ms": 412.0,
  "arrays": null,
  "explanation": {"text": "Core shadow covers ...", "physics_share_of_change": 0.87,
                  "top_inputs": [{"input": "B8", "share": 0.41, "direction": "raises NDVI"}]}
}
```

`prompt_user = true` when the low-confidence share exceeds `threshold`; the UI then asks the analyst before the image is used (Prompt), otherwise it only annotates (Annotate).

## Errors

Body: `{"error": {"code": "<CODE>", "message": "<text>"}, "request_id": "<id>"}`

| Status | Code | When |
|---|---|---|
| 400 | `UNREADABLE_FILE` | Not a readable `.npz` |
| 400 | `MISSING_ARRAY` | `x` or `P` missing |
| 404 | `SAMPLE_NOT_FOUND` | Unknown sample name |
| 404 | `UNKNOWN_REQUEST` | Feedback for a `request_id` the service did not issue |
| 413 | `FILE_TOO_LARGE` | Upload larger than `CLEARSKY_MAX_MB` (30) |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | File is not `.npz` |
| 422 | `INVALID_BANDS` | `x` is not (6, H, W) |
| 422 | `SHAPE_MISMATCH` | `P`, `aux`, `z` do not match `x` |
| 422 | `SIZE_OUT_OF_RANGE` | H or W outside 32–1024 |
| 422 | `TOO_MUCH_NODATA` | More than 5% no-data pixels |
| 422 | `INVALID_SHADOW_FIELD` | `P` outside [0, 1] |
| 422 | `VALIDATION_ERROR` | A form or JSON field is invalid |
| 503 | `MODEL_NOT_LOADED` | Service started without a model |
| 500 | `INTERNAL_ERROR` | Unexpected failure |

## Sequence

```mermaid
sequenceDiagram
    actor A as Analyst
    participant W as Web app
    participant API as FastAPI
    participant V as Validator
    participant M as PAWICH model
    participant F as feedback.jsonl
    A->>W: choose chip, press "restore"
    W->>API: POST /v1/restore (npz, explain)
    API->>V: validate_chip()
    alt invalid input
        V-->>API: error code
        API-->>W: 4xx {error}
        W-->>A: show message
    else valid
        API->>M: predict(inp, x)
        M-->>API: restored image, L
        API->>API: confidence map, previews, explanation
        API-->>W: 200 RestoreOut
        W-->>A: before/after, confidence, prompt if low > 20%
        A->>W: "use" / "reject" / mark wrong area
        W->>API: POST /v1/feedback
        API->>F: append record
        API-->>W: 201
    end
```
