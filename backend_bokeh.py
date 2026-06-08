import torch
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import base64
from PIL import Image
import io
import uvicorn
from contextlib import asynccontextmanager
import hashlib, time

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield

app = FastAPI(title="Depth Studio — Frosted Glass Edition", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
device = None
transform = None


def load_model():
    global model, device, transform
    print("[*] Loading MiDaS model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Using device: {device}")
    model_type = "MiDaS_small"
    model = torch.hub.load("intel-isl/MiDaS", model_type)
    model.to(device)
    model.eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform
    print("[OK] Model loaded!")


# ── Cache ──────────────────────────────────────────────────────────────────────
_cache: dict = {}
_CACHE_TTL = 600


def _evict_cache():
    now = time.time()
    stale = [k for k, v in _cache.items() if now - v["ts"] > _CACHE_TTL]
    for k in stale:
        del _cache[k]


# ── Depth Computation ──────────────────────────────────────────────────────────
def compute_depth(img_np: np.ndarray):
    """Run MiDaS and return (raw_depth, depth_far_norm).
    depth_far_norm: 0 = near, 1 = far — used for blur and lighting masks."""
    h, w = img_np.shape[:2]
    input_tensor = transform(img_np).to(device)
    with torch.no_grad():
        pred = model(input_tensor)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    raw = pred.cpu().numpy()
    mn, mx = raw.min(), raw.max()
    depth_norm = (raw - mn) / (mx - mn + 1e-8)   # 0=near, 1=far (MiDaS inverted)
    depth_far_norm = 1.0 - depth_norm              # 0=near, 1=far (conventional)
    return raw, depth_far_norm


# ── Progressive DOF Blur (Single-Pass Alpha Blend) ────────────────────────────
def _make_ksize(radius: float) -> int:
    """Return a valid odd kernel size >= 1 for a given blur radius."""
    k = int(radius) * 2 + 1
    return k if k % 2 == 1 else k + 1


def progressive_bokeh(
    image: np.ndarray,
    depth_far: np.ndarray,
    focus_plane: float = 0.5,
    focus_range: float = 0.15,
    blur_intensity: int = 25,
    num_layers: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    True space-variant depth-of-field blur via a vectorized Blur Stack.

    Every pixel receives a blur radius proportional to its depth distance from
    the focal plane.  To avoid per-pixel convolution (O(H·W·K²) Python loops),
    we pre-compute N blurred copies at evenly-spaced radii (the "Blur Stack"),
    then use fully-vectorized NumPy advanced indexing to interpolate each pixel
    between its two neighbouring stack layers — no Python loops over pixels.

    Algorithm
    ---------
    1.  Compute per-pixel depth distance from `focus_plane`, zeroed inside the
        `focus_range` buffer band.
    2.  Normalize distances → blur_radius_map  ∈ [0, blur_intensity] (float).
    3.  Build Blur Stack: `num_layers` GaussianBlur copies at radii
            r_i = i / (N-1) * blur_intensity,   i = 0 … N-1
    4.  Map blur_radius_map → continuous layer index ∈ [0, N-1].
    5.  Vectorized interpolation:
            low_vals  = stack[floor_idx, row, col]   — NumPy advanced index
            high_vals = stack[ceil_idx,  row, col]
            result    = lerp(low_vals, high_vals, frac)

    Parameters
    ----------
    image         : H×W×3 RGB uint8 ndarray
    depth_far     : H×W float32  (0 = near, 1 = far)
    focus_plane   : 0–1  depth layer that stays 100 % sharp
    focus_range   : 0–1  total depth band kept fully sharp
    blur_intensity: 1–99 maximum Gaussian blur radius (px) for the farthest layer
    num_layers    : number of pre-blurred stack layers (8–12 recommended)
    """
    h, w = image.shape[:2]
    c    = image.shape[2]
    image_float = image.astype(np.float32)

    # ── Step 1: Per-pixel depth distance (focus_range acts as a dead-band) ──
    half_range = focus_range / 2.0
    raw_dist   = np.abs(depth_far.astype(np.float32) - focus_plane)
    distance   = np.maximum(0.0, raw_dist - half_range)   # 0 inside range

    # ── Step 2: Normalize → continuous blur radius per pixel ─────────────────
    max_dist        = max(1.0 - half_range, half_range + 1e-8)
    normalized      = np.clip(distance / max_dist, 0.0, 1.0)   # 0=sharp, 1=max
    blur_radius_map = normalized * float(blur_intensity)        # shape (h, w)

    # ── Step 3: Build Blur Stack ──────────────────────────────────────────────
    # stack shape: (num_layers, h, w, c)  — contiguous for fast advanced indexing
    stack = np.empty((num_layers, h, w, c), dtype=np.float32)
    for i in range(num_layers):
        layer_radius = (i / max(num_layers - 1, 1)) * blur_intensity
        if layer_radius < 1.0:
            stack[i] = image_float
        else:
            ksize = _make_ksize(layer_radius)
            sigma = layer_radius / 3.0
            stack[i] = cv2.GaussianBlur(image_float, (ksize, ksize), sigma)

    # ── Step 4: Map blur_radius → continuous layer index in [0, N-1] ─────────
    layer_idx_f = blur_radius_map / float(blur_intensity) * (num_layers - 1)

    low_idx  = np.floor(layer_idx_f).astype(np.int32)
    high_idx = np.ceil(layer_idx_f).astype(np.int32)
    frac     = (layer_idx_f - low_idx).astype(np.float32)  # shape (h, w)

    # Clamp to valid stack bounds
    low_idx  = np.clip(low_idx,  0, num_layers - 1)
    high_idx = np.clip(high_idx, 0, num_layers - 1)

    # ── Step 5: Fully-vectorized per-pixel interpolation ─────────────────────
    # Build row/col broadcast grids for advanced indexing
    rows = np.arange(h, dtype=np.int32)[:, np.newaxis]   # (h, 1) broadcasts → (h, w)
    cols = np.arange(w, dtype=np.int32)[np.newaxis, :]   # (1, w)

    # NumPy advanced indexing: selects a different stack layer per pixel
    low_vals  = stack[low_idx,  rows, cols]   # (h, w, c)
    high_vals = stack[high_idx, rows, cols]   # (h, w, c)

    # Linear interpolation: frac=0 → low layer, frac=1 → high layer
    frac_3d      = frac[:, :, np.newaxis]                          # (h, w, 1)
    result_float = low_vals + frac_3d * (high_vals - low_vals)     # (h, w, c)

    result = np.clip(result_float, 0, 255).astype(np.uint8)

    return result, normalized   # normalized = alpha visualisation mask


# ── Depth-Targeted Lighting ────────────────────────────────────────────────────
def apply_depth_lighting(
    image: np.ndarray,          # RGB uint8
    depth_far: np.ndarray,      # 0=near, 1=far, float32
    mode: str = "both",         # "foreground" | "background" | "both"
    light_x: float = 0.5,       # 0..1, horizontal position
    light_y: float = 0.5,       # 0..1, vertical position
    light_intensity: float = 1.5,
    ambient_darkness: float = 0.3,
    light_color_hex: str = "#FFFFFF",
) -> np.ndarray:
    """
    Depth-targeted scene lighting engine.

    1. Build a depth-selection mask: sigmoid that peaks at near/far/both.
    2. Build a spatial radial gradient from (light_x, light_y) to simulate
       a point-light source in 3-D space.
    3. Combine both masks → per-pixel illumination weight.
    4. Tint with light_color and blend back over the image via screen-blend style.
    """
    h, w = image.shape[:2]
    img_f = image.astype(np.float32)

    # --- Depth mask (which pixels to illuminate) ---
    if mode == "foreground":
        depth_mask = np.exp(-depth_far * 6.0)
    elif mode == "background":
        depth_mask = np.exp(-(1.0 - depth_far) * 6.0)
    else:  # "both"
        fg_mask = np.exp(-depth_far * 6.0)
        bg_mask = np.exp(-(1.0 - depth_far) * 6.0)
        depth_mask = np.maximum(fg_mask, bg_mask)

    depth_mask = depth_mask.astype(np.float32)

    # --- Radial spatial light gradient from light source position ---
    xs = np.linspace(0, 1, w, dtype=np.float32)
    ys = np.linspace(0, 1, h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    dist = np.sqrt((grid_x - light_x) ** 2 + (grid_y - light_y) ** 2)
    max_dist = np.sqrt(2.0)
    spatial_light = 1.0 - np.clip(dist / max_dist, 0, 1)
    spatial_light = np.power(spatial_light, 1.5)

    # --- Combined illumination weight ---
    combined_weight = depth_mask * spatial_light
    combined_weight = np.clip(combined_weight * light_intensity, 0, 1)

    # --- Parse light color ---
    hex_str = light_color_hex.lstrip("#")
    if len(hex_str) == 6:
        r_light = int(hex_str[0:2], 16)
        g_light = int(hex_str[2:4], 16)
        b_light = int(hex_str[4:6], 16)
    else:
        r_light, g_light, b_light = 255, 255, 255

    light_color = np.array([r_light, g_light, b_light], dtype=np.float32)

    # --- Ambient darkening ---
    darkened = img_f * (1.0 - ambient_darkness)

    # --- Screen-blend illumination onto darkened image ---
    w_3d = combined_weight[:, :, np.newaxis]
    light_layer = light_color[np.newaxis, np.newaxis, :] * w_3d

    darkened_n = darkened / 255.0
    light_n    = light_layer / 255.0
    blended    = 1.0 - (1.0 - darkened_n) * (1.0 - light_n)
    result     = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

    return result


# ── Helpers ────────────────────────────────────────────────────────────────────
def apply_depth_colormap(depth_raw: np.ndarray):
    depth_norm = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    jet     = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
    inferno = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
    return jet, inferno


def encode_image(img_bgr: np.ndarray, quality: int = 90) -> str:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


# ── /upload ────────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_image(image: UploadFile = File(...)):
    """Upload image → run MiDaS → return depth maps, stats, and a cache token."""
    if model is None:
        return JSONResponse(status_code=503, content={"error": "Model still loading..."})

    try:
        contents = await image.read()
        img_hash = hashlib.md5(contents).hexdigest()

        pil_img = Image.open(io.BytesIO(contents))
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        img_np = np.array(pil_img)

        depth_raw, depth_far = compute_depth(img_np)

        _evict_cache()
        _cache[img_hash] = {
            "img_np":    img_np,
            "depth_raw": depth_raw,
            "depth_far": depth_far,
            "ts":        time.time(),
        }

        jet, inferno = apply_depth_colormap(depth_raw)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        hist, bin_edges = np.histogram(depth_far.ravel(), bins=20, range=(0, 1))
        histogram = {
            "values": hist.tolist(),
            "edges":  [round(float(e), 3) for e in bin_edges.tolist()],
        }

        return JSONResponse({
            "success":       True,
            "token":         img_hash,
            "original":      encode_image(img_bgr),
            "depth_jet":     encode_image(jet),
            "depth_inferno": encode_image(inferno),
            "stats": {
                "min":  float(depth_far.min()),
                "max":  float(depth_far.max()),
                "mean": float(depth_far.mean()),
                "std":  float(depth_far.std()),
            },
            "histogram": histogram,
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── /bokeh ─────────────────────────────────────────────────────────────────────
@app.post("/bokeh")
async def apply_bokeh(
    token:          str   = Form(...),
    focus_plane:    float = Form(0.5),
    focus_range:    float = Form(0.15),
    blur_intensity: int   = Form(25),
):
    """
    Apply progressive depth-of-field blur using cached depth data.

    Parameters
    ----------
    token          : Session token returned by /upload
    focus_plane    : 0.0–1.0 — depth layer that stays 100% sharp
    focus_range    : 0.0–1.0 — total depth band that remains unblurred
    blur_intensity : 1–99    — max Gaussian blur radius for out-of-focus areas
    """
    if token not in _cache:
        return JSONResponse(status_code=404, content={"error": "Session expired. Please re-upload."})

    try:
        entry = _cache[token]
        entry["ts"] = time.time()

        bokeh_rgb, alpha_map = progressive_bokeh(
            entry["img_np"],
            entry["depth_far"],
            focus_plane=focus_plane,
            focus_range=focus_range,
            blur_intensity=blur_intensity,
        )

        bokeh_bgr    = cv2.cvtColor(bokeh_rgb, cv2.COLOR_RGB2BGR)
        blur_vis     = (alpha_map * 255).astype(np.uint8)
        blur_colored = cv2.applyColorMap(blur_vis, cv2.COLORMAP_MAGMA)

        return JSONResponse({
            "success":   True,
            "bokeh":     encode_image(bokeh_bgr),
            "blur_mask": encode_image(blur_colored),
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── /lighting ──────────────────────────────────────────────────────────────────
@app.post("/lighting")
async def apply_lighting(
    token:             str   = Form(...),
    mode:              str   = Form("both"),
    light_x:           float = Form(0.5),
    light_y:           float = Form(0.3),
    light_intensity:   float = Form(1.5),
    ambient_darkness:  float = Form(0.3),
    light_color:       str   = Form("#FFE4B5"),
):
    """Depth-targeted scene lighting: illuminate specific 3-D depth layers."""
    if token not in _cache:
        return JSONResponse(status_code=404, content={"error": "Session expired. Please re-upload."})

    try:
        entry = _cache[token]
        entry["ts"] = time.time()

        lit_rgb = apply_depth_lighting(
            entry["img_np"],
            entry["depth_far"],
            mode=mode,
            light_x=light_x,
            light_y=light_y,
            light_intensity=light_intensity,
            ambient_darkness=ambient_darkness,
            light_color_hex=light_color,
        )

        lit_bgr = cv2.cvtColor(lit_rgb, cv2.COLOR_RGB2BGR)

        return JSONResponse({
            "success":   True,
            "lit_image": encode_image(lit_bgr),
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── /presets ───────────────────────────────────────────────────────────────────
PRESETS = [
    {"name": "Portrait Mode", "focus_plane": 0.25, "focus_range": 0.12, "blur_intensity": 22},
    {"name": "Macro Blur",    "focus_plane": 0.15, "focus_range": 0.08, "blur_intensity": 30},
    {"name": "Dreamy Mist",   "focus_plane": 0.50, "focus_range": 0.05, "blur_intensity": 18},
    {"name": "Tilt-Shift",    "focus_plane": 0.50, "focus_range": 0.08, "blur_intensity": 28},
    {"name": "Soft Focus",    "focus_plane": 0.40, "focus_range": 0.20, "blur_intensity": 12},
    {"name": "Deep Focus",    "focus_plane": 0.60, "focus_range": 0.30, "blur_intensity": 8},
]


@app.get("/presets/list")
async def list_presets():
    """Return the available preset definitions (no image processing)."""
    return JSONResponse({"success": True, "presets": PRESETS})


@app.post("/presets")
async def apply_presets(token: str = Form(...)):
    """Render all presets for a given image and return thumbnails."""
    if token not in _cache:
        return JSONResponse(status_code=404, content={"error": "Session expired. Please re-upload."})
    try:
        entry = _cache[token]
        entry["ts"] = time.time()
        results = []
        for p in PRESETS:
            bokeh_rgb, _ = progressive_bokeh(
                entry["img_np"], entry["depth_far"],
                focus_plane=p["focus_plane"],
                focus_range=p["focus_range"],
                blur_intensity=p["blur_intensity"],
            )
            bokeh_bgr = cv2.cvtColor(bokeh_rgb, cv2.COLOR_RGB2BGR)
            results.append({
                "name":   p["name"],
                "image":  encode_image(bokeh_bgr, quality=75),
                "params": p,
            })
        return JSONResponse({"success": True, "presets": results})
    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    print("=" * 60)
    print(" Depth Studio — Frosted Glass Edition")
    print("=" * 60)
    print(" Backend : http://localhost:8000")
    print(" Frontend: http://localhost:3000 (npm run dev)")
    print(" API Docs: http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
