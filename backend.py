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
import hashlib
import time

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
    depth_norm = (raw - mn) / (mx - mn + 1e-8)   
    depth_far_norm = 1.0 - depth_norm              
    return raw, depth_far_norm

# ── Progressive DOF Blur & Bokeh Core ─────────────────────────────────────────
def _make_ksize(radius: float) -> int:
    k = int(radius) * 2 + 1
    return k if k % 2 == 1 else k + 1

def _make_disk_kernel(radius: float) -> np.ndarray:
    """Creates a circular disk kernel with a slight edge-ring for realistic bokeh."""
    r = int(np.ceil(radius))
    d = 2 * r + 1
    kernel = np.zeros((d, d), dtype=np.float32)
    
    cv2.circle(kernel, (r, r), r, 1.0, -1)
    
    if r > 2:
        cv2.circle(kernel, (r, r), r, 1.5, 1) 
        
    kernel_sum = kernel.sum()
    if kernel_sum > 0:
        kernel /= kernel_sum
    else:
        kernel[r, r] = 1.0
        
    return kernel

def progressive_bokeh(
    image: np.ndarray,
    depth_far: np.ndarray,
    focus_plane: float = 0.5,
    focus_range: float = 0.15,
    blur_intensity: int = 25,
    num_layers: int = 10,
    highlight_threshold: int = 200,
    bokeh_strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    c = image.shape[2]
    image_float = image.astype(np.float32)

    # Step 1: Per-pixel depth distance
    half_range = focus_range / 2.0
    raw_dist = np.abs(depth_far.astype(np.float32) - focus_plane)
    distance = np.maximum(0.0, raw_dist - half_range)

    # Step 2: Normalize → continuous blur radius
    max_dist = max(1.0 - half_range, half_range + 1e-8)
    normalized = np.clip(distance / max_dist, 0.0, 1.0)
    blur_radius_map = normalized * float(blur_intensity)

    # Pre-calculate Highlights for Bokeh
    if bokeh_strength > 0:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, highlight_threshold, 255, cv2.THRESH_TOZERO)
        mask_f = (mask.astype(np.float32) / 255.0) ** 2 
        highlights = image_float * mask_f[:, :, np.newaxis]

    # Step 3: Build Blur & Bokeh Stack
    stack = np.empty((num_layers, h, w, c), dtype=np.float32)
    for i in range(num_layers):
        layer_radius = (i / max(num_layers - 1, 1)) * blur_intensity
        if layer_radius < 1.0:
            stack[i] = image_float
        else:
            ksize = _make_ksize(layer_radius)
            sigma = layer_radius / 3.0
            base_blur = cv2.GaussianBlur(image_float, (ksize, ksize), sigma)
            
            if bokeh_strength > 0:
                disk = _make_disk_kernel(layer_radius)
                bokeh_layer = cv2.filter2D(highlights, -1, disk)
                base_blur = base_blur + (bokeh_layer * bokeh_strength)
                
            stack[i] = base_blur

    # Step 4: Map blur_radius → layer index
    layer_idx_f = blur_radius_map / float(blur_intensity) * (num_layers - 1)
    low_idx = np.floor(layer_idx_f).astype(np.int32)
    high_idx = np.ceil(layer_idx_f).astype(np.int32)
    frac = (layer_idx_f - low_idx).astype(np.float32)

    low_idx = np.clip(low_idx, 0, num_layers - 1)
    high_idx = np.clip(high_idx, 0, num_layers - 1)

    # Step 5: Vectorized Interpolation
    rows = np.arange(h, dtype=np.int32)[:, np.newaxis]
    cols = np.arange(w, dtype=np.int32)[np.newaxis, :]

    low_vals = stack[low_idx, rows, cols]
    high_vals = stack[high_idx, rows, cols]

    frac_3d = frac[:, :, np.newaxis]
    result_float = low_vals + frac_3d * (high_vals - low_vals)
    result = np.clip(result_float, 0, 255).astype(np.uint8)

    return result, normalized

# ── Depth-Targeted Lighting ────────────────────────────────────────────────────
def apply_depth_lighting(
    image: np.ndarray,
    depth_far: np.ndarray,
    mode: str = "both",
    light_x: float = 0.5,
    light_y: float = 0.5,
    light_intensity: float = 1.5,
    ambient_darkness: float = 0.3,
    light_color_hex: str = "#FFFFFF",
) -> np.ndarray:
    
    h, w = image.shape[:2]
    img_f = image.astype(np.float32)

    if mode == "foreground":
        depth_mask = np.exp(-depth_far * 6.0)
    elif mode == "background":
        depth_mask = np.exp(-(1.0 - depth_far) * 6.0)
    else:  
        fg_mask = np.exp(-depth_far * 6.0)
        bg_mask = np.exp(-(1.0 - depth_far) * 6.0)
        depth_mask = np.maximum(fg_mask, bg_mask)

    depth_mask = depth_mask.astype(np.float32)

    xs = np.linspace(0, 1, w, dtype=np.float32)
    ys = np.linspace(0, 1, h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    dist = np.sqrt((grid_x - light_x) ** 2 + (grid_y - light_y) ** 2)
    max_dist = np.sqrt(2.0)
    spatial_light = 1.0 - np.clip(dist / max_dist, 0, 1)
    spatial_light = np.power(spatial_light, 1.5)

    combined_weight = depth_mask * spatial_light
    combined_weight = np.clip(combined_weight * light_intensity, 0, 1)

    hex_str = light_color_hex.lstrip("#")
    if len(hex_str) == 6:
        r_light, g_light, b_light = int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)
    else:
        r_light, g_light, b_light = 255, 255, 255

    light_color = np.array([r_light, g_light, b_light], dtype=np.float32)
    darkened = img_f * (1.0 - ambient_darkness)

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
    inferno = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
    return inferno

def encode_image(img_bgr: np.ndarray, quality: int = 90) -> str:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")

# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_image(image: UploadFile = File(...)):
    if model is None:
        return JSONResponse(status_code=503, content={"error": "Model loading..."})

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
            "img_np": img_np,
            "depth_raw": depth_raw,
            "depth_far": depth_far,
            "ts": time.time(),
        }

        inferno = apply_depth_colormap(depth_raw)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        return JSONResponse({
            "success": True,
            "token": img_hash,
            "original": encode_image(img_bgr),
            "depth_map": encode_image(inferno)
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/bokeh")
async def apply_bokeh_endpoint(
    token:               str   = Form(...),
    focus_plane:         float = Form(0.5),
    focus_range:         float = Form(0.15),
    blur_intensity:      int   = Form(25),
    highlight_threshold: int   = Form(200),
    bokeh_strength:      float = Form(1.5),
):
    if token not in _cache:
        return JSONResponse(status_code=404, content={"error": "Session expired."})

    try:
        entry = _cache[token]
        entry["ts"] = time.time()

        bokeh_rgb, _ = progressive_bokeh(
            entry["img_np"],
            entry["depth_far"],
            focus_plane=focus_plane,
            focus_range=focus_range,
            blur_intensity=blur_intensity,
            highlight_threshold=highlight_threshold,
            bokeh_strength=bokeh_strength,
        )

        bokeh_bgr = cv2.cvtColor(bokeh_rgb, cv2.COLOR_RGB2BGR)
        return JSONResponse({"success": True, "bokeh": encode_image(bokeh_bgr)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)