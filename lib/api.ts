const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface UploadResult {
  success: boolean;
  token: string;
  original: string;       // base64 jpg
  depth_jet: string;      // base64 jpg
  depth_inferno: string;  // base64 jpg
  stats: { min: number; max: number; mean: number; std: number };
  histogram: { values: number[]; edges: number[] };
}

export interface BokehResult {
  success: boolean;
  bokeh: string;      // base64 jpg
  blur_mask: string;  // base64 jpg
}

export interface Preset {
  name: string;
  focus_plane: number;
  focus_range: number;
  blur_intensity: number;
}

export interface PresetsResult {
  success: boolean;
  presets: Array<{ name: string; image: string; params: Preset }>;
}

export async function uploadImage(file: File): Promise<UploadResult> {
  const form = new FormData();
  form.append("image", file);
  const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
  return res.json();
}

export async function applyBokeh(
  token: string,
  focusPlane: number,
  focusRange: number,
  blurIntensity: number
): Promise<BokehResult> {
  const form = new FormData();
  form.append("token", token);
  form.append("focus_plane", String(focusPlane));
  form.append("focus_range", String(focusRange));
  form.append("blur_intensity", String(blurIntensity));
  const res = await fetch(`${API_BASE}/bokeh`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`Bokeh failed: ${res.status}`);
  return res.json();
}

export async function applyPresets(token: string): Promise<PresetsResult> {
  const form = new FormData();
  form.append("token", token);
  const res = await fetch(`${API_BASE}/presets`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`Presets failed: ${res.status}`);
  return res.json();
}

export function b64toDataUrl(b64: string): string {
  return `data:image/jpeg;base64,${b64}`;
}
