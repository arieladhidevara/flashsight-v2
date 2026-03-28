const mainFeed = document.getElementById("main-feed");
const feedViewport = document.getElementById("feed-viewport");
const hoverMask = document.getElementById("hover-mask");

const promptInput = document.getElementById("prompt-input");
const applyPromptBtn = document.getElementById("apply-prompt");
const disableTextureBtn = document.getElementById("disable-texture");
const textureUploadInput = document.getElementById("texture-upload");
const uploadBtn = document.getElementById("upload-btn");
const uploadLabel = document.getElementById("upload-label");
const viewTag = document.getElementById("view-tag");
const textureTag = document.getElementById("texture-tag");
const statusLine = document.getElementById("status-line");
const toastEl = document.getElementById("toast");
const layerList = document.getElementById("layer-list");
const createLayerBtn = document.getElementById("create-layer-btn");

const metricTarget = document.getElementById("metric-target");
const metricDistance = document.getElementById("metric-distance");
const metricLost = document.getElementById("metric-lost");
const metricFps = document.getElementById("metric-fps");
const metricFeedback = document.getElementById("metric-feedback");
const metricGeometry = document.getElementById("metric-geometry");
const togglePointerDebug = document.getElementById("toggle-pointer-debug");

const scPanel = document.getElementById("self-calib-panel");
const scGrid = document.getElementById("sc-grid");
const scCaptures = document.getElementById("sc-captures");
const scPts = document.getElementById("sc-pts");
const scMarkers = document.getElementById("sc-markers");
const scDepth = document.getElementById("sc-depth");
const scCaptureBtn = document.getElementById("sc-capture-btn");
const scNextBtn = document.getElementById("sc-next-btn");
const scCancelBtn = document.getElementById("sc-cancel-btn");

const FRAME_REFRESH_MS = 170;
const STATE_REFRESH_MS = 330;
const DASHBOARD_PORT = 8765;
const API_CONTROL_PATH = "/api/control";
const BACKEND_STORAGE_KEY = "flashsight_backend_origin";

let apiOrigin = "";
let toastTimer = null;
let currentOutline = [];

let targetLocked = false;
let layers = [];
let nextLayerId = 0;
let activeLayerId = null;
let hoveredLayerId = null;
let pointerLayerId = null;
let pointerIndexOnly = false;
let pointerDetected = false;
let pointerX = null;
let pointerY = null;
let pointerSource = "none";
let pointerDebugEnabled = false;
let layerArmedFromClick = false;
let lastHoverLayerSent = "__init__";
let lastFrameIdx = null;
const generatingLayerById = new Map();
let blockStateActiveLayer = false;
let activeSelectionSource = null; // "manual" | "finger" | null
let forceNewLayerOnNextClick = false;


const manualLasso = {
  active: false,
  points: [],
};

let cameraViewCrop = {
  active: false,
  x: 0,
  y: 0,
  w: 0,
  h: 0,
  srcW: 0,
  srcH: 0,
};

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function normalizeCameraViewCrop(raw, fallbackW, fallbackH) {
  const out = {
    active: false,
    x: 0,
    y: 0,
    w: Number(fallbackW || 0),
    h: Number(fallbackH || 0),
    srcW: Number(fallbackW || 0),
    srcH: Number(fallbackH || 0),
  };
  if (!raw || typeof raw !== "object") return out;
  const x = Number(raw.x);
  const y = Number(raw.y);
  const w = Number(raw.w);
  const h = Number(raw.h);
  const srcW = Number(raw.src_w);
  const srcH = Number(raw.src_h);
  const active = Boolean(raw.active);
  out.x = Number.isFinite(x) ? Math.max(0, Math.round(x)) : 0;
  out.y = Number.isFinite(y) ? Math.max(0, Math.round(y)) : 0;
  out.w = Number.isFinite(w) ? Math.max(1, Math.round(w)) : Math.max(1, out.w);
  out.h = Number.isFinite(h) ? Math.max(1, Math.round(h)) : Math.max(1, out.h);
  out.srcW = Number.isFinite(srcW) ? Math.max(1, Math.round(srcW)) : Math.max(1, out.srcW);
  out.srcH = Number.isFinite(srcH) ? Math.max(1, Math.round(srcH)) : Math.max(1, out.srcH);
  out.active = active && out.w > 1 && out.h > 1;
  return out;
}

function viewToSourcePoint(vx, vy, viewW, viewH) {
  if (!cameraViewCrop.active) {
    return [Math.round(vx), Math.round(vy)];
  }
  const vw = Math.max(1, Number(viewW || 0));
  const vh = Math.max(1, Number(viewH || 0));
  const xx = clamp(Number(vx), 0, Math.max(0, vw - 1));
  const yy = clamp(Number(vy), 0, Math.max(0, vh - 1));

  const sx = cameraViewCrop.x + (xx / Math.max(1, vw - 1)) * Math.max(1, cameraViewCrop.w - 1);
  const sy = cameraViewCrop.y + (yy / Math.max(1, vh - 1)) * Math.max(1, cameraViewCrop.h - 1);
  return [Math.round(sx), Math.round(sy)];
}

function sourceToViewPoint(sx, sy, viewW, viewH) {
  if (!cameraViewCrop.active) {
    return [Number(sx), Number(sy)];
  }
  const vw = Math.max(1, Number(viewW || 0));
  const vh = Math.max(1, Number(viewH || 0));
  const srcX = clamp(Number(sx), 0, Math.max(0, cameraViewCrop.srcW - 1));
  const srcY = clamp(Number(sy), 0, Math.max(0, cameraViewCrop.srcH - 1));

  const vx = ((srcX - cameraViewCrop.x) / Math.max(1, cameraViewCrop.w - 1)) * Math.max(1, vw - 1);
  const vy = ((srcY - cameraViewCrop.y) / Math.max(1, cameraViewCrop.h - 1)) * Math.max(1, vh - 1);
  return [vx, vy];
}

function showToast(text) {
  if (!toastEl) return;
  toastEl.textContent = text;
  toastEl.classList.add("show");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.classList.remove("show");
  }, 1600);
}

function normalizeOrigin(raw) {
  const value = String(raw || "").trim();
  if (value === "") return "";
  let candidate = value;
  if (!candidate.includes("://")) {
    candidate = `http://${candidate}`;
  }
  try {
    const parsed = new URL(candidate);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "";
    }
    return `${parsed.protocol}//${parsed.host}`;
  } catch (_err) {
    return "";
  }
}

function addCandidate(candidates, seen, raw) {
  const origin = normalizeOrigin(raw);
  if (origin === "" || seen.has(origin)) return;
  seen.add(origin);
  candidates.push(origin);
}

function buildApiCandidates() {
  const candidates = [];
  const seen = new Set();

  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get("backend") || params.get("api") || "";
  const fromSaved = window.localStorage.getItem(BACKEND_STORAGE_KEY) || "";

  addCandidate(candidates, seen, fromQuery);
  addCandidate(candidates, seen, fromSaved);
  addCandidate(candidates, seen, window.location.origin);

  const host = String(window.location.hostname || "").trim();
  if (host !== "") {
    addCandidate(candidates, seen, `http://${host}:${DASHBOARD_PORT}`);
  }
  addCandidate(candidates, seen, `http://127.0.0.1:${DASHBOARD_PORT}`);
  addCandidate(candidates, seen, `http://localhost:${DASHBOARD_PORT}`);

  return candidates;
}

function apiUrl(path) {
  if (apiOrigin !== "") {
    return `${apiOrigin}${path}`;
  }
  return path;
}

async function resolveApiOrigin() {
  const candidates = buildApiCandidates();
  for (const origin of candidates) {
    try {
      const probe = await fetch(`${origin}/health?t=${Date.now()}`, { cache: "no-store" });
      if (!probe.ok) continue;
      apiOrigin = origin;
      window.localStorage.setItem(BACKEND_STORAGE_KEY, origin);
      return true;
    } catch (_err) {
      // Try next candidate.
    }
  }

  const fallback = normalizeOrigin(window.location.origin);
  apiOrigin = fallback !== "" ? fallback : `http://127.0.0.1:${DASHBOARD_PORT}`;
  return false;
}

async function postControl(payload, options = {}) {
  const quiet = Boolean(options.quiet);
  try {
    const res = await fetch(apiUrl(API_CONTROL_PATH), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.ok) {
      if (!quiet) showToast(data.message || "Action failed");
      return false;
    }
    return true;
  } catch (_err) {
    if (!quiet) showToast("Control server unreachable");
    return false;
  }
}

function normalizeLayerId(raw) {
  const n = Number(raw);
  if (!Number.isFinite(n)) return null;
  return n;
}

function setHoveredLayer(nextLayerId, syncToProjector = true) {
  const next = normalizeLayerId(nextLayerId);
  const changed = hoveredLayerId !== next;
  hoveredLayerId = next;
  if (syncToProjector) {
    const key = hoveredLayerId == null ? "null" : String(hoveredLayerId);
    if (lastHoverLayerSent !== key) {
      lastHoverLayerSent = key;
      void postControl({ action: "set_hover_layer", layer_id: hoveredLayerId }, { quiet: true });
    }
  }
  if (changed) drawTrackingOverlay();
}

function getRenderedImageGeometry() {
  if (!mainFeed) return null;
  const nw = mainFeed.naturalWidth || 0;
  const nh = mainFeed.naturalHeight || 0;
  const cw = mainFeed.clientWidth || 0;
  const ch = mainFeed.clientHeight || 0;
  if (nw <= 0 || nh <= 0 || cw <= 0 || ch <= 0) return null;

  const scale = Math.min(cw / nw, ch / nh);
  const drawW = nw * scale;
  const drawH = nh * scale;
  const offX = (cw - drawW) / 2;
  const offY = (ch - drawH) / 2;
  return { nw, nh, drawW, drawH, offX, offY };
}

function eventToImagePoint(event) {
  const geom = getRenderedImageGeometry();
  if (!geom || !mainFeed) return null;
  const bounds = mainFeed.getBoundingClientRect();
  if (bounds.width <= 0 || bounds.height <= 0) return null;

  const localX = event.clientX - bounds.left - geom.offX;
  const localY = event.clientY - bounds.top - geom.offY;
  if (localX < 0 || localY < 0 || localX > geom.drawW || localY > geom.drawH) return null;

  const rx = localX / geom.drawW;
  const ry = localY / geom.drawH;
  const viewX = clamp(Math.round(rx * (geom.nw - 1)), 0, geom.nw - 1);
  const viewY = clamp(Math.round(ry * (geom.nh - 1)), 0, geom.nh - 1);
  const src = viewToSourcePoint(viewX, viewY, geom.nw, geom.nh);
  const x = src[0];
  const y = src[1];
  return {
    geom,
    x,
    y,
    viewX,
    viewY,
    rx,
    ry,
    sx: geom.offX + (rx * geom.drawW),
    sy: geom.offY + (ry * geom.drawH),
  };
}

function resizeOverlayCanvas() {
  if (!hoverMask || !feedViewport) return;
  const w = Math.max(1, feedViewport.clientWidth);
  const h = Math.max(1, feedViewport.clientHeight);
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const pw = Math.round(w * dpr);
  const ph = Math.round(h * dpr);
  if (hoverMask.width !== pw || hoverMask.height !== ph) {
    hoverMask.width = pw;
    hoverMask.height = ph;
  }
  hoverMask.style.width = `${w}px`;
  hoverMask.style.height = `${h}px`;

  const ctx = hoverMask.getContext("2d");
  if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function clearOverlay() {
  if (!hoverMask) return;
  const ctx = hoverMask.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, hoverMask.clientWidth, hoverMask.clientHeight);
}

function normalizeOutline(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (let i = 0; i < raw.length; i += 1) {
    const p = raw[i];
    if (!Array.isArray(p) || p.length < 2) continue;
    const x = Number(p[0]);
    const y = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    out.push([x, y]);
  }
  return out;
}

function copyOutline(points) {
  const out = [];
  for (let i = 0; i < points.length; i += 1) {
    out.push([points[i][0], points[i][1]]);
  }
  return out;
}

function outlineCentroid(points) {
  if (!Array.isArray(points) || points.length <= 0) return { x: 0, y: 0 };
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < points.length; i += 1) {
    sx += Number(points[i][0]);
    sy += Number(points[i][1]);
  }
  return {
    x: sx / points.length,
    y: sy / points.length,
  };
}

function pointInPolygon(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersects = ((yi > py) !== (yj > py))
      && (px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-9) + xi);
    if (intersects) inside = !inside;
  }
  return inside;
}

function getLayerById(id) {
  for (let i = 0; i < layers.length; i += 1) {
    if (layers[i].id === id) return layers[i];
  }
  return null;
}

function findTopLayerByPoint(x, y) {
  for (let i = layers.length - 1; i >= 0; i -= 1) {
    const layer = layers[i];
    if (!Array.isArray(layer.outline) || layer.outline.length < 3) continue;
    if (pointInPolygon(x, y, layer.outline)) return layer;
  }
  return null;
}

function toScreenPoint(p, geom) {
  const v = sourceToViewPoint(p[0], p[1], geom.nw, geom.nh);
  const x = geom.offX + (clamp(v[0], 0, Math.max(0, geom.nw - 1)) / Math.max(1, geom.nw - 1)) * geom.drawW;
  const y = geom.offY + (clamp(v[1], 0, Math.max(0, geom.nh - 1)) / Math.max(1, geom.nh - 1)) * geom.drawH;
  return [x, y];
}

function drawPolygonPath(ctx, outline, geom) {
  if (!outline || outline.length < 3) return false;
  ctx.beginPath();
  const p0 = toScreenPoint(outline[0], geom);
  ctx.moveTo(p0[0], p0[1]);
  for (let i = 1; i < outline.length; i += 1) {
    const p = toScreenPoint(outline[i], geom);
    ctx.lineTo(p[0], p[1]);
  }
  ctx.closePath();
  return true;
}

function drawTrackingOverlay() {
  if (!hoverMask) return;
  const ctx = hoverMask.getContext("2d");
  if (!ctx) return;

  const geom = getRenderedImageGeometry();
  const cw = hoverMask.clientWidth;
  const ch = hoverMask.clientHeight;
  ctx.clearRect(0, 0, cw, ch);
  if (!geom || cw <= 0 || ch <= 0) return;

  const drawDashed = (outline, active) => {
    if (!outline || outline.length < 3) return;
    if (!drawPolygonPath(ctx, outline, geom)) return;
    ctx.setLineDash([8, 6]);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.lineWidth = active ? 1.8 : 1.4;
    ctx.strokeStyle = active ? "rgba(255, 45, 43, 0.98)" : "rgba(255, 45, 43, 0.80)";
    ctx.stroke();
    ctx.setLineDash([]);
  };

  const drawGeneratingFill = (outline, seed = 0) => {
    if (!outline || outline.length < 3) return;
    const pts = [];
    for (let i = 0; i < outline.length; i += 1) {
      pts.push(toScreenPoint(outline[i], geom));
    }
    if (pts.length < 3) return;
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < pts.length; i += 1) {
      minX = Math.min(minX, pts[i][0]);
      minY = Math.min(minY, pts[i][1]);
      maxX = Math.max(maxX, pts[i][0]);
      maxY = Math.max(maxY, pts[i][1]);
    }
    if (!Number.isFinite(minX) || !Number.isFinite(minY) || !Number.isFinite(maxX) || !Number.isFinite(maxY)) return;
    if (!drawPolygonPath(ctx, outline, geom)) return;
    const w = Math.max(1, maxX - minX);
    const h = Math.max(1, maxY - minY);
    const t = (performance.now() * 0.0016) + (Number(seed) * 0.11);
    const drift = 0.25 + (0.55 * ((Math.sin(t) + 1.0) * 0.5));
    const x0 = minX + (w * (drift - 0.18));
    const y0 = minY;
    const x1 = minX + (w * (1.08 - drift * 0.35));
    const y1 = maxY;
    const grad = ctx.createLinearGradient(x0, y0, x1, y1);
    grad.addColorStop(0.0, "rgba(255, 45, 43, 0.34)");
    grad.addColorStop(0.52, "rgba(193, 10, 40, 0.30)");
    grad.addColorStop(1.0, "rgba(48, 10, 110, 0.34)");
    ctx.fillStyle = grad;
    ctx.fill();
    drawDashed(outline, true);
  };

  for (let i = 0; i < layers.length; i += 1) {
    const layer = layers[i];
    if (!layer || !layer.generating) continue;
    if (!Array.isArray(layer.outline) || layer.outline.length < 3) continue;
    drawGeneratingFill(layer.outline, layer.id);
  }

  const fingerInsideLayer = pointerLayerId != null;
  const focusLayerId = fingerInsideLayer ? pointerLayerId : null;
  const focusLayer = focusLayerId != null ? getLayerById(focusLayerId) : null;
  if (focusLayer && focusLayer.outline.length >= 3) {
    if (drawPolygonPath(ctx, focusLayer.outline, geom)) {
      ctx.fillStyle = "rgba(255, 45, 43, 0.18)";
      ctx.fill();
      drawDashed(focusLayer.outline, true);
    }
  }

  const activeOverlayLayer = activeLayerId != null ? getLayerById(activeLayerId) : null;
  if (
    activeOverlayLayer
    && Array.isArray(activeOverlayLayer.outline)
    && activeOverlayLayer.outline.length >= 3
    && (!fingerInsideLayer || focusLayerId !== activeOverlayLayer.id)
  ) {
    if (drawPolygonPath(ctx, activeOverlayLayer.outline, geom)) {
      ctx.fillStyle = activeOverlayLayer.generated ? "rgba(255, 45, 43, 0.10)" : "rgba(255, 45, 43, 0.06)";
      ctx.fill();
      drawDashed(activeOverlayLayer.outline, true);
    }
  }

  if (
    fingerInsideLayer
    && (!focusLayer || focusLayer.outline.length < 3)
    && pointerDetected
    && currentOutline.length >= 3
  ) {
    if (drawPolygonPath(ctx, currentOutline, geom)) {
      ctx.fillStyle = "rgba(255, 45, 43, 0.18)";
      ctx.fill();
      drawDashed(currentOutline, true);
    }
  }

  if (pointerDebugEnabled) {
    const px = Number(pointerX);
    const py = Number(pointerY);
    const hasPoint = pointerDetected && Number.isFinite(px) && Number.isFinite(py);
    if (hasPoint) {
      const viewPt = sourceToViewPoint(px, py, geom.nw, geom.nh);
      const sx = geom.offX + (clamp(viewPt[0], 0, Math.max(0, geom.nw - 1)) / Math.max(1, geom.nw - 1)) * geom.drawW;
      const sy = geom.offY + (clamp(viewPt[1], 0, Math.max(0, geom.nh - 1)) / Math.max(1, geom.nh - 1)) * geom.drawH;

      ctx.beginPath();
      ctx.arc(sx, sy, 8.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 45, 43, 0.22)";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(sx, sy, 4.0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 45, 43, 0.98)";
      ctx.fill();

      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = "rgba(255, 45, 43, 0.95)";
      ctx.beginPath();
      ctx.moveTo(sx - 14, sy);
      ctx.lineTo(sx + 14, sy);
      ctx.moveTo(sx, sy - 14);
      ctx.lineTo(sx, sy + 14);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.font = "600 11px Manrope, sans-serif";
      ctx.fillStyle = "rgba(255, 214, 214, 0.96)";
      ctx.fillText(`finger detected (${pointerSource})`, sx + 11, sy - 10);
    } else {
      ctx.font = "600 11px Manrope, sans-serif";
      ctx.fillStyle = "rgba(255, 180, 180, 0.92)";
      ctx.fillText(`finger not detected (${pointerSource})`, geom.offX + 10, geom.offY + 18);
    }
  }

  if (fingerInsideLayer) {
    for (let i = 0; i < layers.length; i += 1) {
      const layer = layers[i];
      if (!Array.isArray(layer.outline) || layer.outline.length < 3) continue;
      if (focusLayerId === layer.id) continue;

      const isActive = layer.id === activeLayerId;
      const generated = Boolean(layer.generated);
      if (generated) {
        // Generated layers stay clean; outline appears only when finger points to it.
        continue;
      }
      drawDashed(layer.outline, isActive);
    }

    if (currentOutline.length >= 3) {
      const activeLayer = activeLayerId != null ? getLayerById(activeLayerId) : null;
      const hideOutline = Boolean(activeLayer && activeLayer.generated && focusLayerId !== activeLayer.id);
      if (!hideOutline) {
        drawDashed(currentOutline, true);
      }
    }
  }

  if (manualLasso.active && manualLasso.points.length >= 1) {
    ctx.beginPath();
    const first = toScreenPoint(manualLasso.points[0], geom);
    ctx.moveTo(first[0], first[1]);
    for (let i = 1; i < manualLasso.points.length; i += 1) {
      const p = toScreenPoint(manualLasso.points[i], geom);
      ctx.lineTo(p[0], p[1]);
    }
    ctx.setLineDash([6, 5]);
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "rgba(255, 45, 43, 0.95)";
    ctx.stroke();
    ctx.setLineDash([]);

    for (let i = 0; i < manualLasso.points.length; i += 1) {
      const p = toScreenPoint(manualLasso.points[i], geom);
      ctx.beginPath();
      ctx.arc(p[0], p[1], 2.2, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 45, 43, 0.95)";
      ctx.fill();
    }
  }
}

function escapeHtml(value) {
  return String(value || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function setLayerGenerating(layerId, generating, prompt = "") {
  const id = Number(layerId);
  if (!Number.isFinite(id)) return;
  const layer = getLayerById(id);
  if (generating) {
    generatingLayerById.set(id, {
      prompt: String(prompt || "").trim(),
      startedAt: Date.now(),
    });
    if (layer) {
      layer.generating = true;
      layer.updatedAt = Date.now();
    }
  } else {
    generatingLayerById.delete(id);
    if (layer) {
      layer.generating = false;
      layer.updatedAt = Date.now();
    }
  }
}

function clearAllGenerating() {
  generatingLayerById.clear();
  for (let i = 0; i < layers.length; i += 1) {
    layers[i].generating = false;
  }
}

function resetLocalLayerState() {
  layers = [];
  nextLayerId = 0;
  activeLayerId = null;
  layerArmedFromClick = false;
  lastHoverLayerSent = "__init__";
  blockStateActiveLayer = false;
  activeSelectionSource = null;
  clearAllGenerating();
  setHoveredLayer(null, true);
}

function statusEndsGeneration(statusText) {
  const s = String(statusText || "").toLowerCase();
  if (s === "") return false;
  return s.includes("texture applied")
    || s.includes("texture gen gagal")
    || s.includes("prompt tidak diterapkan")
    || s.includes("texture off")
    || s.includes("texture disabled");
}

function clearActiveLayerSelection(options = {}) {
  const clearPrompt = options.clearPrompt !== false;
  const forceBlock = options.forceBlock !== false;
  const hadActiveSelection = activeLayerId != null;
  if (forceBlock) blockStateActiveLayer = true;
  activeSelectionSource = null;
  if (!hadActiveSelection) {
    if (forceBlock) {
      void postControl({ action: "clear_active_layer" }, { quiet: true });
    }
    return false;
  }
  activeLayerId = null;
  setHoveredLayer(null, true);
  if (clearPrompt && promptInput) promptInput.value = "";
  renderLayerList();
  drawTrackingOverlay();
  void postControl({ action: "clear_active_layer" }, { quiet: true });
  return true;
}

function renderLayerList() {
  if (!layerList) return;
  if (!layers.length) {
    layerList.innerHTML = '<div class="layer-empty">Select object + write prompt to create layer.</div>';
    return;
  }

  const html = layers.map((layer) => {
    const active = layer.id === activeLayerId ? " active" : "";
    const safePrompt = escapeHtml(layer.prompt || "");
    return (
      `<button class="layer-item${active}" data-layer-id="${layer.id}" type="button">`
      + `<span class="layer-name">${escapeHtml(layer.name)}</span>`
      + `<span class="layer-prompt">${safePrompt}</span>`
      + "</button>"
    );
  }).join("");

  layerList.innerHTML = html;
}

function createOrUpdateLayerFromCurrentOutline(prompt) {
  const p = String(prompt || "").trim();
  if (p === "") return activeLayerId != null ? getLayerById(activeLayerId) : null;

  const activeLayer = activeLayerId != null ? getLayerById(activeLayerId) : null;
  const sourceOutline = (activeLayer && Array.isArray(activeLayer.outline) && activeLayer.outline.length >= 3)
    ? copyOutline(activeLayer.outline)
    : (currentOutline.length >= 3 ? copyOutline(currentOutline) : []);
  if (sourceOutline.length < 3) return null;

  let layer = activeLayerId != null ? getLayerById(activeLayerId) : null;
  if (!layer && layerArmedFromClick) {
    const id = nextLayerId++;
    layer = {
      id,
      name: `Object ${id}`,
      prompt: p,
      outline: sourceOutline,
      centroid: outlineCentroid(sourceOutline),
      generated: true,
      textureActive: true,
      generating: false,
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    layers.push(layer);
    activeLayerId = id;
    blockStateActiveLayer = false;
    activeSelectionSource = "manual";
  }

  if (!layer) {
    return null;
  } else {
    layer.prompt = p;
    layer.outline = sourceOutline;
    layer.centroid = outlineCentroid(sourceOutline);
    layer.generated = true;
    layer.textureActive = true;
    layer.generating = false;
    layer.updatedAt = Date.now();
    if (activeLayerId != null) {
      blockStateActiveLayer = false;
      if (activeSelectionSource == null) activeSelectionSource = "manual";
    }
  }

  layerArmedFromClick = false;
  renderLayerList();
  drawTrackingOverlay();
  return layer;
}

function syncLayersFromBackend(state) {
  if (!Array.isArray(state.layers)) return;

  const nowMs = Date.now();
  const previousById = new Map(layers.map((layer) => [layer.id, layer]));
  const remote = [];
  for (let i = 0; i < state.layers.length; i += 1) {
    const raw = state.layers[i];
    const id = Number(raw?.id);
    if (!Number.isFinite(id)) continue;

    const prev = previousById.get(id);
    const outline = normalizeOutline(raw?.outline);
    const prompt = String(raw?.prompt || prev?.prompt || "").trim();
    const textureActive = Boolean(raw?.texture_active);
    let generating = false;
    const pending = generatingLayerById.get(id);
    if (pending) {
      const ageMs = nowMs - Number(pending.startedAt || 0);
      if (ageMs > 25000) {
        generatingLayerById.delete(id);
      } else {
        generating = true;
      }
    }
    remote.push({
      id,
      name: prev?.name || `Object ${id}`,
      prompt,
      outline,
      centroid: outlineCentroid(outline),
      generated: textureActive || prompt !== "",
      textureActive,
      generating,
      createdAt: prev?.createdAt || nowMs,
      updatedAt: nowMs,
    });
  }

  layers = remote.sort((a, b) => a.id - b.id);
  const remoteIds = new Set(layers.map((layer) => layer.id));
  for (const id of generatingLayerById.keys()) {
    if (!remoteIds.has(id)) {
      generatingLayerById.delete(id);
    }
  }
  for (let i = 0; i < layers.length; i += 1) {
    layers[i].name = `Object ${i}`;
  }
  let maxId = 0;
  for (let i = 0; i < layers.length; i += 1) {
    maxId = Math.max(maxId, layers[i].id);
  }
  nextLayerId = layers.length > 0 ? Math.max(0, maxId + 1) : 0;

  const rawActiveLayer = state.active_layer_id;
  const stateActiveLayer = Number(rawActiveLayer);
  if (rawActiveLayer != null && Number.isFinite(stateActiveLayer)) {
    const canAdoptFromFinger = (
      blockStateActiveLayer
      && pointerLayerId != null
      && Number(pointerLayerId) === Number(stateActiveLayer)
    );
    if (!blockStateActiveLayer || canAdoptFromFinger) {
      activeLayerId = stateActiveLayer;
      if (canAdoptFromFinger) {
        blockStateActiveLayer = false;
        activeSelectionSource = "finger";
      }
    }
  }
  if (activeLayerId != null && !getLayerById(activeLayerId)) {
    activeLayerId = null;
    activeSelectionSource = null;
  }

  renderLayerList();
}

async function applyLayerById(layerId) {
  const layer = getLayerById(layerId);
  if (!layer) return;

  forceNewLayerOnNextClick = false;
  activeLayerId = layer.id;
  blockStateActiveLayer = false;
  activeSelectionSource = "manual";
  setHoveredLayer(layer.id, true);
  layerArmedFromClick = false;
  renderLayerList();

  if (promptInput) promptInput.value = layer.prompt;

  const cx = Math.round(Number(layer.centroid?.x ?? 0));
  const cy = Math.round(Number(layer.centroid?.y ?? 0));
  if (Number.isFinite(cx) && Number.isFinite(cy) && cx >= 0 && cy >= 0) {
    await postControl({ action: "select_point", x: cx, y: cy, layer_id: layer.id });
  }
  showToast(`${layer.name} selected`);
}

function refreshFrames() {
  if (document.hidden) return;
  const stamp = Date.now();
  if (mainFeed) {
    mainFeed.src = `${apiUrl("/api/frame/main.jpg")}?t=${stamp}`;
  }
  drawTrackingOverlay();
}

function setText(el, value) {
  if (!el) return;
  el.textContent = value;
}


function renderState(state) {
  const locked = Boolean(state.target_locked);
  targetLocked = locked;
  const dist = typeof state.distance_m === "number" ? `${state.distance_m.toFixed(2)} m` : "n/a";
  const fps = typeof state.fps === "number" ? state.fps.toFixed(1) : "0.0";
  const lost = Number.isFinite(state.lost_frames) ? String(state.lost_frames) : "0";
  const frameIdx = Number(state.frame_idx);
  if (Number.isFinite(frameIdx)) {
    if (lastFrameIdx != null && frameIdx + 6 < lastFrameIdx) {
      resetLocalLayerState();
    }
    lastFrameIdx = frameIdx;
  }

  setText(metricTarget, locked ? "LOCKED" : "WAIT");
  setText(metricDistance, dist);
  setText(metricLost, lost);
  setText(metricFps, fps);
  setText(metricFeedback, String(state.feedback_state || "OFF"));
  setText(metricGeometry, state.geometry_on ? "ON" : "OFF");
  setText(viewTag, String(state.view_mode || "RGB"));
  setText(textureTag, state.texture_active ? String(state.texture_mode || "STREAM") : "RED");

  manualLasso.active = Boolean(state.manual_lasso_active);
  if (Array.isArray(state.manual_lasso_points)) {
    manualLasso.points = normalizeOutline(state.manual_lasso_points);
  }

  const status = String(state.status_text || "").trim();
  if (statusEndsGeneration(status)) {
    clearAllGenerating();
  }
  if (status !== "") {
    setText(statusLine, status);
  } else if (manualLasso.active) {
    setText(statusLine, "Manual lasso active: Shift+click points, Enter or double-click to finish.");
  } else if (!locked) {
    setText(statusLine, "Click object in camera feed. Shift+click for manual lasso.");
  } else {
    setText(statusLine, "Tracking active.");
  }

  cameraViewCrop = normalizeCameraViewCrop(
    state.camera_view_crop,
    state?.camera_view_crop?.src_w || mainFeed?.naturalWidth || 640,
    state?.camera_view_crop?.src_h || mainFeed?.naturalHeight || 480,
  );
  pointerLayerId = normalizeLayerId(state.pointer_layer_id);
  pointerIndexOnly = Boolean(state.pointer_index_only);
  pointerDetected = Boolean(state.pointer_detected);
  pointerX = Number.isFinite(Number(state.pointer_x)) ? Number(state.pointer_x) : null;
  pointerY = Number.isFinite(Number(state.pointer_y)) ? Number(state.pointer_y) : null;
  pointerSource = String(state.pointer_source || "none");

  currentOutline = normalizeOutline(state.target_outline);
  syncLayersFromBackend(state);

  if (activeSelectionSource === "finger" && activeLayerId != null && pointerLayerId == null) {
    activeSelectionSource = "manual";
  }


  if (currentOutline.length >= 3 && activeLayerId != null) {
    const layer = getLayerById(activeLayerId);
    if (layer) {
      layer.outline = copyOutline(currentOutline);
      layer.centroid = outlineCentroid(currentOutline);
      layer.updatedAt = Date.now();
    }
  }

  // Self-calibration panel
  if (scPanel) {
    const scActive = Boolean(state.self_calib_active);
    scPanel.hidden = !scActive;
    if (scActive) {
      const numGrids = Number(state.self_calib_num_grids) || 3;
      setText(scGrid, `Grid ${state.self_calib_grid || 1}/${numGrids}`);
      setText(scCaptures, `Captures: ${state.self_calib_captures || 0}`);
      setText(scPts, `Points: ${state.self_calib_total_pts || 0}`);
      setText(scMarkers, `Markers: ${state.self_calib_markers || 0}`);
      const dep = state.self_calib_depth;
      setText(scDepth, dep != null ? `Depth: ${Number(dep).toFixed(2)} m` : "Depth: ---");
      if (scNextBtn) scNextBtn.disabled = !Boolean(state.self_calib_can_next);
    }
  }

  drawTrackingOverlay();
}

async function refreshState() {
  if (document.hidden) return;
  try {
    const res = await fetch(apiUrl("/api/state"), { cache: "no-store" });
    if (!res.ok) {
        setText(statusLine, "State unavailable.");
        return;
    }
    const state = await res.json();
    renderState(state);
  } catch (_err) {
    setText(statusLine, "Dashboard disconnected.");
  }
}

async function startManualLasso() {
  manualLasso.active = true;
  manualLasso.points = [];
  layerArmedFromClick = true;
  activeLayerId = null;
  renderLayerList();
  drawTrackingOverlay();
  await postControl({ action: "manual_lasso_start" });
}

async function addManualLassoPoint(x, y) {
  manualLasso.points.push([x, y]);
  drawTrackingOverlay();
  await postControl({ action: "manual_lasso_add", x, y });
}

async function finishManualLasso() {
  if (!manualLasso.active) return;
  if (manualLasso.points.length < 3) {
    showToast("Lasso needs at least 3 points");
    return;
  }
  const ok = await postControl({ action: "manual_lasso_finish" });
  if (ok) {
    manualLasso.active = false;
    drawTrackingOverlay();
    showToast("Manual lasso sent");
  }
}

async function cancelManualLasso() {
  if (!manualLasso.active) return;
  manualLasso.active = false;
  manualLasso.points = [];
  drawTrackingOverlay();
  await postControl({ action: "manual_lasso_cancel" });
  showToast("Manual lasso canceled");
}

async function applyImageFile(file) {
  const bmp = await createImageBitmap(file);
  const MAX = 512;
  const scale = Math.min(MAX / bmp.width, MAX / bmp.height, 1);
  const w = Math.round(bmp.width * scale);
  const h = Math.round(bmp.height * scale);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d").drawImage(bmp, 0, 0, w, h);
  const dataURL = canvas.toDataURL("image/jpeg", 0.88);
  const b64 = dataURL.slice(dataURL.indexOf(",") + 1);
  const payload = { action: "upload_texture", image_b64: b64 };
  if (activeLayerId != null) payload.layer_id = activeLayerId;
  const ok = await postControl(payload);
  if (ok) {
    if (uploadLabel) uploadLabel.textContent = file.name;
    showToast("Image applied");
  }
  return ok;
}

function setupButtons() {
  document.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.getAttribute("data-action");
      if (!action) return;
      if (action === "run_calibration") {
        if (!confirm("Run calibration? This will interrupt tracking.")) return;
      }
      if (action === "run_self_calibration") {
        if (!confirm(
          "Run Self-Calibrate (beta)?\n\n" +
          "The projector will display ArUCo marker grids for ~30 seconds.\n" +
          "Move or deform the projection surface during calibration for best results.\n\n" +
          "Press ESC on the projector window to cancel at any time."
        )) return;
      }
      const ok = await postControl({ action });
      if (ok) showToast("Action sent");
    });
  });

  if (applyPromptBtn) {
    applyPromptBtn.addEventListener("click", async () => {
      const prompt = promptInput ? promptInput.value.trim() : "";
      if (prompt === "") {
        showToast("Prompt kosong");
        return;
      }
      const layer = createOrUpdateLayerFromCurrentOutline(prompt);
      if (prompt !== "" && !layer) {
        showToast("Click object/area first");
        return;
      }
      const payload = { action: "set_texture_prompt", prompt };
      if (layer) payload.layer_id = layer.id;
      if (layer && prompt !== "") {
        setLayerGenerating(layer.id, true, prompt);
        drawTrackingOverlay();
      }
      const ok = await postControl(payload);
      if (!ok && layer && prompt !== "") {
        setLayerGenerating(layer.id, false);
        drawTrackingOverlay();
      }
      if (ok) showToast("Imagine sent");
    });
  }

  if (disableTextureBtn) {
    disableTextureBtn.addEventListener("click", async () => {
      if (promptInput) promptInput.value = "";
      const payload = { action: "set_texture_prompt", prompt: "" };
      if (activeLayerId != null) payload.layer_id = activeLayerId;
      const ok = await postControl(payload);
      if (ok) {
        const layer = activeLayerId != null ? getLayerById(activeLayerId) : null;
        if (layer) {
          layer.generated = false;
          layer.textureActive = false;
          setLayerGenerating(layer.id, false);
          layer.updatedAt = Date.now();
        }
        renderLayerList();
        drawTrackingOverlay();
        showToast("Switched to red");
      }
    });
  }

  if (promptInput) {
    promptInput.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      if (applyPromptBtn) applyPromptBtn.click();
    });
  }

  if (uploadBtn && textureUploadInput) {
    uploadBtn.addEventListener("click", () => {
      if (activeLayerId == null && !targetLocked && currentOutline.length < 3) {
        showToast("Click on an object first");
        return;
      }
      textureUploadInput.click();
    });

    textureUploadInput.addEventListener("change", async () => {
      const file = textureUploadInput.files[0];
      if (!file) return;
      if (activeLayerId == null && !targetLocked && currentOutline.length < 3) {
        showToast("Click on an object first");
        textureUploadInput.value = "";
        return;
      }
      try {
        await applyImageFile(file);
      } catch (_err) {
        showToast("Failed to read image");
      }
      textureUploadInput.value = "";
    });
  }

  if (createLayerBtn) {
    createLayerBtn.addEventListener("click", () => {
      forceNewLayerOnNextClick = true;
      clearActiveLayerSelection({ clearPrompt: true, forceBlock: true });
      layerArmedFromClick = true;
      activeLayerId = null;
      activeSelectionSource = null;
      setHoveredLayer(null, true);
      renderLayerList();
      drawTrackingOverlay();
      showToast("New layer armed: click object, then Imagine");
    });
  }

  if (layerList) {
    layerList.addEventListener("click", async (event) => {
      const btn = event.target.closest("button[data-layer-id]");
      if (!btn) return;
      const id = Number(btn.getAttribute("data-layer-id"));
      if (!Number.isFinite(id)) return;
      await applyLayerById(id);
    });

    const setHoverFromElement = (target) => {
      const btn = target?.closest?.("button[data-layer-id]");
      if (!btn) {
        setHoveredLayer(null, true);
        return;
      }
      const id = Number(btn.getAttribute("data-layer-id"));
      const nextHover = Number.isFinite(id) ? id : null;
      setHoveredLayer(nextHover, true);
    };

    layerList.addEventListener("mousemove", (event) => {
      setHoverFromElement(event.target);
    });

    layerList.addEventListener("mouseleave", () => {
      setHoveredLayer(null, true);
    });

    layerList.addEventListener("focusin", (event) => {
      setHoverFromElement(event.target);
    });

    layerList.addEventListener("focusout", () => {
      setHoveredLayer(null, true);
    });
  }

  if (togglePointerDebug) {
    togglePointerDebug.checked = pointerDebugEnabled;
    togglePointerDebug.addEventListener("change", () => {
      pointerDebugEnabled = Boolean(togglePointerDebug.checked);
      drawTrackingOverlay();
    });
  }

  if (scCaptureBtn) {
    scCaptureBtn.addEventListener("click", async () => {
      await postControl({ action: "self_calib_capture" });
    });
  }

  if (scNextBtn) {
    scNextBtn.addEventListener("click", async () => {
      await postControl({ action: "self_calib_next" });
    });
  }

  if (scCancelBtn) {
    scCancelBtn.addEventListener("click", async () => {
      await postControl({ action: "self_calib_cancel" });
    });
  }
}

function setupCameraClick() {
  if (!mainFeed) return;

  mainFeed.addEventListener("load", () => {
    resizeOverlayCanvas();
    drawTrackingOverlay();
  });

  document.addEventListener("pointerdown", (event) => {
    const target = event.target;
    const targetEl = target instanceof Element ? target : null;
    // Keep prompt submission stable: do not clear active layer/prompt right
    // before pressing Imagine or interacting with prompt controls.
    if (
      targetEl
      && (
        targetEl.closest("#prompt-input")
        || targetEl.closest("#apply-prompt")
        || targetEl.closest("#disable-texture")
        || targetEl.closest(".prompt-card")
      )
    ) {
      return;
    }
    if (feedViewport && target instanceof Node && feedViewport.contains(target)) {
      return;
    }
    const didClear = clearActiveLayerSelection({ forceBlock: true });
    if (!didClear) return;
  }, true);

  mainFeed.addEventListener("mousemove", (event) => {
    const mapped = eventToImagePoint(event);
    if (!mapped) {
      setHoveredLayer(null, true);
      return;
    }

    const layer = findTopLayerByPoint(mapped.x, mapped.y);
    const nextHoverId = layer ? layer.id : null;
    setHoveredLayer(nextHoverId, true);
  });

  mainFeed.addEventListener("mouseleave", () => {
    setHoveredLayer(null, true);
  });

  mainFeed.addEventListener("dblclick", async (event) => {
    if (!manualLasso.active) return;
    event.preventDefault();
    await finishManualLasso();
  });

  mainFeed.addEventListener("click", async (event) => {
    const mapped = eventToImagePoint(event);
    if (!mapped) {
      showToast("Click inside image area");
      return;
    }

    if (event.shiftKey) {
      if (!manualLasso.active) {
        await startManualLasso();
      }
      await addManualLassoPoint(mapped.x, mapped.y);

      if (manualLasso.points.length >= 3) {
        const first = manualLasso.points[0];
        const dx = mapped.x - first[0];
        const dy = mapped.y - first[1];
        const closeToStart = Math.hypot(dx, dy) <= 12;
        if (closeToStart) {
          await finishManualLasso();
        }
      }
      return;
    }

    if (manualLasso.active) {
      await cancelManualLasso();
    }

    layerArmedFromClick = true;
    const containingLayerNow = findTopLayerByPoint(mapped.x, mapped.y);

    const selectedLayer = activeLayerId != null ? getLayerById(activeLayerId) : null;
    const containingLayer = containingLayerNow;
    const forceNewLayer = forceNewLayerOnNextClick;
    let targetLayer = selectedLayer || containingLayer || null;
    if (forceNewLayer) {
      targetLayer = null;
      forceNewLayerOnNextClick = false;
    }
    if (selectedLayer && !forceNewLayer) {
      const selectedOutline = Array.isArray(selectedLayer.outline) ? selectedLayer.outline : [];
      const insideSelected = selectedOutline.length >= 3
        && pointInPolygon(mapped.x, mapped.y, selectedOutline);
      if (!insideSelected && containingLayer && containingLayer.id !== selectedLayer.id) {
        targetLayer = containingLayer;
      } else {
        targetLayer = selectedLayer;
      }
    }

    activeLayerId = targetLayer ? targetLayer.id : null;
    if (targetLayer) {
      blockStateActiveLayer = false;
      activeSelectionSource = "manual";
    }
    setHoveredLayer(targetLayer ? targetLayer.id : null, true);
    if (targetLayer && promptInput) {
      promptInput.value = targetLayer.prompt || "";
    }
    renderLayerList();

    const payload = { action: "select_point", x: mapped.x, y: mapped.y };
    if (targetLayer) payload.layer_id = targetLayer.id;
    const ok = await postControl(payload);
    if (ok) {
      showToast(`Selected (${mapped.x}, ${mapped.y})`);
      if (promptInput) {
        promptInput.focus();
        promptInput.select();
      }
    }
  });

  if (feedViewport) {
    feedViewport.addEventListener("dragover", (event) => {
      const hasImage = Array.from(event.dataTransfer.items).some(
        (item) => item.kind === "file" && item.type.startsWith("image/"),
      );
      if (!hasImage) return;
      event.preventDefault();
      feedViewport.classList.add("drag-over");
    });

    feedViewport.addEventListener("dragleave", (event) => {
      if (!feedViewport.contains(event.relatedTarget)) {
        feedViewport.classList.remove("drag-over");
      }
    });

    feedViewport.addEventListener("drop", async (event) => {
      event.preventDefault();
      feedViewport.classList.remove("drag-over");
      const file = Array.from(event.dataTransfer.files).find(
        (f) => f.type.startsWith("image/"),
      );
      if (!file) return;
      if (activeLayerId == null && !targetLocked && currentOutline.length < 3) {
        showToast("Click on an object first");
        return;
      }
      try {
        await applyImageFile(file);
      } catch (_err) {
        showToast("Failed to read image");
      }
    });
  }

  window.addEventListener("resize", () => {
    resizeOverlayCanvas();
    drawTrackingOverlay();
  });

  window.addEventListener("keydown", async (event) => {
    if (event.key === "Escape" && manualLasso.active) {
      event.preventDefault();
      await cancelManualLasso();
      return;
    }
    if (event.key === "Enter" && manualLasso.active) {
      event.preventDefault();
      await finishManualLasso();
    }
  });
}

async function bootstrap() {
  setupButtons();
  setupCameraClick();

  const connected = await resolveApiOrigin();
  if (!connected) {
    setText(statusLine, "Python backend belum terdeteksi. Jalankan main.py, lalu refresh.");
    showToast("Backend belum terhubung");
  }

  resizeOverlayCanvas();
  clearOverlay();
  renderLayerList();
  setHoveredLayer(null, true);
  refreshFrames();
  refreshState();
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      refreshFrames();
      refreshState();
    }
  });
  window.setInterval(refreshFrames, FRAME_REFRESH_MS);
  window.setInterval(refreshState, STATE_REFRESH_MS);
}

void bootstrap();
