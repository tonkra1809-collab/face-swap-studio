import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const MAX_DIM = 1400;
const MESH_POINT_COUNT = 468;

// DOM Elements
const modelStatus = document.getElementById("modelStatus");
const statusText = modelStatus.querySelector(".status-text");

const sourceDropzone = document.getElementById("sourceDropzone");
const sourceInput = document.getElementById("sourceInput");
const sourcePreview = document.getElementById("sourcePreview");
const sourcePlaceholder = document.getElementById("sourcePlaceholder");
const sourceFaceBadge = document.getElementById("sourceFaceBadge");

const targetTabs = document.querySelectorAll(".target-tab");
const targetPhotoPanel = document.getElementById("targetPhotoPanel");
const targetWebcamPanel = document.getElementById("targetWebcamPanel");
const targetDropzone = document.getElementById("targetDropzone");
const targetInput = document.getElementById("targetInput");
const targetPreview = document.getElementById("targetPreview");
const targetPlaceholder = document.getElementById("targetPlaceholder");
const targetFaceBadge = document.getElementById("targetFaceBadge");
const targetFaceSelector = document.getElementById("targetFaceSelector");
const targetFaceIndexSelect = document.getElementById("targetFaceIndex");

const webcamVideo = document.getElementById("webcamVideo");
const webcamToggleBtn = document.getElementById("webcamToggleBtn");
const mirrorWebcam = document.getElementById("mirrorWebcam");
const webcamError = document.getElementById("webcamError");

const swapInputsBtn = document.getElementById("swapInputsBtn");
const colorMatchSlider = document.getElementById("colorMatchSlider");
const colorMatchValue = document.getElementById("colorMatchValue");
const featherSlider = document.getElementById("featherSlider");
const featherValue = document.getElementById("featherValue");
const scaleSlider = document.getElementById("scaleSlider");
const scaleValue = document.getElementById("scaleValue");

const swapBtn = document.getElementById("swapBtn");
const resetBtn = document.getElementById("resetBtn");
const downloadBtn = document.getElementById("downloadBtn");

const modeBtns = document.querySelectorAll(".mode-btn");
const stageEmpty = document.getElementById("stageEmpty");
const compareContainer = document.getElementById("compareContainer");
const beforeCanvas = document.getElementById("beforeCanvas");
const resultCanvas = document.getElementById("resultCanvas");
const afterLayer = document.getElementById("afterLayer");
const splitDivider = document.getElementById("splitDivider");
const stageMessage = document.getElementById("stageMessage");

// Reusable Offscreen Canvases (avoids per-frame allocations during real-time webcam)
const scratch = {
  warped: createCanvas(),
  coreMask: createCanvas(),
  featherMask: createCanvas(),
  videoFrame: createCanvas()
};

function createCanvas() {
  return document.createElement("canvas");
}

function ensureCanvasSize(canvas, w, h) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

// Application State
const state = {
  vision: null,
  landmarker: null,
  videoLandmarker: null,
  source: { canvas: null, dataUrl: null, faces: [] },
  target: { canvas: null, dataUrl: null, faces: [] },
  targetMode: "photo", // "photo" | "webcam"
  webcamStream: null,
  webcamRunning: false,
  webcamRafId: null,
  lastVideoTime: -1,
  fpsFrames: 0,
  fpsLastTs: 0,
  currentFps: 0,
  selectedTargetFace: 0,
  hasResult: false,
  viewMode: "result",
  splitRatio: 0.5,
  activeDropTarget: "source"
};

// Initialize MediaPipe FaceLandmarker
async function initLandmarker() {
  try {
    setModelStatus("loading", "Loading AI model…");
    state.vision = await FilesetResolver.forVisionTasks(WASM_URL);
    state.landmarker = await FaceLandmarker.createFromOptions(state.vision, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate: "GPU"
      },
      runningMode: "IMAGE",
      numFaces: 5,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false
    });
    setModelStatus("ready", "AI Model Ready");
    stageMessage.textContent = "Model loaded. Upload two photos or start Live Webcam.";

    if (state.source.canvas) detectAndUpdate("source");
    if (state.target.canvas) detectAndUpdate("target");
  } catch (err) {
    console.error("Failed to load FaceLandmarker:", err);
    setModelStatus("error", "Model failed to load");
    stageMessage.textContent = "Could not load MediaPipe model. Check your internet connection.";
  }
}

async function ensureVideoLandmarker() {
  if (state.videoLandmarker) return state.videoLandmarker;
  if (!state.vision) {
    state.vision = await FilesetResolver.forVisionTasks(WASM_URL);
  }
  state.videoLandmarker = await FaceLandmarker.createFromOptions(state.vision, {
    baseOptions: {
      modelAssetPath: MODEL_URL,
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numFaces: 5,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false
  });
  return state.videoLandmarker;
}

function setModelStatus(mode, text) {
  modelStatus.dataset.state = mode;
  statusText.textContent = text;
}

// Image Loading Helpers
function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    if (!file || !file.type.startsWith("image/")) {
      reject(new Error("Please select a valid image file."));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => resolve({ img, dataUrl: reader.result });
      img.onerror = () => reject(new Error("Failed to decode image."));
      img.src = reader.result;
    };
    reader.onerror = () => reject(new Error("Failed to read file."));
    reader.readAsDataURL(file);
  });
}

function imageToScaledCanvas(img) {
  let { naturalWidth: w, naturalHeight: h } = img;
  const scale = Math.min(1, MAX_DIM / Math.max(w, h));
  w = Math.round(w * scale);
  h = Math.round(h * scale);

  const canvas = createCanvas();
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  return canvas;
}

async function handleImageUpload(role, file) {
  try {
    const { img, dataUrl } = await loadImageFromFile(file);
    const canvas = imageToScaledCanvas(img);

    state[role].canvas = canvas;
    state[role].dataUrl = dataUrl;
    state[role].faces = [];

    const preview = role === "source" ? sourcePreview : targetPreview;
    const placeholder = role === "source" ? sourcePlaceholder : targetPlaceholder;
    preview.src = dataUrl;
    preview.hidden = false;
    placeholder.hidden = true;

    detectAndUpdate(role);
  } catch (err) {
    stageMessage.textContent = err.message;
  }
}

function extractFacePoints(landmarks, width, height) {
  return landmarks.slice(0, MESH_POINT_COUNT).map((pt) => ({
    x: pt.x * width,
    y: pt.y * height
  }));
}

function detectAndUpdate(role) {
  const slot = state[role];
  const badge = role === "source" ? sourceFaceBadge : targetFaceBadge;

  if (!slot.canvas) {
    badge.hidden = true;
    updateSwapButton();
    return;
  }

  if (!state.landmarker) {
    badge.textContent = "Waiting for AI…";
    badge.classList.remove("no-face");
    badge.hidden = false;
    updateSwapButton();
    return;
  }

  const result = state.landmarker.detect(slot.canvas);
  slot.faces = (result.faceLandmarks || []).map((lm) =>
    extractFacePoints(lm, slot.canvas.width, slot.canvas.height)
  );

  badge.hidden = false;
  if (slot.faces.length === 0) {
    badge.textContent = "No face found";
    badge.classList.add("no-face");
  } else {
    badge.textContent = `${slot.faces.length} face${slot.faces.length > 1 ? "s" : ""}`;
    badge.classList.remove("no-face");
  }

  if (role === "target") {
    updateTargetFaceSelector();
  }

  updateSwapButton();

  if (state.targetMode === "photo" && state.source.faces.length > 0 && state.target.faces.length > 0) {
    runFaceSwap();
  }
}

function updateTargetFaceSelector() {
  const count = state.target.faces.length;
  if (count <= 1) {
    targetFaceSelector.hidden = true;
    state.selectedTargetFace = 0;
    return;
  }

  targetFaceIndexSelect.innerHTML = "";
  const allOpt = document.createElement("option");
  allOpt.value = "all";
  allOpt.textContent = `All Faces (${count})`;
  targetFaceIndexSelect.appendChild(allOpt);

  for (let i = 0; i < count; i++) {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `Face #${i + 1}`;
    targetFaceIndexSelect.appendChild(opt);
  }
  state.selectedTargetFace = "all";
  targetFaceSelector.hidden = false;
}

function updateSwapButton() {
  if (state.targetMode === "webcam") {
    swapBtn.disabled = true;
  } else {
    swapBtn.disabled = !(
      Boolean(state.landmarker) &&
      state.source.faces.length > 0 &&
      state.target.faces.length > 0
    );
  }
  resetBtn.disabled = !state.source.canvas && !state.target.canvas && !state.webcamRunning;
}

// Geometry: Monotone Chain 2D Convex Hull
function computeConvexHull(points) {
  const pts = points
    .map((p, idx) => ({ x: p.x, y: p.y, idx }))
    .sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));

  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }

  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }

  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

// Geometry: Bowyer-Watson Delaunay Triangulation
function triangulateDelaunay(points) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }

  const dx = maxX - minX;
  const dy = maxY - minY;
  const deltaMax = Math.max(dx, dy) * 2 || 1000;
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;

  const n = points.length;
  const allPts = points.concat([
    { x: midX - 20 * deltaMax, y: midY - deltaMax },
    { x: midX, y: midY + 20 * deltaMax },
    { x: midX + 20 * deltaMax, y: midY - deltaMax }
  ]);

  let triangles = [[n, n + 1, n + 2]];

  function circumcircleContains(tri, p) {
    const a = allPts[tri[0]];
    const b = allPts[tri[1]];
    const c = allPts[tri[2]];

    const ax = a.x - p.x;
    const ay = a.y - p.y;
    const bx = b.x - p.x;
    const by = b.y - p.y;
    const cx = c.x - p.x;
    const cy = c.y - p.y;

    const det =
      (ax * ax + ay * ay) * (bx * cy - cx * by) -
      (bx * bx + by * by) * (ax * cy - cx * ay) +
      (cx * cx + cy * cy) * (ax * by - bx * ay);

    const orient = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    return orient > 0 ? det > 0 : det < 0;
  }

  for (let i = 0; i < n; i++) {
    const p = allPts[i];
    const badTriangles = [];
    const polygon = [];

    for (let t = 0; t < triangles.length; t++) {
      if (circumcircleContains(triangles[t], p)) {
        badTriangles.push(t);
      }
    }

    const edgeCount = new Map();
    for (const tIdx of badTriangles) {
      const tri = triangles[tIdx];
      const edges = [
        [tri[0], tri[1]],
        [tri[1], tri[2]],
        [tri[2], tri[0]]
      ];
      for (const [u, v] of edges) {
        const key = u < v ? `${u}_${v}` : `${v}_${u}`;
        edgeCount.set(key, (edgeCount.get(key) || 0) + 1);
      }
    }

    for (const tIdx of badTriangles) {
      const tri = triangles[tIdx];
      const edges = [
        [tri[0], tri[1]],
        [tri[1], tri[2]],
        [tri[2], tri[0]]
      ];
      for (const [u, v] of edges) {
        const key = u < v ? `${u}_${v}` : `${v}_${u}`;
        if (edgeCount.get(key) === 1) {
          polygon.push([u, v]);
        }
      }
    }

    const badSet = new Set(badTriangles);
    triangles = triangles.filter((_, idx) => !badSet.has(idx));

    for (const [u, v] of polygon) {
      triangles.push([u, v, i]);
    }
  }

  return triangles.filter((tri) => tri[0] < n && tri[1] < n && tri[2] < n);
}

// Compute 2x3 affine transform mapping src tri -> dst tri
function computeAffineMatrix(srcTri, dstTri) {
  const [s0, s1, s2] = srcTri;
  const [d0, d1, d2] = dstTri;

  const denom =
    s0.x * (s1.y - s2.y) +
    s1.x * (s2.y - s0.y) +
    s2.x * (s0.y - s1.y);

  if (Math.abs(denom) < 1e-5) return null;

  const a = (d0.x * (s1.y - s2.y) + d1.x * (s2.y - s0.y) + d2.x * (s0.y - s1.y)) / denom;
  const c = (d0.x * (s2.x - s1.x) + d1.x * (s0.x - s2.x) + d2.x * (s1.x - s0.x)) / denom;
  const e =
    (d0.x * (s1.x * s2.y - s2.x * s1.y) +
      d1.x * (s2.x * s0.y - s0.x * s2.y) +
      d2.x * (s0.x * s1.y - s1.x * s0.y)) /
    denom;

  const b = (d0.y * (s1.y - s2.y) + d1.y * (s2.y - s0.y) + d2.y * (s0.y - s1.y)) / denom;
  const d = (d0.y * (s2.x - s1.x) + d1.y * (s0.x - s2.x) + d2.y * (s1.x - s0.x)) / denom;
  const f =
    (d0.y * (s1.x * s2.y - s2.x * s1.y) +
      d1.y * (s2.x * s0.y - s0.x * s2.y) +
      d2.y * (s0.x * s1.y - s1.x * s0.y)) /
    denom;

  return [a, b, c, d, e, f];
}

function expandTriangle(tri, px = 0.7) {
  const cx = (tri[0].x + tri[1].x + tri[2].x) / 3;
  const cy = (tri[0].y + tri[1].y + tri[2].y) / 3;
  return tri.map((p) => {
    const dx = p.x - cx;
    const dy = p.y - cy;
    const len = Math.hypot(dx, dy) || 1;
    return { x: p.x + (dx / len) * px, y: p.y + (dy / len) * px };
  });
}

function insetPolygon(poly, ratio = 0.045) {
  const cx = poly.reduce((sum, p) => sum + p.x, 0) / poly.length;
  const cy = poly.reduce((sum, p) => sum + p.y, 0) / poly.length;
  return poly.map((p) => ({
    x: p.x + (cx - p.x) * ratio,
    y: p.y + (cy - p.y) * ratio
  }));
}

function applyScaleToLandmarks(points, scaleFactor) {
  if (Math.abs(scaleFactor - 1) < 1e-4) return points;
  const cx = points.reduce((sum, p) => sum + p.x, 0) / points.length;
  const cy = points.reduce((sum, p) => sum + p.y, 0) / points.length;
  return points.map((p) => ({
    x: cx + (p.x - cx) * scaleFactor,
    y: cy + (p.y - cy) * scaleFactor
  }));
}

function computeBoundingBox(points, maxW, maxH, pad = 2) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  const x = Math.max(0, Math.floor(minX - pad));
  const y = Math.max(0, Math.floor(minY - pad));
  const right = Math.min(maxW, Math.ceil(maxX + pad));
  const bottom = Math.min(maxH, Math.ceil(maxY + pad));
  return { x, y, w: Math.max(1, right - x), h: Math.max(1, bottom - y) };
}

// Fast Skin-Tone Matching (operates only on the face bounding box)
function matchSkinTone(warpedCanvas, targetCanvas, coreMaskCanvas, bbox, strength) {
  if (strength <= 0) return;

  const { x, y, w, h } = bbox;
  const wCtx = warpedCanvas.getContext("2d", { willReadFrequently: true });
  const tCtx = targetCanvas.getContext("2d", { willReadFrequently: true });
  const mCtx = coreMaskCanvas.getContext("2d", { willReadFrequently: true });

  const wImg = wCtx.getImageData(x, y, w, h);
  const tImg = tCtx.getImageData(x, y, w, h);
  const mImg = mCtx.getImageData(x, y, w, h);

  const wd = wImg.data;
  const td = tImg.data;
  const md = mImg.data;

  let count = 0;
  const sSum = [0, 0, 0];
  const tSum = [0, 0, 0];

  for (let i = 0; i < wd.length; i += 4) {
    if (md[i + 3] > 128 && wd[i + 3] > 128) {
      sSum[0] += wd[i];
      sSum[1] += wd[i + 1];
      sSum[2] += wd[i + 2];
      tSum[0] += td[i];
      tSum[1] += td[i + 1];
      tSum[2] += td[i + 2];
      count++;
    }
  }

  if (count < 20) return;

  const sMean = sSum.map((v) => v / count);
  const tMean = tSum.map((v) => v / count);

  const sVar = [0, 0, 0];
  const tVar = [0, 0, 0];
  for (let i = 0; i < wd.length; i += 4) {
    if (md[i + 3] > 128 && wd[i + 3] > 128) {
      for (let c = 0; c < 3; c++) {
        const sd = wd[i + c] - sMean[c];
        const tdv = td[i + c] - tMean[c];
        sVar[c] += sd * sd;
        tVar[c] += tdv * tdv;
      }
    }
  }

  const gain = [0, 1, 2].map((c) => {
    const sStd = Math.sqrt(sVar[c] / count);
    const tStd = Math.sqrt(tVar[c] / count);
    const ratio = sStd > 1 ? tStd / sStd : 1;
    return Math.min(1.6, Math.max(0.55, ratio));
  });

  for (let i = 0; i < wd.length; i += 4) {
    if (wd[i + 3] === 0) continue;
    for (let c = 0; c < 3; c++) {
      const matched = (wd[i + c] - sMean[c]) * gain[c] + tMean[c];
      const blended = wd[i + c] * (1 - strength) + matched * strength;
      wd[i + c] = Math.max(0, Math.min(255, blended));
    }
  }

  wCtx.putImageData(wImg, x, y);
}

// Shared Face Swap Renderer (supports swapping 1 or many target faces in a single frame)
function renderFaceSwapFrame(srcCanvas, srcPts, tgtCanvas, tgtFacesList) {
  const w = tgtCanvas.width;
  const h = tgtCanvas.height;

  const scaleFactor = Number(scaleSlider.value) / 100;
  const featherPx = Number(featherSlider.value);
  const colorStrength = Number(colorMatchSlider.value) / 100;

  ensureCanvasSize(scratch.warped, w, h);
  ensureCanvasSize(scratch.coreMask, w, h);
  ensureCanvasSize(scratch.featherMask, w, h);
  ensureCanvasSize(beforeCanvas, w, h);
  ensureCanvasSize(resultCanvas, w, h);

  beforeCanvas.getContext("2d").drawImage(tgtCanvas, 0, 0);
  const rCtx = resultCanvas.getContext("2d");
  rCtx.drawImage(tgtCanvas, 0, 0);

  const wCtx = scratch.warped.getContext("2d", { willReadFrequently: true });
  const cmCtx = scratch.coreMask.getContext("2d", { willReadFrequently: true });
  const fmCtx = scratch.featherMask.getContext("2d");

  for (const rawTgtPts of tgtFacesList) {
    const tgtPts = applyScaleToLandmarks(rawTgtPts, scaleFactor);
    const triangles = triangulateDelaunay(tgtPts);

    // 1. Warp source triangles onto reusable warpedCanvas
    wCtx.setTransform(1, 0, 0, 1, 0, 0);
    wCtx.globalCompositeOperation = "source-over";
    wCtx.clearRect(0, 0, w, h);

    for (const [i, j, k] of triangles) {
      const srcTri = [srcPts[i], srcPts[j], srcPts[k]];
      const dstTri = [tgtPts[i], tgtPts[j], tgtPts[k]];
      const matrix = computeAffineMatrix(srcTri, dstTri);
      if (!matrix) continue;

      const expanded = expandTriangle(dstTri, 0.7);
      wCtx.save();
      wCtx.beginPath();
      wCtx.moveTo(expanded[0].x, expanded[0].y);
      wCtx.lineTo(expanded[1].x, expanded[1].y);
      wCtx.lineTo(expanded[2].x, expanded[2].y);
      wCtx.closePath();
      wCtx.clip();

      wCtx.setTransform(matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5]);
      wCtx.drawImage(srcCanvas, 0, 0);
      wCtx.restore();
    }

    // 2. Build core & feathered masks
    const hull = insetPolygon(computeConvexHull(tgtPts), 0.045);
    const bbox = computeBoundingBox(hull, w, h, 4);

    cmCtx.clearRect(0, 0, w, h);
    cmCtx.fillStyle = "#ffffff";
    cmCtx.beginPath();
    hull.forEach((p, idx) => (idx === 0 ? cmCtx.moveTo(p.x, p.y) : cmCtx.lineTo(p.x, p.y)));
    cmCtx.closePath();
    cmCtx.fill();

    fmCtx.clearRect(0, 0, w, h);
    fmCtx.filter = `blur(${featherPx}px)`;
    fmCtx.drawImage(scratch.coreMask, 0, 0);
    fmCtx.filter = "none";

    // 3. Match skin tone & lighting inside face bounding box
    matchSkinTone(scratch.warped, tgtCanvas, scratch.coreMask, bbox, colorStrength);

    // 4. Apply feathered alpha mask and composite onto resultCanvas
    wCtx.globalCompositeOperation = "destination-in";
    wCtx.drawImage(scratch.featherMask, 0, 0);
    wCtx.globalCompositeOperation = "source-over";

    rCtx.drawImage(scratch.warped, 0, 0);
  }

  state.hasResult = true;
  stageEmpty.hidden = true;
  compareContainer.hidden = false;
  downloadBtn.disabled = false;
  updateCompareView();
}

// Photo Mode Face Swap
function runFaceSwap() {
  if (
    !state.source.canvas ||
    !state.target.canvas ||
    state.source.faces.length === 0 ||
    state.target.faces.length === 0
  ) {
    return;
  }

  const t0 = performance.now();
  const tgtFacesList =
    state.selectedTargetFace === "all"
      ? state.target.faces
      : [state.target.faces[state.selectedTargetFace] || state.target.faces[0]];

  renderFaceSwapFrame(state.source.canvas, state.source.faces[0], state.target.canvas, tgtFacesList);

  const elapsed = Math.round(performance.now() - t0);
  stageMessage.textContent = `Swapped ${tgtFacesList.length} face${tgtFacesList.length > 1 ? "s" : ""} in ${elapsed} ms (${resultCanvas.width}×${resultCanvas.height})`;
}

// Real-Time Webcam Mode
async function getCameraStream() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error(
      "Camera API is unavailable in this browser view. Open http://127.0.0.1:8765/ in Chrome/Edge (or on HTTPS via GitHub Pages)."
    );
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false
    });
  } catch (err) {
    if (err.name === "OverconstrainedError" || err.name === "NotFoundError") {
      return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    throw err;
  }
}

async function startWebcam() {
  if (state.webcamRunning) return;

  webcamError.hidden = true;
  webcamError.textContent = "";

  try {
    webcamToggleBtn.disabled = true;
    stageMessage.textContent = "Starting camera and video AI model…";

    const [stream, videoLandmarker] = await Promise.all([
      getCameraStream(),
      ensureVideoLandmarker()
    ]);

    state.webcamStream = stream;
    state.videoLandmarker = videoLandmarker;
    webcamVideo.srcObject = stream;
    await webcamVideo.play();

    state.webcamRunning = true;
    state.lastVideoTime = -1;
    state.fpsFrames = 0;
    state.fpsLastTs = performance.now();
    state.currentFps = 0;

    webcamToggleBtn.classList.add("recording");
    webcamToggleBtn.querySelector("span").textContent = "Stop Live Camera";
    webcamToggleBtn.disabled = false;
    updateSwapButton();

    webcamLoop();
  } catch (err) {
    console.error("Webcam error:", err);
    webcamToggleBtn.disabled = false;
    const msg =
      err.name === "NotAllowedError"
        ? "Camera permission denied. Allow camera access in your browser or open http://127.0.0.1:8765/ in Chrome/Edge."
        : err.name === "NotReadableError"
          ? "Camera is already in use by another application."
          : err.message || "Permission denied or no camera found.";
    webcamError.textContent = msg;
    webcamError.hidden = false;
    stageMessage.textContent = `Camera error: ${msg}`;
  }
}

function stopWebcam() {
  state.webcamRunning = false;
  if (state.webcamRafId) {
    cancelAnimationFrame(state.webcamRafId);
    state.webcamRafId = null;
  }
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  webcamVideo.srcObject = null;

  webcamToggleBtn.classList.remove("recording");
  webcamToggleBtn.querySelector("span").textContent = "Start Live Camera";
  targetFaceBadge.hidden = true;
  updateSwapButton();
}

function webcamLoop() {
  if (!state.webcamRunning) return;

  const vw = webcamVideo.videoWidth;
  const vh = webcamVideo.videoHeight;

  if (vw > 0 && vh > 0 && webcamVideo.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = webcamVideo.currentTime;

    // Draw current video frame (mirrored if checked)
    ensureCanvasSize(scratch.videoFrame, vw, vh);
    const vfCtx = scratch.videoFrame.getContext("2d", { willReadFrequently: true });
    vfCtx.save();
    if (mirrorWebcam.checked) {
      vfCtx.translate(vw, 0);
      vfCtx.scale(-1, 1);
    }
    vfCtx.drawImage(webcamVideo, 0, 0, vw, vh);
    vfCtx.restore();

    const now = performance.now();
    const detection = state.videoLandmarker.detectForVideo(scratch.videoFrame, now);
    const faces = detection.faceLandmarks || [];

    targetFaceBadge.hidden = false;
    if (faces.length === 0) {
      targetFaceBadge.textContent = "No face";
      targetFaceBadge.classList.add("no-face");
    } else {
      targetFaceBadge.textContent = `${faces.length} live`;
      targetFaceBadge.classList.remove("no-face");
    }

    if (faces.length > 0 && state.source.canvas && state.source.faces.length > 0) {
      const tgtFacesList = faces.map((lm) => extractFacePoints(lm, vw, vh));
      renderFaceSwapFrame(state.source.canvas, state.source.faces[0], scratch.videoFrame, tgtFacesList);
    } else {
      // Show raw live feed when waiting for source face or no face detected
      ensureCanvasSize(beforeCanvas, vw, vh);
      beforeCanvas.getContext("2d").drawImage(scratch.videoFrame, 0, 0);
      ensureCanvasSize(resultCanvas, vw, vh);
      resultCanvas.getContext("2d").drawImage(scratch.videoFrame, 0, 0);
      state.hasResult = true;
      stageEmpty.hidden = true;
      compareContainer.hidden = false;
      downloadBtn.disabled = false;
      updateCompareView();
    }

    // Update FPS counter every 500ms
    state.fpsFrames++;
    if (now - state.fpsLastTs >= 500) {
      state.currentFps = Math.round((state.fpsFrames * 1000) / (now - state.fpsLastTs));
      state.fpsFrames = 0;
      state.fpsLastTs = now;
      const hint = state.source.faces.length === 0 ? " • Upload a Source Face to swap" : "";
      stageMessage.textContent = `Live • ${state.currentFps} FPS • ${faces.length} face${faces.length === 1 ? "" : "s"} (${vw}×${vh})${hint}`;
    }
  }

  state.webcamRafId = requestAnimationFrame(webcamLoop);
}

// Target Mode Tabs (Photo vs Live Webcam)
targetTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    const mode = tab.dataset.targetMode;
    if (mode === state.targetMode) return;

    targetTabs.forEach((t) => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");

    state.targetMode = mode;
    if (mode === "webcam") {
      targetPhotoPanel.hidden = true;
      targetWebcamPanel.hidden = false;
      stageMessage.textContent = "Click 'Start Live Camera' for real-time face swapping.";
    } else {
      stopWebcam();
      targetWebcamPanel.hidden = true;
      targetPhotoPanel.hidden = false;
      detectAndUpdate("target");
      stageMessage.textContent = "Photo mode active.";
    }
    updateSwapButton();
  });
});

webcamToggleBtn.addEventListener("click", () => {
  if (state.webcamRunning) {
    stopWebcam();
    stageMessage.textContent = "Camera stopped.";
  } else {
    startWebcam();
  }
});

// View Modes & Split Slider
function updateCompareView() {
  if (!state.hasResult) return;
  if (state.viewMode === "split") {
    const pct = Math.round(state.splitRatio * 1000) / 10;
    afterLayer.style.clipPath = `inset(0 0 0 ${pct}%)`;
    splitDivider.hidden = false;
    splitDivider.style.left = `${pct}%`;
  } else {
    afterLayer.style.clipPath = "inset(0 0 0 0)";
    splitDivider.hidden = true;
  }
}

modeBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    modeBtns.forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    state.viewMode = btn.dataset.mode;
    updateCompareView();
  });
});

let isDraggingSplit = false;
function updateSplitFromPointer(clientX) {
  const rect = compareContainer.getBoundingClientRect();
  if (rect.width <= 0) return;
  const ratio = (clientX - rect.left) / rect.width;
  state.splitRatio = Math.max(0.02, Math.min(0.98, ratio));
  updateCompareView();
}

splitDivider.addEventListener("pointerdown", (e) => {
  isDraggingSplit = true;
  splitDivider.setPointerCapture(e.pointerId);
});

window.addEventListener("pointermove", (e) => {
  if (!isDraggingSplit) return;
  updateSplitFromPointer(e.clientX);
});

window.addEventListener("pointerup", () => {
  isDraggingSplit = false;
});

// Dropzone & File Input Wiring
function wireDropzone(role, dropzone, input) {
  dropzone.addEventListener("click", () => {
    state.activeDropTarget = role;
    input.click();
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      state.activeDropTarget = role;
      input.click();
    }
  });

  dropzone.addEventListener("focus", () => {
    state.activeDropTarget = role;
  });

  input.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleImageUpload(role, file);
    input.value = "";
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleImageUpload(role, file);
  });
}

wireDropzone("source", sourceDropzone, sourceInput);
wireDropzone("target", targetDropzone, targetInput);

// Clipboard Paste Support
window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        const role =
          state.targetMode === "webcam"
            ? "source"
            : state.source.canvas && !state.target.canvas
              ? "target"
              : state.activeDropTarget;
        handleImageUpload(role, file);
        break;
      }
    }
  }
});

// Swap A <-> B
swapInputsBtn.addEventListener("click", () => {
  const prevSource = { ...state.source };
  state.source = { ...state.target };
  state.target = prevSource;

  if (state.source.dataUrl) {
    sourcePreview.src = state.source.dataUrl;
    sourcePreview.hidden = false;
    sourcePlaceholder.hidden = true;
  } else {
    sourcePreview.hidden = true;
    sourcePlaceholder.hidden = false;
  }

  if (state.target.dataUrl) {
    targetPreview.src = state.target.dataUrl;
    targetPreview.hidden = false;
    targetPlaceholder.hidden = true;
  } else {
    targetPreview.hidden = true;
    targetPlaceholder.hidden = false;
  }

  detectAndUpdate("source");
  detectAndUpdate("target");
});

targetFaceIndexSelect.addEventListener("change", (e) => {
  const val = e.target.value;
  state.selectedTargetFace = val === "all" ? "all" : Number(val) || 0;
  runFaceSwap();
});

// Live Slider Updates
function wireSlider(slider, labelEl, suffix) {
  slider.addEventListener("input", () => {
    labelEl.textContent = `${slider.value}${suffix}`;
    if (state.hasResult && state.targetMode === "photo") runFaceSwap();
  });
}

wireSlider(colorMatchSlider, colorMatchValue, "%");
wireSlider(featherSlider, featherValue, "px");
wireSlider(scaleSlider, scaleValue, "%");

swapBtn.addEventListener("click", runFaceSwap);

downloadBtn.addEventListener("click", () => {
  if (!state.hasResult) return;
  const link = document.createElement("a");
  link.download = `faceswap-${Date.now()}.png`;
  link.href = resultCanvas.toDataURL("image/png");
  link.click();
});

resetBtn.addEventListener("click", () => {
  stopWebcam();
  state.source = { canvas: null, dataUrl: null, faces: [] };
  state.target = { canvas: null, dataUrl: null, faces: [] };
  state.selectedTargetFace = 0;
  state.hasResult = false;

  sourcePreview.hidden = true;
  sourcePlaceholder.hidden = false;
  sourceFaceBadge.hidden = true;

  targetPreview.hidden = true;
  targetPlaceholder.hidden = false;
  targetFaceBadge.hidden = true;
  targetFaceSelector.hidden = true;

  compareContainer.hidden = true;
  stageEmpty.hidden = false;
  downloadBtn.disabled = true;
  updateSwapButton();
  stageMessage.textContent = "Cleared. Upload two photos or start Live Webcam.";
});

initLandmarker();
