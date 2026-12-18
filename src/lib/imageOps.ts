// Image operations on 8-bit grayscale images.
// These mirror the Python functions used in the Jupyter notebook (DIP_Project.ipynb).

export interface Gray {
  w: number;
  h: number;
  d: Uint8ClampedArray; // values 0..255 (Uint8ClampedArray clips automatically)
}

const clampRound = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));

export function makeGray(w: number, h: number): Gray {
  return { w, h, d: new Uint8ClampedArray(w * h) };
}

export function fromImageData(img: ImageData): Gray {
  const g = makeGray(img.width, img.height);
  for (let i = 0; i < g.d.length; i++) {
    const r = img.data[i * 4], gr = img.data[i * 4 + 1], b = img.data[i * 4 + 2];
    g.d[i] = clampRound(0.299 * r + 0.587 * gr + 0.114 * b);
  }
  return g;
}

export function histogram(g: Gray): number[] {
  const h = new Array(256).fill(0);
  for (let i = 0; i < g.d.length; i++) h[g.d[i]]++;
  return h;
}

export function stats(g: Gray) {
  let min = 255, max = 0, sum = 0;
  for (let i = 0; i < g.d.length; i++) {
    const v = g.d[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { min, max, mean: sum / g.d.length };
}

// ---------------- point operations ----------------
export const negative = (g: Gray): Gray => {
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < g.d.length; i++) o.d[i] = 255 - g.d[i];
  return o;
};

export const brightness = (g: Gray, c: number): Gray => {
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < g.d.length; i++) o.d[i] = g.d[i] + c; // clamped array => clipping
  return o;
};

export const contrastStretch = (g: Gray, clipPercent: number): Gray => {
  const hist = histogram(g);
  const total = g.d.length;
  const cut = (clipPercent / 100) * total;
  let acc = 0, low = 0, high = 255;
  for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc > cut) { low = i; break; } }
  acc = 0;
  for (let i = 255; i >= 0; i--) { acc += hist[i]; if (acc > cut) { high = i; break; } }
  if (high <= low) return { ...g, d: new Uint8ClampedArray(g.d) };
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < g.d.length; i++) o.d[i] = ((g.d[i] - low) * 255) / (high - low);
  return o;
};

export const threshold = (g: Gray, t: number): Gray => {
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < g.d.length; i++) o.d[i] = g.d[i] > t ? 255 : 0;
  return o;
};

export const gamma = (g: Gray, gm: number): Gray => {
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < g.d.length; i++) o.d[i] = 255 * Math.pow(g.d[i] / 255, gm);
  return o;
};

export const logTransform = (g: Gray): Gray => {
  const c = 255 / Math.log(256);
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < g.d.length; i++) o.d[i] = c * Math.log(1 + g.d[i]);
  return o;
};

// ---------------- spatial filtering ----------------
// Correlation with a (kw x kh) kernel, replicate border. Returns float values (not clipped).
function filterFloat(g: Gray, kernel: number[], kw: number, kh: number): Float32Array {
  const { w, h, d } = g;
  const out = new Float32Array(w * h);
  const rx = (kw - 1) >> 1, ry = (kh - 1) >> 1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = 0; j < kh; j++) {
        const yy = Math.min(h - 1, Math.max(0, y + j - ry));
        for (let i = 0; i < kw; i++) {
          const xx = Math.min(w - 1, Math.max(0, x + i - rx));
          s += d[yy * w + xx] * kernel[j * kw + i];
        }
      }
      out[y * w + x] = s;
    }
  }
  return out;
}

const toGray = (f: Float32Array, w: number, h: number): Gray => {
  const o = makeGray(w, h);
  for (let i = 0; i < f.length; i++) o.d[i] = f[i];
  return o;
};

export const meanFilter = (g: Gray, k: number): Gray =>
  toGray(filterFloat(g, new Array(k * k).fill(1 / (k * k)), k, k), g.w, g.h);

export const gaussianFilter = (g: Gray, k: number, sigmaIn: number): Gray => {
  const sigma = sigmaIn > 0 ? sigmaIn : 0.3 * ((k - 1) * 0.5 - 1) + 0.8; // same rule as OpenCV when sigma = 0
  const r = (k - 1) / 2;
  const kern1: number[] = [];
  let sum = 0;
  for (let i = 0; i < k; i++) { const v = Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)); kern1.push(v); sum += v; }
  const kern2: number[] = [];
  for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) kern2.push((kern1[j] / sum) * (kern1[i] / sum));
  return toGray(filterFloat(g, kern2, k, k), g.w, g.h);
};

export const medianFilter = (g: Gray, k: number): Gray => {
  const { w, h, d } = g;
  const o = makeGray(w, h);
  const r = (k - 1) >> 1;
  const win = new Uint8Array(k * k);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let n = 0;
      for (let j = -r; j <= r; j++) {
        const yy = Math.min(h - 1, Math.max(0, y + j));
        for (let i = -r; i <= r; i++) {
          const xx = Math.min(w - 1, Math.max(0, x + i));
          win[n++] = d[yy * w + xx];
        }
      }
      win.sort();
      o.d[y * w + x] = win[(n - 1) >> 1];
    }
  }
  return o;
};

// ---------------- sharpening ----------------
const MASK_4 = [0, -1, 0, -1, 5, -1, 0, -1, 0];
const MASK_8 = [-1, -1, -1, -1, 9, -1, -1, -1, -1];
const LAP = [0, 1, 0, 1, -4, 1, 0, 1, 0];

export type LapMode = "two" | "c4" | "c8";
export const laplacianSharpen = (g: Gray, mode: LapMode): Gray => {
  if (mode === "two") {
    const lap = filterFloat(g, LAP, 3, 3);
    const o = makeGray(g.w, g.h);
    for (let i = 0; i < g.d.length; i++) o.d[i] = g.d[i] - lap[i]; // g = f - Laplacian(f)
    return o;
  }
  return toGray(filterFloat(g, mode === "c4" ? MASK_4 : MASK_8, 3, 3), g.w, g.h);
};

export type SobelMode = "mag" | "gx" | "gy";
export const sobelEdges = (g: Gray, mode: SobelMode): Gray => {
  const gx = filterFloat(g, [-1, 0, 1, -2, 0, 2, -1, 0, 1], 3, 3);
  const gy = filterFloat(g, [-1, -2, -1, 0, 0, 0, 1, 2, 1], 3, 3);
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < o.d.length; i++) {
    o.d[i] = mode === "gx" ? Math.abs(gx[i]) : mode === "gy" ? Math.abs(gy[i]) : Math.abs(gx[i]) + Math.abs(gy[i]);
  }
  return o;
};

export const sobelSharpen = (g: Gray, alpha: number): Gray => {
  const e = sobelEdges(g, "mag");
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < o.d.length; i++) o.d[i] = g.d[i] + alpha * e.d[i];
  return o;
};

export const combinedPipeline = (g: Gray): Gray => {
  const blurred = gaussianFilter(g, 3, 0);
  const sharp = laplacianSharpen(blurred, "c4");
  return gamma(sharp, 0.7);
};

// ---------------- noise ----------------
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const saltPepper = (g: Gray, amount: number): Gray => {
  const r = rng(0);
  const o = { ...g, d: new Uint8ClampedArray(g.d) };
  for (let i = 0; i < o.d.length; i++) {
    const v = r();
    if (v < amount / 2) o.d[i] = 0;
    else if (v < amount) o.d[i] = 255;
  }
  return o;
};

export const gaussianNoise = (g: Gray, sigma: number): Gray => {
  const r = rng(0);
  const o = makeGray(g.w, g.h);
  for (let i = 0; i < o.d.length; i++) {
    const n = Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); // Box-Muller
    o.d[i] = g.d[i] + n * sigma;
  }
  return o;
};

// ---------------- built-in sample scene ----------------
export function sampleScene(kind: "scene" | "lowcontrast" | "dark"): Gray {
  const w = 360, h = 270;
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d")!;
  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, "#d8d8d8"); bg.addColorStop(1, "#6a6a6a");
  ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
  // "coins"
  const coins: [number, number, number, string][] = [
    [80, 80, 48, "#f2f2f2"], [190, 70, 38, "#a0a0a0"], [285, 95, 46, "#3a3a3a"],
    [110, 190, 42, "#2a2a2a"], [230, 195, 52, "#e6e6e6"],
  ];
  for (const [x, y, r, col] of coins) {
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
    ctx.lineWidth = 3; ctx.strokeStyle = "#111"; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, r * 0.6, 0, Math.PI * 2); ctx.lineWidth = 2; ctx.strokeStyle = "#777"; ctx.stroke();
  }
  ctx.fillStyle = "#000"; ctx.fillRect(15, 235, 330, 6);
  ctx.fillStyle = "#fff"; ctx.font = "bold 22px sans-serif"; ctx.fillText("DIP 409", 20, 30);
  ctx.fillStyle = "#222"; ctx.fillRect(300, 190, 40, 40);
  const g = fromImageData(ctx.getImageData(0, 0, w, h));
  if (kind === "lowcontrast") for (let i = 0; i < g.d.length; i++) g.d[i] = g.d[i] * 0.4 + 60;
  if (kind === "dark") for (let i = 0; i < g.d.length; i++) g.d[i] = g.d[i] * 0.3;
  return g;
}
