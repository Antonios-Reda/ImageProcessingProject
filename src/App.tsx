import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import * as ops from "./lib/imageOps";
import type { Gray } from "./lib/imageOps";
import notebookRaw from "../project/DIP_Project.ipynb?raw";
import readmeRaw from "../project/README.md?raw";
import explainRaw from "../project/1_Code_Explanation_Line_by_Line.md?raw";
import runRaw from "../project/2_How_To_Run.md?raw";

/* ------------------------------------------------------------------ */
/* Operation registry (same categories / names as the notebook GUI)    */
/* ------------------------------------------------------------------ */
const CATEGORIES: Record<string, string[]> = {
  "Point Operations": ["Negative", "Brightness", "Contrast Stretching", "Thresholding", "Gamma Correction", "Log Transform"],
  "Smoothing Filters": ["Mean (Average) Filter", "Gaussian Filter", "Median Filter"],
  "Sharpening Filters": ["Laplacian Sharpening", "Sobel Edge Detection", "Sobel Sharpening"],
  "Combined Pipeline": ["Blur + Sharpen + Gamma"],
};

const INFO: Record<string, string> = {
  Negative: "s = 255 − r. Inverts the image: dark becomes bright and bright becomes dark. No information is lost.",
  Brightness: "s = r + C. Positive C brightens, negative C darkens. Values outside 0–255 are clipped, so detail is lost in saturated areas.",
  "Contrast Stretching": "s = (r − low) · 255 / (high − low). Widens the histogram to the full 0–255 range. 'Clip %' ignores extreme pixels at both ends.",
  Thresholding: "s = 255 if r > T else 0. Produces a binary image (object vs background). A lower T gives more white pixels.",
  "Gamma Correction": "s = 255 · (r/255)^γ. γ < 1 brightens, γ = 1 keeps the image, γ > 1 darkens.",
  "Log Transform": "s = c · log(1 + r). Expands dark values and compresses bright ones, which makes shadows visible.",
  "Mean (Average) Filter": "Replaces each pixel by the average of its k × k neighbours. Reduces noise but blurs edges; a bigger kernel means more blur.",
  "Gaussian Filter": "Weighted average with a bell-shaped kernel. Smoother and more natural than the mean filter; best for Gaussian noise.",
  "Median Filter": "Replaces each pixel by the median of its neighbours (non-linear). Removes salt & pepper noise and keeps edges sharp.",
  "Laplacian Sharpening": "2nd derivative. g = f − Laplacian(f), or one-step composite masks. The 8-neighbour mask is the strongest and also amplifies noise.",
  "Sobel Edge Detection": "1st derivative. |Gx| shows vertical edges, |Gy| horizontal edges, and |Gx| + |Gy| all edges.",
  "Sobel Sharpening": "g = f + α · |∇f|. Adds the Sobel edges back to the original image to strengthen boundaries.",
  "Blur + Sharpen + Gamma": "Three steps: Gaussian 3×3 (reduce noise) → composite Laplacian (sharpen) → gamma 0.7 (brighten details).",
};

interface P {
  c: number; clip: number; thresh: number; gamma: number; ksize: number; sigma: number;
  lap: ops.LapMode; sobel: ops.SobelMode; alpha: number;
}
const DEFAULT_P: P = { c: 50, clip: 2, thresh: 120, gamma: 0.5, ksize: 5, sigma: 0, lap: "two", sobel: "mag", alpha: 1 };

const PARAMS: Record<string, (keyof P)[]> = {
  Brightness: ["c"], "Contrast Stretching": ["clip"], Thresholding: ["thresh"], "Gamma Correction": ["gamma"],
  "Mean (Average) Filter": ["ksize"], "Gaussian Filter": ["ksize", "sigma"], "Median Filter": ["ksize"],
  "Laplacian Sharpening": ["lap"], "Sobel Edge Detection": ["sobel"], "Sobel Sharpening": ["alpha"],
};

function runOp(g: Gray, op: string, p: P): Gray {
  switch (op) {
    case "Negative": return ops.negative(g);
    case "Brightness": return ops.brightness(g, p.c);
    case "Contrast Stretching": return ops.contrastStretch(g, p.clip);
    case "Thresholding": return ops.threshold(g, p.thresh);
    case "Gamma Correction": return ops.gamma(g, p.gamma);
    case "Log Transform": return ops.logTransform(g);
    case "Mean (Average) Filter": return ops.meanFilter(g, p.ksize);
    case "Gaussian Filter": return ops.gaussianFilter(g, p.ksize, p.sigma);
    case "Median Filter": return ops.medianFilter(g, p.ksize);
    case "Laplacian Sharpening": return ops.laplacianSharpen(g, p.lap);
    case "Sobel Edge Detection": return ops.sobelEdges(g, p.sobel);
    case "Sobel Sharpening": return ops.sobelSharpen(g, p.alpha);
    default: return ops.combinedPipeline(g);
  }
}

/* ------------------------------------------------------------------ */
/* Small canvas components                                             */
/* ------------------------------------------------------------------ */
function GrayCanvas({ img, className = "" }: { img: Gray; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    c.width = img.w; c.height = img.h;
    const ctx = c.getContext("2d")!;
    const out = ctx.createImageData(img.w, img.h);
    for (let i = 0; i < img.d.length; i++) {
      const v = img.d[i];
      out.data[i * 4] = v; out.data[i * 4 + 1] = v; out.data[i * 4 + 2] = v; out.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
  }, [img]);
  return <canvas ref={ref} className={`w-full h-auto rounded-md bg-black ${className}`} />;
}

function HistCanvas({ img, color = "#64748b" }: { img: Gray; color?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    const W = 520, H = 200, L = 46, B = 34, T = 10, R = 10;
    c.width = W; c.height = H;
    const ctx = c.getContext("2d")!;
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
    const hist = ops.histogram(img);
    const max = Math.max(...hist, 1);
    const pw = (W - L - R) / 256, ph = H - T - B;
    ctx.fillStyle = color;
    hist.forEach((v, i) => ctx.fillRect(L + i * pw, T + ph - (v / max) * ph, Math.max(pw, 1), (v / max) * ph));
    ctx.strokeStyle = "#334155"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, T + ph); ctx.lineTo(W - R, T + ph); ctx.stroke();
    ctx.fillStyle = "#334155"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
    [0, 64, 128, 192, 255].forEach((t) => ctx.fillText(String(t), L + t * pw, T + ph + 14));
    ctx.fillText("Intensity (0–255)", L + (W - L - R) / 2, H - 4);
    ctx.textAlign = "right";
    ctx.fillText(String(max), L - 4, T + 8);
    ctx.fillText("0", L - 4, T + ph);
    ctx.save(); ctx.translate(11, T + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center";
    ctx.fillText("Frequency", 0, 0); ctx.restore();
  }, [img, color]);
  return <canvas ref={ref} className="w-full h-auto rounded-md border border-slate-200" />;
}

function Slider(props: { label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void }) {
  return (
    <label className="block text-sm">
      <div className="flex justify-between text-slate-600 mb-1">
        <span>{props.label}</span><span className="font-mono text-indigo-600">{props.value}</span>
      </div>
      <input type="range" className="w-full accent-indigo-600" min={props.min} max={props.max} step={props.step ?? 1}
        value={props.value} onChange={(e) => props.onChange(Number(e.target.value))} />
    </label>
  );
}

const selectCls = "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500";

/* ------------------------------------------------------------------ */
/* Live demo (GUI)                                                     */
/* ------------------------------------------------------------------ */
function Demo() {
  const [sample, setSample] = useState<"scene" | "lowcontrast" | "dark">("scene");
  const [uploaded, setUploaded] = useState<Gray | null>(null);
  const [noise, setNoise] = useState<"None" | "Salt & Pepper" | "Gaussian Noise">("None");
  const [noiseStrength, setNoiseStrength] = useState(0.3);
  const [category, setCategory] = useState("Point Operations");
  const [op, setOp] = useState("Negative");
  const [p, setP] = useState<P>(DEFAULT_P);
  const [showHist, setShowHist] = useState(true);
  const [compare, setCompare] = useState(false);
  const [fileName, setFileName] = useState("");

  const base = useMemo(() => uploaded ?? ops.sampleScene(sample), [uploaded, sample]);
  const input = useMemo(() => {
    if (noise === "Salt & Pepper") return ops.saltPepper(base, noiseStrength * 0.3);
    if (noise === "Gaussian Noise") return ops.gaussianNoise(base, noiseStrength * 80);
    return base;
  }, [base, noise, noiseStrength]);

  const result = useMemo(() => runOp(input, op, p), [input, op, p]);
  const compareAll = useMemo(
    () => (compare ? CATEGORIES[category].map((o) => ({ name: o, img: runOp(input, o, p) })) : []),
    [compare, category, input, p],
  );
  const sb = ops.stats(input), sa = ops.stats(result);
  const set = <K extends keyof P>(k: K, v: P[K]) => setP((old) => ({ ...old, [k]: v }));

  const onFile = (f: File | undefined) => {
    if (!f) return;
    const url = URL.createObjectURL(f);
    const im = new Image();
    im.onload = () => {
      const s = Math.min(1, 420 / Math.max(im.width, im.height));
      const c = document.createElement("canvas");
      c.width = Math.round(im.width * s); c.height = Math.round(im.height * s);
      const ctx = c.getContext("2d")!;
      ctx.drawImage(im, 0, 0, c.width, c.height);
      setUploaded(ops.fromImageData(ctx.getImageData(0, 0, c.width, c.height)));
      setFileName(f.name);
      URL.revokeObjectURL(url);
    };
    im.src = url;
  };

  const maxK = op === "Median Filter" ? 9 : 15;
  const shown = PARAMS[op] ?? [];

  return (
    <div className="grid lg:grid-cols-[340px_1fr] gap-6">
      {/* Controls */}
      <aside className="space-y-5 bg-white rounded-2xl shadow-sm border border-slate-200 p-5 h-fit">
        <section className="space-y-2">
          <h3 className="font-semibold text-slate-800">1. Load image</h3>
          <select className={selectCls} value={uploaded ? "upload" : sample}
            onChange={(e) => { setUploaded(null); setFileName(""); setSample(e.target.value as typeof sample); }}>
            <option value="scene">Sample: coins scene</option>
            <option value="lowcontrast">Sample: low-contrast scene</option>
            <option value="dark">Sample: dark scene</option>
            {uploaded && <option value="upload">Uploaded: {fileName}</option>}
          </select>
          <label className="block w-full text-center cursor-pointer rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-medium py-2 transition">
            ⬆ Upload image
            <input type="file" accept="image/*" className="hidden" onChange={(e) => onFile(e.target.files?.[0])} />
          </label>
          <p className="text-xs text-slate-500">The image is converted to grayscale and resized (max 420 px).</p>
        </section>

        <section className="space-y-2">
          <h3 className="font-semibold text-slate-800">2. Add noise (to test smoothing)</h3>
          <select className={selectCls} value={noise} onChange={(e) => setNoise(e.target.value as typeof noise)}>
            <option>None</option><option>Salt & Pepper</option><option>Gaussian Noise</option>
          </select>
          {noise !== "None" && <Slider label="Noise strength" value={noiseStrength} min={0.05} max={1} step={0.05} onChange={setNoiseStrength} />}
        </section>

        <section className="space-y-3">
          <h3 className="font-semibold text-slate-800">3. Operation</h3>
          <select className={selectCls} value={category}
            onChange={(e) => { setCategory(e.target.value); setOp(CATEGORIES[e.target.value][0]); }}>
            {Object.keys(CATEGORIES).map((c) => <option key={c}>{c}</option>)}
          </select>
          <select className={selectCls} value={op} onChange={(e) => setOp(e.target.value)}>
            {CATEGORIES[category].map((o) => <option key={o}>{o}</option>)}
          </select>
          {shown.includes("c") && <Slider label="Brightness C" value={p.c} min={-100} max={100} onChange={(v) => set("c", v)} />}
          {shown.includes("clip") && <Slider label="Clip % (tails)" value={p.clip} min={0} max={20} step={0.5} onChange={(v) => set("clip", v)} />}
          {shown.includes("thresh") && <Slider label="Threshold T" value={p.thresh} min={0} max={255} onChange={(v) => set("thresh", v)} />}
          {shown.includes("gamma") && <Slider label="Gamma" value={p.gamma} min={0.1} max={3} step={0.1} onChange={(v) => set("gamma", v)} />}
          {shown.includes("ksize") && <Slider label="Kernel size (odd)" value={Math.min(p.ksize, maxK)} min={3} max={maxK} step={2} onChange={(v) => set("ksize", v)} />}
          {shown.includes("sigma") && <Slider label="Sigma (0 = auto)" value={p.sigma} min={0} max={10} step={0.5} onChange={(v) => set("sigma", v)} />}
          {shown.includes("alpha") && <Slider label="Strength α" value={p.alpha} min={0} max={3} step={0.1} onChange={(v) => set("alpha", v)} />}
          {shown.includes("lap") && (
            <select className={selectCls} value={p.lap} onChange={(e) => set("lap", e.target.value as ops.LapMode)}>
              <option value="two">Two-step: f − Laplacian</option>
              <option value="c4">Composite 4-neighbour (centre 5)</option>
              <option value="c8">Composite 8-neighbour (centre 9)</option>
            </select>
          )}
          {shown.includes("sobel") && (
            <select className={selectCls} value={p.sobel} onChange={(e) => set("sobel", e.target.value as ops.SobelMode)}>
              <option value="mag">Magnitude |Gx| + |Gy|</option>
              <option value="gx">|Gx| (vertical edges)</option>
              <option value="gy">|Gy| (horizontal edges)</option>
            </select>
          )}
        </section>

        <section className="space-y-2">
          <h3 className="font-semibold text-slate-800">4. Display</h3>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={showHist} onChange={(e) => setShowHist(e.target.checked)} /> Show histograms</label>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> Compare all in category</label>
          <button onClick={() => setP(DEFAULT_P)} className="w-full rounded-lg border border-amber-400 text-amber-700 hover:bg-amber-50 text-sm py-2">⟲ Reset sliders</button>
        </section>
      </aside>

      {/* Results */}
      <div className="space-y-4">
        <div className="rounded-xl bg-indigo-50 border-l-4 border-indigo-500 px-4 py-3 text-sm text-slate-700">
          <b>{op}:</b> {INFO[op]}
        </div>

        {compare ? (
          <div className="bg-white rounded-2xl border border-slate-200 p-4">
            <h3 className="font-semibold mb-3 text-slate-800">Comparison — {category}</h3>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
              <figure><GrayCanvas img={input} /><figcaption className="text-center text-sm mt-1 font-medium">BEFORE (input)</figcaption></figure>
              {compareAll.map((r) => (
                <figure key={r.name}><GrayCanvas img={r.img} /><figcaption className="text-center text-sm mt-1">{r.name}</figcaption></figure>
              ))}
            </div>
          </div>
        ) : (
          <div className="bg-white rounded-2xl border border-slate-200 p-4">
            <div className="grid md:grid-cols-2 gap-4">
              <div>
                <h3 className="text-center font-semibold text-slate-700 mb-2">BEFORE (input)</h3>
                <GrayCanvas img={input} />
                {showHist && <div className="mt-3"><HistCanvas img={input} /><p className="text-xs text-center text-slate-500 mt-1">Histogram: before</p></div>}
              </div>
              <div>
                <h3 className="text-center font-semibold text-indigo-700 mb-2">AFTER: {op}</h3>
                <GrayCanvas img={result} />
                {showHist && <div className="mt-3"><HistCanvas img={result} color="#4f46e5" /><p className="text-xs text-center text-slate-500 mt-1">Histogram: after</p></div>}
              </div>
            </div>
            <p className="mt-4 text-xs text-slate-600 font-mono bg-slate-50 rounded-lg p-2">
              Size {input.w}×{input.h} | Before min/max/mean = {sb.min}/{sb.max}/{sb.mean.toFixed(0)} | After min/max/mean = {sa.min}/{sa.max}/{sa.mean.toFixed(0)}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Documentation tab                                                   */
/* ------------------------------------------------------------------ */
const DOCS = [
  { id: "explain", title: "1 · Line-by-line explanation", file: "1_Code_Explanation_Line_by_Line.md", text: explainRaw },
  { id: "run", title: "2 · How to run", file: "2_How_To_Run.md", text: runRaw },
  { id: "readme", title: "3 · README", file: "README.md", text: readmeRaw },
];

function download(name: string, text: string, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}

const auto = { dir: "auto" as const };
const mdComponents = {
  p: (props: object) => <p {...props} {...auto} />,
  li: (props: object) => <li {...props} {...auto} />,
  h1: (props: object) => <h1 {...props} {...auto} />,
  h2: (props: object) => <h2 {...props} {...auto} />,
  h3: (props: object) => <h3 {...props} {...auto} />,
  blockquote: (props: object) => <blockquote {...props} {...auto} />,
  table: (props: object) => <div className="overflow-x-auto"><table {...props} /></div>,
};

function Docs() {
  const [id, setId] = useState("explain");
  const doc = DOCS.find((d) => d.id === id)!;
  return (
    <div className="space-y-4">
      <div className="bg-white rounded-2xl border border-slate-200 p-5 flex flex-wrap items-center gap-3">
        <div className="flex-1 min-w-60">
          <h3 className="font-semibold text-slate-800">Project files</h3>
          <p className="text-sm text-slate-500">Download the notebook and the three documentation files, or read them below.</p>
        </div>
        <button onClick={() => download("DIP_Project.ipynb", notebookRaw, "application/json")}
          className="rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-sm px-4 py-2">⬇ DIP_Project.ipynb</button>
        {DOCS.map((d) => (
          <button key={d.id} onClick={() => download(d.file, d.text)}
            className="rounded-lg border border-slate-300 hover:bg-slate-50 text-sm px-3 py-2">⬇ {d.file}</button>
        ))}
        <button onClick={() => download("requirements.txt", "numpy\nopencv-python\nmatplotlib\nscikit-image\nipywidgets\nnotebook\n")}
          className="rounded-lg border border-slate-300 hover:bg-slate-50 text-sm px-3 py-2">⬇ requirements.txt</button>
      </div>

      <div className="flex gap-2 flex-wrap">
        {DOCS.map((d) => (
          <button key={d.id} onClick={() => setId(d.id)}
            className={`px-4 py-2 rounded-full text-sm font-medium border transition ${id === d.id ? "bg-indigo-600 text-white border-indigo-600" : "bg-white text-slate-700 border-slate-300 hover:bg-slate-50"}`}>
            {d.title}
          </button>
        ))}
      </div>

      <article className="prose-doc bg-white rounded-2xl border border-slate-200 p-6 md:p-8">
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents}>{doc.text}</ReactMarkdown>
      </article>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Overview tab                                                        */
/* ------------------------------------------------------------------ */
function Overview({ go }: { go: (t: string) => void }) {
  const cards = [
    { t: "A. Point operations", n: "6", d: "Negative · Brightness · Contrast stretching · Thresholding · Gamma · Log", c: "from-sky-500 to-indigo-500" },
    { t: "B1. Smoothing filters", n: "3", d: "Mean (Average) · Gaussian · Median — with Salt & Pepper / Gaussian noise", c: "from-emerald-500 to-teal-500" },
    { t: "B2. Sharpening filters", n: "3", d: "Laplacian (2-step, 4- and 8-neighbour) · Sobel edges · Sobel sharpening", c: "from-orange-500 to-rose-500" },
    { t: "C. GUI", n: "✓", d: "Load image · choose operation · Before | After · Compare · Save · Reset", c: "from-fuchsia-500 to-purple-600" },
  ];
  return (
    <div className="space-y-8">
      <div className="grid sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {cards.map((c) => (
          <div key={c.t} className={`rounded-2xl p-5 text-white bg-gradient-to-br ${c.c} shadow`}>
            <div className="text-4xl font-bold">{c.n}</div>
            <div className="font-semibold mt-1">{c.t}</div>
            <p className="text-sm opacity-90 mt-2">{c.d}</p>
          </div>
        ))}
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-2xl border border-slate-200 p-6">
          <h3 className="text-lg font-semibold mb-3">Notebook outline</h3>
          <ol className="space-y-2 text-sm text-slate-700">
            {[
              ["Part 0", "Environment setup & helper functions"],
              ["Part 1", "Sample images; point vs local vs global operations"],
              ["Part 2", "Point operations (formula, before/after, histograms, comparison)"],
              ["Part 3", "Smoothing filters, noise models, MSE / PSNR comparison"],
              ["Part 4", "Derivatives, Laplacian, Sobel, combined pipeline"],
              ["Part 5", "Interactive GUI built with ipywidgets"],
              ["Part 6", "Final analysis & conclusions"],
            ].map(([a, b]) => (
              <li key={a} className="flex gap-3"><span className="font-mono text-indigo-600 w-14 shrink-0">{a}</span><span>{b}</span></li>
            ))}
          </ol>
        </div>
        <div className="bg-slate-900 text-slate-100 rounded-2xl p-6">
          <h3 className="text-lg font-semibold mb-3">Run the notebook</h3>
          <pre className="text-sm overflow-x-auto leading-relaxed"><code>{`pip install -r requirements.txt
jupyter notebook
# open DIP_Project.ipynb
# Kernel → Restart & Run All
# scroll to  Part 5 — Interactive GUI`}</code></pre>
          <div className="mt-4 flex gap-3 flex-wrap">
            <button onClick={() => go("demo")} className="rounded-lg bg-indigo-500 hover:bg-indigo-400 px-4 py-2 text-sm font-medium">Try the live demo</button>
            <button onClick={() => go("docs")} className="rounded-lg border border-slate-500 hover:bg-slate-800 px-4 py-2 text-sm">Open documentation</button>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
export default function App() {
  const [tab, setTab] = useState("overview");
  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "demo", label: "Live demo" },
    { id: "docs", label: "Notebook & docs" },
  ];
  return (
    <div className="min-h-screen bg-slate-100 text-slate-800">
      <header className="bg-gradient-to-r from-slate-900 via-indigo-900 to-slate-900 text-white">
        <div className="max-w-7xl mx-auto px-5 py-8">
          <p className="text-indigo-300 text-sm font-medium tracking-wide">SAD 409 · DIGITAL IMAGE PROCESSING</p>
          <h1 className="text-3xl md:text-4xl font-bold mt-1">Image Processing Pipeline with GUI</h1>
          <p className="text-slate-300 mt-2 max-w-3xl">Point operations and spatial filtering (smoothing & sharpening) — a Jupyter Notebook project, with an in-browser demo of the same operations.</p>
          <nav className="mt-6 flex gap-2 flex-wrap">
            {tabs.map((t) => (
              <button key={t.id} onClick={() => setTab(t.id)}
                className={`px-4 py-2 rounded-full text-sm font-medium transition ${tab === t.id ? "bg-white text-slate-900" : "bg-white/10 hover:bg-white/20"}`}>
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="max-w-7xl mx-auto px-5 py-8">
        {tab === "overview" && <Overview go={setTab} />}
        {tab === "demo" && <Demo />}
        {tab === "docs" && <Docs />}
      </main>
      <footer className="text-center text-xs text-slate-500 pb-8">Python · NumPy · OpenCV · Matplotlib · ipywidgets</footer>
    </div>
  );
}
