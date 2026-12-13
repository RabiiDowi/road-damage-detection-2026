// Final presentation generator (pptxgenjs). Numbers in tables are read from the evaluation JSON files;
// the few hard-coded chart values are checked against those files by verify_numbers.py.
// Run: NODE_PATH=<dir with pptxgenjs> node build_deck.js <output.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require("./apply_theme.js");

const REPO = path.resolve(__dirname, "../..");
const A = (f) => path.join(__dirname, "assets", f);
const OUT = process.argv[2] || path.join(__dirname, "deck.pptx");
const J = (p) => JSON.parse(fs.readFileSync(path.join(REPO, p), "utf8"));
const EV = J("outputs/evaluation/final_model/final_evaluation.json");
const LAT = J("outputs/evaluation/final_model/latency.json");
const SEV = J("outputs/evaluation/final_model/severity_check.json");
const XAI = J("outputs/evaluation/yolo11s_rdd_expanded640/xai_v2/summary.json");
const CONTENT = JSON.parse(fs.readFileSync(path.join(__dirname, "content.json"), "utf8"));

const THEME = {
  name: "Road Damage Asphalt",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2328", lt1: "FFFFFF", dk2: "4B5563", lt2: "F3F4F6",
    accent1: "E8730C", accent2: "0F766E", accent3: "2563EB", accent4: "9333EA", accent5: "DC2626", accent6: "9CA3AF",
    hlink: "0F766E", folHlink: "4B5563",
  },
};
const HEX = THEME.colors;
const CLS = { longitudinal_crack: "2563EB", transverse_crack: "9333EA", alligator_crack: "EA580C", pothole: "DC2626" };
const PRETTY = { longitudinal_crack: "Longitudinal crack", transverse_crack: "Transverse crack", alligator_crack: "Alligator crack", pothole: "Pothole", overall: "Overall" };
const f3 = (v) => v.toFixed(3);
const pct1 = (v) => (v * 100).toFixed(1) + "%";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Explainable Road Damage Detection: final presentation";
pres.subject = "Master's AI project, final presentation";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

// ---------- layouts ----------
const FOOT = "Explainable road damage detection  ·  calibrated YOLO11s + HiResCAM  ·  RDD2022";
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  objects: [
    { text: { text: FOOT, options: { x: 0.6, y: 7.02, w: 9, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.75, fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.55, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.7, w: 6.4, h: 1.7, fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.55, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
});

// ---------- helpers ----------
let sizes = {};
async function loadSizes() {
  for (const f of fs.readdirSync(path.join(__dirname, "assets"))) {
    if (/\.(png|jpg)$/.test(f)) { const m = await sharp(A(f)).metadata(); sizes[f] = [m.width, m.height]; }
  }
}
function img(slide, f, x, y, w, h, opts = {}) { // contain inside box, centred
  const [iw, ih] = sizes[f]; const r = Math.min(w / iw, h / ih); const ww = iw * r, hh = ih * r;
  const ox = opts.align === "left" ? x : x + (w - ww) / 2; const oy = opts.valign === "top" ? y : y + (h - hh) / 2;
  slide.addImage({ path: A(f), x: ox, y: oy, w: ww, h: hh, altText: opts.alt || f, objectName: opts.name || f,
    rounding: false, ...(opts.shadow ? { shadow: { type: "outer", color: "000000", opacity: 0.18, blur: 6, offset: 2, angle: 90 } } : {}) });
  return { x: ox, y: oy, w: ww, h: hh };
}
let iconCache = {};
async function icon(name, color = "FFFFFF") {
  const k = name + color; if (iconCache[k]) return iconCache[k];
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return (iconCache[k] = "image/png;base64," + buf.toString("base64"));
}
async function iconCircle(slide, name, x, y, d = 0.55, bg = HEX.accent1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg }, objectName: "icon-bg" });
  slide.addImage({ data: await icon(name), x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52, objectName: "icon-" + name, altText: name });
}
function pill(slide, text, x = 0.6, y = 0.27, dark = false) {
  const w = 0.32 + text.length * 0.085;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.28, rectRadius: 0.14, fill: { color: dark ? HEX.accent1 : "FDEBD9" }, line: { color: dark ? HEX.accent1 : "FDEBD9" }, objectName: "section-tag" });
  slide.addText(text, { x, y, w, h: 0.28, fontSize: 10, bold: true, color: dark ? C.background1 : "B4540A", align: "center", valign: "middle", margin: 0, isTextBox: true, charSpacing: 1 });
}
function card(slide, x, y, w, h, fill = HEX.lt2, name = "card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function text(slide, t, o) { slide.addText(t, { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", ...o }); }
function bullets(slide, items, o) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
    { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", ...o });
}
function caption(slide, t, o) { text(slide, t, { fontSize: 10.5, color: C.text2, italic: true, ...o }); }
function notes(slide, n) {
  const s = CONTENT.slides.find((x) => x.n === n);
  if (s) slide.addNotes(`${s.say}\n\nPoint to: ${s.point}\n\nTransition: ${s.transition}\n\n(about ${s.dur} s)`);
}
const SECTIONS = {};
function newSlide(master, section) {
  if (!SECTIONS[section]) { pres.addSection({ title: section }); SECTIONS[section] = 1; }
  return pres.addSlide({ masterName: master, sectionTitle: section });
}
const CHART_TXT = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: "4B5563", valAxisLabelColor: "4B5563", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, legendFontSize: 11, dataLabelFontSize: 10, dataLabelColor: "1F2328",
  valGridLine: { color: "E5E7EB", size: 0.75 }, catGridLine: { style: "none" }, catAxisLineShow: true, catAxisLineColor: "9CA3AF", valAxisLineShow: false };

(async () => {
  await loadSizes();
  const P = EV.pooled_CI_Japan_US, U = EV.unseen_China_MotorBike;
  const PO = P.final_operating_point.overall, UO = U.final_operating_point.overall;
  const fin = LAT.models["final (YOLO11s expanded640)"], old = LAT.models["deployed (YOLO11n full640)"];

  // 1 ---------- title ----------
  let s = newSlide("DARK", "Introduction");
  pill(s, "CSC 660  ·  LEBANESE AMERICAN UNIVERSITY", 0.7, 0.9, true);
  s.addText("Explainable Road Damage Detection", { placeholder: "title" });
  text(s, "Calibrated YOLO11s with per-detection HiResCAM explanations, apparent-severity estimates, maintenance suggestions and a web application",
    { x: 0.7, y: 3.55, w: 6.0, h: 1.1, fontSize: 18, color: "D1D5DB" });
  const chips = [["0.605", "mAP50, pooled 4-country test"], ["0.137 → 0.013", "calibration error (ECE)"], ["0.32 s", "per image, incl. explanations"]];
  const cw = [1.75, 2.35, 1.75]; let cx = 0.7;
  chips.forEach(([v, l], i) => {
    const x = cx; cx += cw[i] + 0.15;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.05, w: cw[i], h: 1.15, rectRadius: 0.08, fill: { color: "2D333B" }, line: { color: "2D333B" }, objectName: "stat-chip" });
    text(s, v, { x: x + 0.15, y: 5.15, w: cw[i] - 0.25, h: 0.5, fontSize: 20, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
    text(s, l, { x: x + 0.15, y: 5.65, w: cw[i] - 0.25, h: 0.5, fontSize: 11, color: "D1D5DB" });
  });
  img(s, "app_japan_det.jpg", 7.2, 1.35, 2.7, 2.7, { alt: "Final model detections on a held-out Japanese road image", shadow: true });
  img(s, "app_japan_heat2.jpg", 10.03, 1.35, 2.7, 2.7, { alt: "HiResCAM heatmap for the alligator crack detection", shadow: true });
  text(s, "Detections", { x: 7.2, y: 4.15, w: 2.7, h: 0.3, fontSize: 12, bold: true, color: C.background1 });
  text(s, "HiResCAM for #2 alligator crack", { x: 10.03, y: 4.15, w: 2.7, h: 0.3, fontSize: 12, bold: true, color: C.background1 });
  text(s, "Real output of the deployed model on a held-out Japan test image (never used for training).", { x: 7.2, y: 4.5, w: 5.53, h: 0.5, fontSize: 11, color: "9CA3AF", italic: true });
  text(s, [
    { text: "Rabih El Dawi", options: { fontSize: 18, bold: true, color: C.background1, breakLine: true } },
    { text: "CSC 660 – Artificial Intelligence: Principles and Techniques", options: { fontSize: 12, color: "D1D5DB", breakLine: true } },
    { text: "Instructor: Dr. Faisal Abu-Khzam", options: { fontSize: 12, color: "D1D5DB" } },
  ], { x: 7.2, y: 5.2, w: 5.53, h: 1.0, valign: "top", paraSpaceAfter: 3 });
  notes(s, 1);

  // 2 ---------- problem & objectives ----------
  s = newSlide("CONTENT", "Introduction");
  pill(s, "MOTIVATION");
  s.addText("Problem, objectives and research questions", { placeholder: "title" });
  text(s, "Why this matters", { x: 0.6, y: 1.65, w: 4.6, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
  bullets(s, [
    "Road inspection is mostly manual, slow and infrequent, while cracks and potholes grow between visits.",
    "Dashcam images are cheap and everywhere.",
    "A box alone is not enough: engineers need to know why the model flagged damage and how much to trust it.",
  ], { x: 0.6, y: 2.15, w: 4.6, h: 2.9, fontSize: 15 });
  const objs = [["FaSearch", "Detect", "4 damage types: longitudinal, transverse, alligator cracks and potholes"],
    ["FaEye", "Explain", "A HiResCAM heatmap for every single detection, tested for faithfulness"],
    ["FaBalanceScale", "Trust", "Calibrated confidence and a 'verify manually' flag"],
    ["FaMapMarkedAlt", "Deploy", "Web app: severity, maintenance advice, map and history"]];
  for (let i = 0; i < 4; i++) {
    const x = 5.6 + (i % 2) * 3.6, y = 1.65 + Math.floor(i / 2) * 1.75;
    card(s, x, y, 3.4, 1.55, HEX.lt2, "objective-card");
    await iconCircle(s, objs[i][0], x + 0.2, y + 0.22, 0.55);
    text(s, objs[i][1], { x: x + 0.9, y: y + 0.25, w: 2.3, h: 0.45, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
    text(s, objs[i][2], { x: x + 0.9, y: y + 0.7, w: 2.35, h: 0.8, fontSize: 13, color: C.text2 });
  }
  const rqs = [["RQ1", "Which data and training choices really improve detection, with sound statistics?"],
    ["RQ2", "How reliable are the confidence scores, and can calibration fix them?"],
    ["RQ3", "How well does the detector generalise to a country it has never seen?"]];
  rqs.forEach(([k, t], i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.4, w: 3.9, h: 1.3, rectRadius: 0.08, fill: { color: HEX.lt1 }, line: { color: "E5E7EB", width: 1 }, objectName: "rq-card" });
    text(s, k, { x: x + 0.2, y: 5.52, w: 1, h: 0.35, fontSize: 14, bold: true, color: C.accent1 });
    text(s, t, { x: x + 0.2, y: 5.85, w: 3.5, h: 0.8, fontSize: 14 });
  });
  notes(s, 2);

  // 3 ---------- data ----------
  s = newSlide("CONTENT", "Data and method");
  pill(s, "DATA");
  s.addText("RDD2022 data and leakage prevention", { placeholder: "title" });
  img(s, "dataset_examples.jpg", 0.6, 1.6, 4.75, 4.75, { align: "left", valign: "top", alt: "Four held-out test images with ground-truth damage boxes from Czech Republic, India, Japan and United States" });
  caption(s, "Held-out test images with their ground-truth boxes (one per training country).", { x: 0.6, y: 6.45, w: 4.8, h: 0.4 });
  const leg = [["longitudinal_crack", "Longitudinal (D00)"], ["transverse_crack", "Transverse (D10)"], ["alligator_crack", "Alligator (D20)"], ["pothole", "Pothole (D40)"]];
  leg.forEach(([k, l], i) => {
    const x = 5.75 + i * 1.75;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.65, w: 1.62, h: 0.42, rectRadius: 0.1, fill: { color: CLS[k] }, line: { color: CLS[k] }, objectName: "class-chip" });
    text(s, l, { x, y: 1.65, w: 1.62, h: 0.42, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
  });
  const th = (t, al = "left") => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, align: al } });
  const td = (t, o = {}) => ({ text: t, options: { align: "right", ...o } });
  const ROWS = [["Czech + India test", "in-domain", "452", "795"], ["Japan test", "in-domain", "1,271", "2,382"], ["United States test", "in-domain", "725", "1,671"]];
  s.addTable([
    [th("Fixed test set"), th("Role"), th("Images", "right"), th("Boxes", "right")],
    ...ROWS.map((r) => [{ text: r[0] }, { text: r[1], options: { color: HEX.dk2 } }, td(r[2]), td(r[3])]),
    [{ text: "Pooled in-domain test", options: { bold: true, fill: { color: "FDEBD9" } } }, { text: "final results", options: { bold: true, fill: { color: "FDEBD9" } } },
      td(P.n_images.toLocaleString("en-US"), { bold: true, fill: { color: "FDEBD9" } }), td(P.final_operating_point.overall.n_gt.toLocaleString("en-US"), { bold: true, fill: { color: "FDEBD9" } })],
    [{ text: "China MotorBike" }, { text: "unseen country", options: { color: HEX.accent2, bold: true } }, td(U.n_images.toLocaleString("en-US")), td(U.final_operating_point.overall.n_gt.toLocaleString("en-US"))],
  ], { x: 5.75, y: 2.3, w: 6.95, colW: [2.45, 1.8, 1.3, 1.4], fontSize: 13, fontFace: "Calibri", color: HEX.dk1, rowH: 0.36, border: { type: "solid", pt: 0.5, color: "E5E7EB" }, margin: [0.04, 0.1, 0.04, 0.1], objectName: "test-set-table" });
  card(s, 5.75, 4.62, 6.95, 2.1, HEX.lt2, "leakage-card");
  await iconCircle(s, "FaShieldAlt", 5.95, 4.8, 0.5, HEX.accent2);
  text(s, "Leakage prevention", { x: 6.6, y: 4.82, w: 5, h: 0.4, fontSize: 16, bold: true, fontFace: THEME.headFontFace });
  bullets(s, [
    "Splits made in blocks of 25 consecutive frames (70/15/15); automated tests: no block in two splits",
    "MD5 check: no test or validation image is byte-identical to any of the 12,793 training images",
    "China MotorBike never enters training, validation, calibration or selection",
  ], { x: 6.6, y: 5.27, w: 5.95, h: 1.4, fontSize: 13 });
  notes(s, 3);

  // 4 ---------- pipeline ----------
  s = newSlide("CONTENT", "Data and method");
  pill(s, "SYSTEM");
  s.addText("End-to-end system pipeline", { placeholder: "title" });
  const nodes = [["FaCamera", "Road photo", "upload or phone camera, optional GPS"], ["FaCrosshairs", "YOLO11s detection", "640 px, 4 classes, NMS 0.5"],
    ["FaSlidersH", "Calibration", "per-class Platt: score → probability correct"], ["FaRuler", "Severity + action", "apparent size rules → Low / Medium / High → maintenance advice"],
    ["FaDatabase", "Saved report", "SQLite + images, REST API (FastAPI)"]];
  const NW = 2.15, NG = 0.34, NY = 1.9;
  for (let i = 0; i < nodes.length; i++) {
    const x = 0.6 + i * (NW + NG); const hi = i === 1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: NY, w: NW, h: 1.75, rectRadius: 0.1, fill: { color: hi ? HEX.accent1 : HEX.lt2 }, line: { color: hi ? HEX.accent1 : HEX.lt2 }, objectName: "pipeline-node" });
    s.addImage({ data: await icon(nodes[i][0], hi ? "FFFFFF" : HEX.accent1), x: x + 0.2, y: NY + 0.2, w: 0.38, h: 0.38, objectName: "node-icon" });
    text(s, nodes[i][1], { x: x + 0.2, y: NY + 0.65, w: NW - 0.35, h: 0.4, fontSize: 15, bold: true, color: hi ? C.background1 : C.text1 });
    text(s, nodes[i][2], { x: x + 0.2, y: NY + 1.05, w: NW - 0.35, h: 0.65, fontSize: 11.5, color: hi ? C.background1 : C.text2 });
    if (i < nodes.length - 1) s.addShape(pres.shapes.LINE, { x: x + NW + 0.03, y: NY + 0.875, w: NG - 0.06, h: 0, line: { color: HEX.dk2, width: 2, endArrowType: "triangle" }, objectName: "arrow" });
  }
  // HiResCAM branch under detection, explanation flows into the saved report
  const bx = 0.6 + (NW + NG), by = 4.35;
  s.addShape(pres.shapes.LINE, { x: bx + NW / 2, y: NY + 1.75, w: 0, h: by - NY - 1.75, line: { color: HEX.dk2, width: 2, endArrowType: "triangle" }, objectName: "arrow" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y: by, w: NW, h: 1.2, rectRadius: 0.1, fill: { color: "E6F2F1" }, line: { color: "E6F2F1" }, objectName: "pipeline-node" });
  s.addImage({ data: await icon("FaFire", HEX.accent2), x: bx + 0.2, y: by + 0.18, w: 0.34, h: 0.34, objectName: "node-icon" });
  text(s, "HiResCAM", { x: bx + 0.65, y: by + 0.17, w: 1.4, h: 0.4, fontSize: 15, bold: true });
  text(s, "one heatmap per detection", { x: bx + 0.2, y: by + 0.65, w: NW - 0.3, h: 0.45, fontSize: 11.5, color: C.text2 });
  const sx = 0.6 + 4 * (NW + NG);
  const jx = sx + NW * 0.3, dx = sx + NW * 0.72;
  s.addShape(pres.shapes.LINE, { x: bx + NW + 0.03, y: by + 0.6, w: jx - (bx + NW + 0.03), h: 0, line: { color: HEX.dk2, width: 2 }, objectName: "arrow" });
  s.addShape(pres.shapes.LINE, { x: jx, y: NY + 1.78, w: 0, h: by + 0.6 - NY - 1.78, flipV: true, line: { color: HEX.dk2, width: 2, endArrowType: "triangle" }, objectName: "arrow" });
  text(s, "heatmaps", { x: jx - 1.05, y: by + 0.25, w: 1.0, h: 0.3, fontSize: 10.5, color: C.text2, align: "right", italic: true });
  // React views
  const vx = 7.45, vy = 5.65;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: vx, y: vy, w: 5.25, h: 1.05, rectRadius: 0.1, fill: { color: HEX.dk1 }, line: { color: HEX.dk1 }, objectName: "ui-node" });
  s.addImage({ data: await icon("FaDesktop", HEX.accent1), x: vx + 0.2, y: vy + 0.32, w: 0.4, h: 0.4, objectName: "node-icon" });
  text(s, "React web interface", { x: vx + 0.8, y: vy + 0.13, w: 4.3, h: 0.4, fontSize: 15, bold: true, color: C.background1 });
  text(s, "Dashboard · Analyze · Report · Map (Leaflet) · History · Model page", { x: vx + 0.8, y: vy + 0.53, w: 4.35, h: 0.4, fontSize: 12, color: "D1D5DB" });
  s.addShape(pres.shapes.LINE, { x: dx, y: NY + 1.78, w: 0, h: vy - NY - 1.78, line: { color: HEX.dk2, width: 2, endArrowType: "triangle" }, objectName: "arrow" });
  card(s, 0.6, 5.65, 3.95, 1.05, "FDEBD9", "timing-card");
  text(s, `${Math.round(fin.api_request_end_to_end.mean_ms)} ms`, { x: 0.8, y: 5.75, w: 1.6, h: 0.5, fontSize: 24, bold: true, color: "B4540A", fontFace: THEME.headFontFace });
  text(s, "per image, upload to saved report, incl. HiResCAM", { x: 2.3, y: 5.78, w: 2.15, h: 0.85, fontSize: 12, color: C.text1 });
  text(s, `model inference alone: ${Math.round(fin.inference_mps.mean_ms)} ms (Apple M1 GPU)`, { x: 0.8, y: 6.27, w: 3.6, h: 0.35, fontSize: 11, color: C.text2 });
  notes(s, 4);

  // 5 ---------- experiments ----------
  s = newSlide("CONTENT", "Experiments and results");
  pill(s, "EXPERIMENTS");
  s.addText("Controlled experiments: what improved the model", { placeholder: "title" });
  // mAP50 per fixed test set; seed means where several seeds (values from the report tables; checked by verify_numbers.py)
  const stages = ["Baseline recipe (CI only)", "Full640 + RFS (CI only)", "+ Japan data (B1, 3 seeds)", "+ US data (B2, 2 seeds)", "YOLO11s (C1, 2 seeds)"];
  const PROG = {
    "Czech+India test (452 img)": [0.364, 0.424, 0.470, 0.491, 0.495],
    "Japan test (1,271 img)": [0.135, 0.110, 0.542, 0.549, 0.568],
    "US test (725 img)": [0.191, 0.167, 0.447, 0.596, 0.633],
    "China MotorBike (1,977 img, unseen)": [0.022, 0.038, 0.215, 0.251, 0.277],
  };
  s.addChart(pres.charts.BAR, Object.entries(PROG).map(([name, values]) => ({ name, labels: stages, values })), {
    x: 0.5, y: 1.55, w: 8.0, h: 4.75, barDir: "col", barGapWidthPct: 60, chartColors: ["374151", "0F766E", "E8730C", "B8BCC4"],
    showLegend: true, legendPos: "t", valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 8, showValAxisTitle: true, valAxisTitle: "mAP50", valAxisTitleFontSize: 11, valAxisTitleColor: "4B5563",
    ...CHART_TXT, dataLabelFontSize: 8, catAxisLabelFontSize: 10.5, objectName: "progression-chart", altText: "mAP50 per fixed test set across development stages",
  });
  caption(s, "Each colour is always the same test images, so compare along one colour only. The US test was unseen before '+ US data'; China MotorBike is never trained on. Seed means where there are several seeds.", { x: 0.6, y: 6.35, w: 7.9, h: 0.6 });
  const finds = [["+ Japanese data", "+0.069 mAP50 [+0.041, +0.096]", "on Czech+India vs a matched-recipe control (A6); far better transfer to unseen countries"],
    ["+ US data", "+0.150 [+0.100, +0.191]", "on the US test (B2 − B1); no regression on the other test sets"],
    ["YOLO11s vs YOLO11n", "+0.014 [+0.003, +0.024]", "on the 4-country validation set (C1 − B2)"]];
  finds.forEach(([h, v, d], i) => {
    const y = 1.65 + i * 1.5;
    card(s, 8.85, y, 3.85, 1.35, HEX.lt2, "finding-card");
    text(s, h, { x: 9.05, y: y + 0.1, w: 3.5, h: 0.35, fontSize: 13, bold: true, color: C.text2 });
    text(s, v, { x: 9.05, y: y + 0.42, w: 3.5, h: 0.4, fontSize: 17, bold: true, color: "B4540A", fontFace: THEME.headFontFace });
    text(s, d, { x: 9.05, y: y + 0.82, w: 3.55, h: 0.5, fontSize: 11.5, color: C.text2 });
  });
  caption(s, "14 training runs on free Kaggle T4 GPUs. Paired bootstrap over 25-frame groups, 95% CI.", { x: 8.85, y: 6.2, w: 3.85, h: 0.6 });
  notes(s, 5);

  // 6 ---------- selection ----------
  s = newSlide("CONTENT", "Experiments and results");
  pill(s, "MODEL SELECTION");
  s.addText("YOLO11 and final model selection", { placeholder: "title" });
  const runs = ["B1 s0", "B1 s1", "B1 s2", "B2 s0", "B2 s1", "B3 (768 px)", "C1 s0", "C1 s1"];
  const nVals = [0.544, 0.539, 0.539, 0.593, 0.592, 0.604, 0, 0];
  const sVals = [0, 0, 0, 0, 0, 0, 0.606, 0.613];
  s.addChart(pres.charts.BAR, [{ name: "YOLO11n", labels: runs, values: nVals }, { name: "YOLO11s", labels: runs, values: sVals }], {
    x: 0.5, y: 1.55, w: 7.3, h: 4.6, barDir: "col", barGrouping: "stacked", barGapWidthPct: 45, chartColors: ["9CA3AF", "E8730C"],
    valAxisMinVal: 0.5, valAxisMaxVal: 0.63, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "t",
    showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0.000;;;", dataLabelColor: "FFFFFF", showValAxisTitle: true, valAxisTitle: "validation mAP50 (val_b2)", valAxisTitleFontSize: 11, valAxisTitleColor: "4B5563",
    ...CHART_TXT, dataLabelColor: "FFFFFF", objectName: "selection-chart", altText: "Validation mAP50 of all candidate runs",
  });
  caption(s, "Validation set val_b2: Czech + India + Japan + US validation, 2,544 images. Value axis starts at 0.50 to show the differences. B1 has no US training data.", { x: 0.6, y: 6.2, w: 7.2, h: 0.6 });
  card(s, 8.15, 1.6, 4.55, 2.55, HEX.lt2, "yolo-card");
  text(s, "YOLO11 at a glance", { x: 8.35, y: 1.72, w: 4.1, h: 0.4, fontSize: 16, bold: true, fontFace: THEME.headFontFace });
  bullets(s, ["One-stage, anchor-free detector, COCO-pretrained", "Backbone C3k2 + SPPF + C2PSA attention; 3-scale neck; decoupled head",
    `YOLO11s: ${fin.parameters_M} M parameters, ${fin.GFLOPs_640} GFLOPs (YOLO11n: ${old.parameters_M} M, ${old.GFLOPs_640} GFLOPs)`,
    "Training: 640 px, 80 epochs (patience 20), batch 16, SGD with cosine LR, repeat-factor sampling"],
    { x: 8.35, y: 2.15, w: 4.2, h: 1.95, fontSize: 13 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.15, y: 4.35, w: 4.55, h: 2.35, rectRadius: 0.08, fill: { color: HEX.lt1 }, line: { color: HEX.accent1, width: 1.5 }, objectName: "rule-card" });
  text(s, "Selection rule, written before the last results", { x: 8.35, y: 4.47, w: 4.2, h: 0.4, fontSize: 14, bold: true, color: "B4540A" });
  bullets(s, ["Highest val_b2 mAP50; gaps < 0.005 broken by mAP50:95", "Test sets and China MotorBike not used", "Selected: YOLO11s, seed 1 (val mAP50 0.613)"],
    { x: 8.35, y: 4.9, w: 4.2, h: 1.7, fontSize: 13 });
  notes(s, 6);

  // 7 ---------- final results ----------
  s = newSlide("CONTENT", "Experiments and results");
  pill(s, "FINAL RESULTS");
  s.addText("Final results and unseen-country generalisation", { placeholder: "title" });
  const kp = [[f3(PO.AP50), "mAP50"], [f3(PO.F1), `F1  [${f3(P.ci_before.overall.F1[0])}, ${f3(P.ci_before.overall.F1[1])}]`], [f3(PO.AP50_95), "mAP50:95"]];
  kp.forEach(([v, l], i) => {
    const x = 0.6 + i * 2.5;
    card(s, x, 1.6, 2.3, 1.05, HEX.lt2, "kpi");
    text(s, v, { x: x + 0.2, y: 1.66, w: 2, h: 0.55, fontSize: 26, bold: true, color: "B4540A", fontFace: THEME.headFontFace });
    text(s, l, { x: x + 0.2, y: 2.2, w: 2.05, h: 0.35, fontSize: 12, color: C.text2 });
  });
  const ord = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole", "overall"];
  const FR = P.final_operating_point, CI = P.ci_before;
  s.addTable([
    ["Damage type", "GT boxes", "Precision", "Recall", "F1 [95% CI]", "AP50", "AP50:95"].map((t, i) => th(t, i ? "right" : "left")),
    ...ord.map((k) => {
      const r = FR[k]; const b = k === "overall"; const o = b ? { bold: true, fill: { color: "FDEBD9" } } : {};
      return [{ text: PRETTY[k], options: { ...o, color: b ? HEX.dk1 : CLS[k], bold: true } }, td(r.n_gt.toLocaleString("en-US"), o), td(f3(r.P), o), td(f3(r.R), o),
        td(`${f3(r.F1)} [${f3(CI[k].F1[0])}, ${f3(CI[k].F1[1])}]`, o), td(f3(r.AP50), o), td(f3(r.AP50_95), o)];
    }),
  ], { x: 0.6, y: 2.9, w: 7.5, colW: [1.7, 0.85, 0.85, 0.72, 1.85, 0.68, 0.85], fontSize: 12.5, fontFace: "Calibri", color: HEX.dk1, rowH: 0.42, border: { type: "solid", pt: 0.5, color: "E5E7EB" }, margin: [0.04, 0.08, 0.04, 0.08], objectName: "per-class-table" });
  caption(s, `Pooled Czech + India + Japan + US test: ${P.n_images.toLocaleString("en-US")} images, counts summed over all images (not averaged over countries). TP = same class, IoU ≥ 0.5, deployed threshold 0.25. 95% CI: bootstrap over 25-frame groups.`, { x: 0.6, y: 5.75, w: 7.5, h: 0.75 });
  card(s, 8.35, 1.6, 4.35, 5.1, HEX.lt2, "generalisation-card");
  text(s, "Unseen country: recall collapses", { x: 8.55, y: 1.72, w: 4, h: 0.4, fontSize: 16, bold: true, fontFace: THEME.headFontFace });
  const met = ["Precision", "Recall", "F1", "mAP50"];
  s.addChart(pres.charts.BAR, [
    { name: "Pooled in-domain test", labels: met, values: [PO.P, PO.R, PO.F1, PO.AP50] },
    { name: "China MotorBike (unseen)", labels: met, values: [UO.P, UO.R, UO.F1, UO.AP50] }], {
    x: 8.45, y: 2.15, w: 4.15, h: 3.45, barDir: "col", barGapWidthPct: 50, chartColors: ["374151", "E8730C"], showLegend: true, legendPos: "t",
    valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    ...CHART_TXT, legendFontSize: 10, objectName: "generalisation-chart", altText: "In-domain versus China MotorBike precision, recall, F1 and mAP50",
  });
  text(s, `China MotorBike: ${U.n_images.toLocaleString("en-US")} images. Pothole precision there is only ${f3(U.final_operating_point.pothole.P)}: most pothole detections are false positives.`,
    { x: 8.55, y: 5.7, w: 4.0, h: 0.9, fontSize: 12.5, color: C.text1 });
  notes(s, 7);

  // 8 ---------- calibration ----------
  s = newSlide("CONTENT", "Experiments and results");
  pill(s, "CONFIDENCE");
  s.addText("Confidence calibration", { placeholder: "title" });
  img(s, "reliability.png", 0.5, 1.55, 8.0, 3.8, { align: "left", valign: "top", alt: "Reliability diagrams: raw scores above the diagonal, calibrated scores on the diagonal in-domain" });
  caption(s, "Reliability diagrams on held-out test data: bins of 10% confidence (≥ 10 detections), fraction of detections that are correct.", { x: 0.6, y: 5.42, w: 7.8, h: 0.35 });
  const ucp = U.final_operating_point.pothole;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.85, w: 7.8, h: 0.85, rectRadius: 0.08, fill: { color: HEX.lt1 }, line: { color: HEX.accent5, width: 1.25 }, objectName: "caveat-card" });
  await iconCircle(s, "FaExclamationTriangle", 0.78, 6.0, 0.5, HEX.accent5);
  text(s, `Out of domain (China MotorBike): ECE ${f3(UO.ECE_raw)} → ${f3(UO.ECE_cal)} overall, but potholes become more over-confident (${f3(ucp.ECE_raw)} → ${f3(ucp.ECE_cal)}).`,
    { x: 1.45, y: 5.98, w: 6.8, h: 0.6, fontSize: 13, valign: "middle" });
  card(s, 8.85, 1.6, 3.85, 1.45, "FDEBD9", "ece-card");
  text(s, `${f3(PO.ECE_raw)} → ${f3(PO.ECE_cal)}`, { x: 9.05, y: 1.7, w: 3.5, h: 0.6, fontSize: 28, bold: true, color: "B4540A", fontFace: THEME.headFontFace });
  text(s, "expected calibration error on the pooled test (raw → calibrated)", { x: 9.05, y: 2.3, w: 3.5, h: 0.65, fontSize: 12, color: C.text1 });
  const SEL = EV.selection; const fl = SEV.flag;
  bullets(s, [
    "Per-class Platt scaling, fitted on validation only; chosen by 5-fold grouped CV (Brier)",
    "Monotone per class: same detections, same mAP; only the shown number changes",
    `Per-class thresholds gave no CV gain (F1 ${SEL.threshold_cv.per_class.F1_overall.toFixed(4)} vs ${SEL.threshold_cv["default_0.25"].F1_overall.toFixed(4)}), so 0.25 is kept`,
    `'Verify manually' below 0.50 calibrated: precision ${fl.flagged.observed_precision.toFixed(2)} flagged vs ${fl.unflagged.observed_precision.toFixed(2)} unflagged`,
  ], { x: 8.85, y: 3.3, w: 3.85, h: 3.4, fontSize: 13.5 });
  notes(s, 8);

  // 9 ---------- HiResCAM ----------
  s = newSlide("CONTENT", "Experiments and results");
  pill(s, "EXPLAINABILITY");
  s.addText("HiResCAM explanations and faithfulness test", { placeholder: "title" });
  img(s, "app_cm_heat1.jpg", 0.6, 1.6, 2.75, 2.75, { alt: "HiResCAM heatmap for alligator crack on a China MotorBike image" });
  img(s, "app_cm_heat2.jpg", 3.5, 1.6, 2.75, 2.75, { alt: "HiResCAM heatmap for transverse crack on the same image" });
  text(s, "#1 Alligator crack, 90%", { x: 0.6, y: 4.42, w: 2.75, h: 0.3, fontSize: 12, bold: true });
  text(s, "#2 Transverse crack, 84%", { x: 3.5, y: 4.42, w: 2.75, h: 0.3, fontSize: 12, bold: true });
  caption(s, "One heatmap per detection, unseen China MotorBike image (real app output).", { x: 0.6, y: 4.72, w: 5.7, h: 0.3 });
  card(s, 0.6, 5.15, 5.65, 1.55, HEX.lt2, "method-card");
  text(s, [
    { text: "How it works  ", options: { bold: true, color: HEX.dk1 } },
    { text: "Gradient of the detection's own class score at its box × feature maps, element by element, summed over channels. Grad-CAM averages the gradients over space first, which blurs where the evidence is.", options: { color: HEX.dk2 } },
  ], { x: 0.8, y: 5.27, w: 5.3, h: 1.35, fontSize: 13 });
  img(s, "xai_deletion.png", 6.55, 1.5, 6.2, 3.6, { alt: "Deletion curves: HiResCAM removes the detection score faster than matched random pixels" });
  const g1 = XAI.means["gradcam@0.01"].region_score_rel_drop.mean, m1 = XAI.means["random_matched@0.01"].region_score_rel_drop.mean;
  const pr = XAI.paired_gradcam_minus_control["vs_random_matched@0.01"].region_score_rel_drop;
  card(s, 6.6, 5.15, 6.1, 1.55, "FDEBD9", "xai-result");
  text(s, `${pct1(g1)} vs ${pct1(m1)}`, { x: 6.8, y: 5.23, w: 3.0, h: 0.55, fontSize: 24, bold: true, color: "B4540A", fontFace: THEME.headFontFace });
  text(s, "score drop after removing the top 1% of pixels: HiResCAM vs matched random", { x: 6.8, y: 5.8, w: 2.9, h: 0.8, fontSize: 11.5, color: C.text1 });
  text(s, [
    { text: `+${(pr.mean_diff * 100).toFixed(1)} pp [${(pr.ci95[0] * 100).toFixed(1)}, ${(pr.ci95[1] * 100).toFixed(1)}], p = 1.4×10⁻¹¹`, options: { bold: true, breakLine: true } },
    { text: `${XAI.detections} detections, ${XAI.images} test images · ${pct1(XAI.means["gradcam@0.01"].gone_deployed.mean)} of detections disappear · ${(XAI.heatmap_mass_in_box_mean * 100).toFixed(0)}% of heat inside the box`, options: { color: HEX.dk2 } },
  ], { x: 9.85, y: 5.28, w: 2.75, h: 1.35, fontSize: 11.5 });
  notes(s, 9);

  // 10 ---------- severity ----------
  s = newSlide("CONTENT", "Experiments and results");
  pill(s, "SEVERITY AND ACTION");
  s.addText("Apparent severity and maintenance recommendations", { placeholder: "title" });
  const steps = [["FaRuler", "1  Measure apparent size", "Potholes and alligator cracks: box area / road region. Linear cracks: length / road width or height."],
    ["FaChartBar", "2  Compare with training data", "Below p50 → Low · p50–p85 → Medium · above p85 → High (percentiles of the annotated boxes)."],
    ["FaLayerGroup", "3  Escalate clusters", "One level up when ≥ 2 other defects lie within a quarter of the image diagonal."]];
  for (let i = 0; i < 3; i++) {
    const y = 1.65 + i * 1.32;
    card(s, 0.6, y, 5.3, 1.17, HEX.lt2, "step-card");
    await iconCircle(s, steps[i][0], 0.8, y + 0.3, 0.55);
    text(s, steps[i][1], { x: 1.55, y: y + 0.12, w: 4.2, h: 0.35, fontSize: 15, bold: true });
    text(s, steps[i][2], { x: 1.55, y: y + 0.47, w: 4.2, h: 0.65, fontSize: 12.5, color: C.text2 });
  }
  const sa = SEV.severity_agreement_pred_vs_gt_box.overall;
  card(s, 0.6, 5.7, 5.3, 1.0, "FDEBD9", "severity-check");
  text(s, pct1(sa.exact), { x: 0.8, y: 5.8, w: 1.4, h: 0.55, fontSize: 24, bold: true, color: "B4540A", fontFace: THEME.headFontFace });
  text(s, `same level from the predicted box as from the true box (correct detections); ${pct1(sa.within_one_level)} within one level`, { x: 2.15, y: 5.8, w: 3.6, h: 0.85, fontSize: 12, color: C.text1 });
  const R = (t) => ({ text: t, options: { fontSize: 12 } });
  s.addTable([
    [th("Damage"), th("Low"), th("Medium"), th("High")],
    [{ text: "Pothole", options: { bold: true, color: CLS.pothole } }, R("Monitor; minor patching"), R("Localised asphalt patching"), R("Urgent patching + base-layer inspection")],
    [{ text: "Linear crack", options: { bold: true, color: CLS.longitudinal_crack } }, R("Crack sealing"), R("Sealing + condition inspection"), R("Consider resurfacing; structural check")],
    [{ text: "Alligator crack", options: { bold: true, color: CLS.alligator_crack } }, R("Seal and monitor"), R("Partial-depth patching + drainage check"), R("Full-depth repair or resurfacing")],
  ], { x: 6.3, y: 1.65, w: 6.4, colW: [1.45, 1.5, 1.7, 1.75], fontSize: 13, fontFace: "Calibri", color: HEX.dk1, rowH: 0.75, valign: "middle", border: { type: "solid", pt: 0.5, color: "E5E7EB" }, margin: [0.05, 0.08, 0.05, 0.08], objectName: "recommendation-table" });
  bullets(s, [`Every one of the ${SEV.detections.toLocaleString("en-US")} test detections received a class rule (${SEV.fallback_recommendations} fallbacks)`,
    "'Apparent' severity: image size relative to the dataset, no depth or camera calibration; the app shows a disclaimer"],
    { x: 6.3, y: 5.0, w: 6.4, h: 1.7, fontSize: 13 });
  notes(s, 10);

  // 11 ---------- application ----------
  s = newSlide("CONTENT", "Application");
  pill(s, "APPLICATION");
  s.addText("The application: FastAPI + React", { placeholder: "title" });
  const shots = [["ui_dashboard.jpg", "Dashboard: statistics over all reports"], ["ui_report_japan.jpg", "Report: original, detections, HiResCAM; calibrated + raw confidence"],
    ["ui_map.jpg", "Map: reports by GPS, coloured by severity"], ["ui_performance.jpg", "Model page: measured results, fingerprint-verified"]];
  shots.forEach(([f, cap], i) => {
    const x = 0.6 + (i % 2) * 6.2, y = 1.55 + Math.floor(i / 2) * 2.72;
    const b = img(s, f, x, y, 5.9, 2.25, { alt: cap, shadow: true });
    text(s, cap, { x, y: y + 2.3, w: 5.9, h: 0.3, fontSize: 12, bold: true, align: "center" });
  });
  notes(s, 11);

  // 12 ---------- demo ----------
  s = newSlide("DARK", "Application");
  pill(s, "LIVE DEMONSTRATION", 0.7, 0.9, true);
  s.addText("Live demo", { placeholder: "title" });
  text(s, "http://localhost:8000", { x: 0.7, y: 3.0, w: 6, h: 0.5, fontSize: 22, color: C.accent1, bold: true });
  text(s, "Started with one command:  ./start.sh", { x: 0.7, y: 3.55, w: 6, h: 0.4, fontSize: 15, color: "D1D5DB" });
  text(s, "Demo images: held-out test images in submission/2_PRESENTATION_DAY/demo_images. Backup: screenshots on slide 17.", { x: 0.7, y: 5.6, w: 5.6, h: 0.7, fontSize: 12, color: "9CA3AF", italic: true });
  const demo = ["Analyze an unseen China MotorBike image", "Read boxes, calibrated vs raw confidence, severity and action", "Open the HiResCAM heatmap of one detection",
    "See the report on the map; filter the history", "Model page: fingerprint-verified measured results"];
  demo.forEach((t, i) => {
    const y = 1.35 + i * 1.02;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.2, y, w: 5.5, h: 0.84, rectRadius: 0.08, fill: { color: "2D333B" }, line: { color: "2D333B" }, objectName: "demo-step" });
    s.addShape(pres.shapes.OVAL, { x: 7.38, y: y + 0.17, w: 0.5, h: 0.5, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 }, objectName: "step-number" });
    text(s, String(i + 1), { x: 7.38, y: y + 0.17, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, t, { x: 8.1, y: y + 0.1, w: 4.45, h: 0.64, fontSize: 15, color: C.background1, valign: "middle" });
  });
  notes(s, 12);

  // 13 ---------- limitations ----------
  s = newSlide("CONTENT", "Conclusion");
  pill(s, "LIMITATIONS");
  s.addText("Limitations and future work", { placeholder: "title" });
  card(s, 0.6, 1.6, 6.85, 5.1, HEX.lt2, "limitations-card");
  await iconCircle(s, "FaExclamationTriangle", 0.85, 1.8, 0.55, HEX.accent5);
  text(s, "Limitations", { x: 1.6, y: 1.85, w: 4, h: 0.45, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
  bullets(s, [
    "Early recipe decisions (Sessions 1–2) looked at test results, so test numbers are slightly optimistic; final selection used validation only",
    "Few seeds (1–3 per experiment); bootstrap CIs do not cover training randomness",
    "Weak transfer to a new country; calibration does not transfer for potholes",
    "Severity = relative image size, thresholds from Czech+India annotations; not a physical measurement",
    "Noisy, inconsistent RDD2022 labels; explanation test on 40 Czech+India images only",
  ], { x: 0.85, y: 2.55, w: 6.4, h: 4.1, fontSize: 15.5 });
  card(s, 7.75, 1.6, 4.95, 5.1, "E6F2F1", "future-card");
  await iconCircle(s, "FaRoad", 8.0, 1.8, 0.55, HEX.accent2);
  text(s, "Future work", { x: 8.75, y: 1.85, w: 3.5, h: 0.45, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
  bullets(s, ["Label a small set of images from the target region (data gave the largest gains)", "Small-object head (P2) or tiled inference for thin cracks and small potholes",
    "Severity calibrated against measured damage", "Re-check calibration per deployment region"], { x: 8.0, y: 2.55, w: 4.5, h: 4.1, fontSize: 15.5 });
  notes(s, 13);

  // 14 ---------- conclusion ----------
  s = newSlide("DARK", "Conclusion");
  pill(s, "CONCLUSION", 0.7, 0.9, true);
  s.addText("Conclusion", { placeholder: "title" });
  const take = [["FaDatabase", "More diverse data mattered most", "+ Japan: +0.069 mAP50 vs matched control; + US: +0.150 on the US test (RQ1)"],
    ["FaCrosshairs", `${f3(PO.AP50)} mAP50 · ${f3(PO.F1)} F1`, `on ${P.n_images.toLocaleString("en-US")} four-country test images; recall drops to ${f3(UO.R)} in an unseen country (RQ3)`],
    ["FaBalanceScale", `Honest confidence: ECE ${f3(PO.ECE_raw)} → ${f3(PO.ECE_cal)}`, "calibrated on validation only; same detections (RQ2)"],
    ["FaEye", `Faithful explanations: ${pct1(g1)} vs ${pct1(m1)}`, "score drop, top 1% HiResCAM pixels vs matched random"],
    ["FaDesktop", "A usable application", `${Math.round(fin.api_request_end_to_end.mean_ms)} ms per image with map, history and verified model page`]];
  for (let i = 0; i < take.length; i++) {
    const y = 1.3 + i * 1.05;
    await iconCircle(s, take[i][0], 6.9, y + 0.12, 0.6);
    text(s, take[i][1], { x: 7.7, y, w: 5.1, h: 0.42, fontSize: 17, bold: true, color: C.background1 });
    text(s, take[i][2], { x: 7.7, y: y + 0.42, w: 5.1, h: 0.5, fontSize: 12.5, color: "D1D5DB" });
  }
  text(s, "Thank you. Questions?", { x: 0.7, y: 3.6, w: 5.6, h: 0.7, fontSize: 26, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  notes(s, 14);

  // 15 ---------- references ----------
  s = newSlide("CONTENT", "Conclusion");
  pill(s, "REFERENCES");
  s.addText("References", { placeholder: "title" });
  const refs = [
    "Arya, D. et al. RDD2022: A multi-national image dataset for automatic road damage detection. arXiv:2209.08538, 2022.",
    "Jocher, G., Qiu, J. Ultralytics YOLO11, 2024. github.com/ultralytics/ultralytics",
    "Feng, C. et al. TOOD: Task-aligned one-stage object detection. ICCV 2021.",
    "Gupta, A., Dollár, P., Girshick, R. LVIS: A dataset for large vocabulary instance segmentation (repeat-factor sampling). CVPR 2019.",
    "Efron, B., Tibshirani, R. An Introduction to the Bootstrap. Chapman & Hall, 1993.",
    "Guo, C. et al. On calibration of modern neural networks. ICML 2017.",
    "Platt, J. Probabilistic outputs for support vector machines. Advances in Large Margin Classifiers, 1999.",
    "Zadrozny, B., Elkan, C. Transforming classifier scores into accurate multiclass probability estimates. KDD 2002.",
    "Küppers, F. et al. Multivariate confidence calibration for object detection. CVPR Workshops 2020.",
    "Brier, G. W. Verification of forecasts expressed in terms of probability. Monthly Weather Review, 1950.",
    "Draelos, R., Carin, L. Use HiResCAM instead of Grad-CAM for faithful explanations of CNNs. arXiv:2011.08891, 2020.",
    "Selvaraju, R. et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV 2017.",
    "Muhammad, M. B., Yeasin, M. Eigen-CAM: Class activation map using principal components. IJCNN 2020.",
    "Petsiuk, V., Das, A., Saenko, K. RISE: Randomized input sampling for explanation of black-box models. BMVC 2018.",
  ];
  [refs.slice(0, 7), refs.slice(7)].forEach((col, c) => {
    s.addText(col.map((t, i) => ({ text: t, options: { breakLine: i < col.length - 1, paraSpaceAfter: 8 } })),
      { x: 0.6 + c * 6.15, y: 1.6, w: 5.95, h: 5.2, fontSize: 12, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  });

  // 16 ---------- backup: operating points & speed ----------
  s = newSlide("CONTENT", "Backup");
  pill(s, "BACKUP");
  s.addText("Backup: operating points and cost", { placeholder: "title" });
  const opr = [["Default 0.25 (deployed)", P.before_default_0_25 || P["before_default_0.25"], "0.25 / 0.25 / 0.25 / 0.25"],
    ["Validation-optimised per class", P.after_optimised_candidate, "0.25 / 0.28 / 0.25 / 0.18"],
    ["Precision ≥ 0.70 target (not deployed)", P.supplementary_precision70, "0.35 / 0.36 / 0.25 / 0.38"]];
  s.addTable([
    ["Operating point (pooled test)", "Thresholds L / T / A / P", "TP", "FP", "FN", "P", "R", "F1"].map((t, i) => th(t, i > 1 ? "right" : "left")),
    ...opr.map(([l, d, t], i) => { const o = d.overall; const b = i === 0 ? { bold: true, fill: { color: "FDEBD9" } } : {};
      return [{ text: l, options: b }, { text: t, options: b }, td(o.tp.toLocaleString("en-US"), b), td(o.fp.toLocaleString("en-US"), b), td(o.fn.toLocaleString("en-US"), b), td(f3(o.P), b), td(f3(o.R), b), td(f3(o.F1), b)]; }),
  ], { x: 0.6, y: 1.65, w: 12.1, colW: [3.4, 2.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.1], fontSize: 13, fontFace: "Calibri", color: HEX.dk1, rowH: 0.42, border: { type: "solid", pt: 0.5, color: "E5E7EB" }, margin: [0.04, 0.08, 0.04, 0.08], objectName: "operating-points" });
  caption(s, `Thresholds fitted on validation. Out-of-fold F1 in 5-fold grouped CV on validation: default ${SEL.threshold_cv["default_0.25"].F1_overall.toFixed(4)}, per class ${SEL.threshold_cv.per_class.F1_overall.toFixed(4)}, global ${SEL.threshold_cv.global.F1_overall.toFixed(4)}.`, { x: 0.6, y: 3.45, w: 12.1, h: 0.4 });
  const lrow = (l, k) => [{ text: l }, td(fin[k].mean_ms.toFixed(1)), td(old[k].mean_ms.toFixed(1))];
  s.addTable([
    [th(`Cost on ${LAT.machine} (mean ms per image)`), th("YOLO11s (final)", "right"), th("YOLO11n (previous)", "right")],
    lrow("Model inference, Apple GPU (MPS)", "inference_mps"), lrow("Model inference, CPU only", "inference_cpu"), lrow("Detection + severity + recommendation", "pipeline_without_xai_mps"),
    lrow("… plus HiResCAM explanations", "pipeline_with_xai_mps"), lrow("Full app request (upload → saved report)", "api_request_end_to_end"),
    [{ text: "File size / parameters / GFLOPs" }, td(`${fin.file_mb} MB / ${fin.parameters_M} M / ${fin.GFLOPs_640}`), td(`${old.file_mb} MB / ${old.parameters_M} M / ${old.GFLOPs_640}`)],
  ], { x: 0.6, y: 4.0, w: 9.0, colW: [4.6, 2.2, 2.2], fontSize: 13, fontFace: "Calibri", color: HEX.dk1, rowH: 0.36, border: { type: "solid", pt: 0.5, color: "E5E7EB" }, margin: [0.04, 0.08, 0.04, 0.08], objectName: "latency-table" });

  // 17 ---------- backup: screenshots ----------
  s = newSlide("CONTENT", "Backup");
  pill(s, "BACKUP");
  s.addText("Backup: demo screenshots", { placeholder: "title" });
  img(s, "ui_report_japan.jpg", 0.6, 1.55, 8.6, 4.95, { align: "left", alt: "Report page for a Japanese test image with three detections", shadow: true });
  img(s, "ui_mobile.jpg", 9.75, 1.55, 2.95, 4.95, { alt: "The same report on a phone-sized screen", shadow: true });
  caption(s, "Report for held-out image Japan_001338 (desktop) and the same report on a phone.", { x: 0.6, y: 6.6, w: 9, h: 0.3 });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
