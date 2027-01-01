// Build the manuscript (make_component_prediction.docx) from numbers.json, pubmed_refs.json and the figure PNGs.
// Run: python collect_numbers.py && NODE_PATH=./node_modules node build_manuscript.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, PageNumber, Footer, Table, TableRow,
  TableCell, WidthType, ShadingType, BorderStyle, ImageRun, LevelFormat, PageBreak,
} = require("docx");

const HERE = __dirname;
const FIG = path.join(HERE, "..", "figures");
const N = JSON.parse(fs.readFileSync(path.join(HERE, "numbers.json"), "utf8"));
const PM = JSON.parse(fs.readFileSync(path.join(HERE, "refs", "pubmed_refs.json"), "utf8"));
const TITLE = "Component-Based Prediction of Major Adverse Kidney Events Across Definitions after Acute Kidney Injury in Intensive Care: A Retrospective Multicohort Study";

// ------------------------------------------------------------------ references ----------------------------------
const REFS = {
  maeda: "38801518", smart: "29485925", billings: "25343828", step: "30336845", adqi: "28239173", hoste: "26162677",
  kdigo: "22890468", ckdepi: "34554658", coresh: "24892770", neyra: "35868537", orakle: "40420108", wang: "37218683",
  luo: "39752664", steegen: "27694465", mimic: "36596836", inspire: "38906912", tripod: "38626948", achilles: "31842878",
  hierarchy: "26772608", janssen: "18083464", vergouwe: "27891652", debray: "25179855", finlayson: "34260843",
  agniel: "29712648", siew: "22158435", riley: "38224968", csaki: "28869251", csaki2: "37355415",
  martin: "33107066", rileyss: "34031906",
};
for (const k of Object.keys(REFS)) { if (!PM[REFS[k]]) throw new Error("reference not fetched: " + k); REFS[k] = PM[REFS[k]]; }
REFS.reprodicu = "CUB-CORR. reprodICU: harmonisation of international intensive care databases. GitHub. Accessed December 2026. https://github.com/CUB-CORR/reprodICU";
REFS.lydersen = "Lydersen S, Fagerland MW, Laake P. Recommended tests for association in 2×2 tables. Stat Med. 2009;28(7):1159-75. PMID: 19170020.";
const order = [];
function cite(keys) {
  const nums = keys.map((k) => {
    if (!REFS[k]) throw new Error("unknown reference " + k);
    if (!order.includes(k)) order.push(k);
    return order.indexOf(k) + 1;
  }).sort((a, b) => a - b);
  const out = [];
  for (let i = 0; i < nums.length; i++) {
    let j = i;
    while (j + 1 < nums.length && nums[j + 1] === nums[j] + 1) j++;
    out.push(j - i >= 2 ? `${nums[i]}–${nums[j]}` : j > i ? `${nums[i]},${nums[j]}` : `${nums[i]}`);
    i = j;
  }
  return out.join(",");
}

// ------------------------------------------------------------------ number helpers --------------------------------
const z0 = (x, d) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x);
const f = (x, d = 3) => (x === null || x === undefined ? "NA" : (z0(x, d) < 0 ? "−" : "") + Math.abs(Number(x)).toFixed(d));
const sg = (x, d = 3) => (z0(x, d) >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const n0 = (x) => Number(x).toLocaleString("en-US");
const ci = (lo, hi, d = 3) => `${f(lo, d)} to ${f(hi, d)}`;
const get = (arr, cond) => {
  const r = arr.find((o) => Object.entries(cond).every(([k, v]) => o[k] === v));
  if (!r) throw new Error("missing " + JSON.stringify(cond));
  return r;
};
const DEFS = ["D1 MAKE30-SMART", "D2 MAKE30 cr1.5x", "D3 MAKE30 eGFR-25%", "D4 MAKE-discharge", "D5 MAKE90",
  "D6 MAKE90 complete-case", "D7 MAKE30-SMART back-calc"];
const FL = N.flow, FC = N.flow_cr, FI = N.flow_ins;
const nPrim = FL["analysed (alive, no KRT and in hospital at t0 + 24 h)"];
const nDev = FL["development (admission year <= 2016)"], nTest = FL["test (>= 2017)"];
const nCoh = FL["first ICU stays with AKI (all diagnoses; existing cohort)"];
const nHar = FC["analysed (alive, no KRT and in hospital at t0 + 24 h)"];
const nHarDev = FC["development (admission year <= 2016)"], nHarTest = FC["test (>= 2017)"];
const nIns = FI["analysed (alive, no KRT and in hospital at t0 + 24 h)"];
const nInsStays = FI["ICU stays after surgery (INSPIRE)"];
const rate = (d) => get(N.named_rates, { definition: d });
const own = (l, t) => get(N.own, { learner: l, target: t });
const CN = (l, d) => get(N.comp_named, { learner: l, definition: d });
const EN = (fit, l, d) => get(N.ext_named, { fit, learner: l, definition: d });
const SH = (l, d) => get(N.comp_share, { learner: l, definition: d });
const CR = (l, d, k) => get(N.comprecal_named, { learner: l, definition: d, kind: k });
const CRM = (l, k) => get(N.comprecal_mv, { learner: l, kind: k });
const range = (arr, key) => [Math.min(...arr.map((r) => r[key])), Math.max(...arr.map((r) => r[key]))];
const ownG = DEFS.map((d) => own("GBM", d)), ownL = DEFS.map((d) => own("LR", d));
const cnG = DEFS.map((d) => CN("GBM", d)), cnL = DEFS.map((d) => CN("LR", d));
const exG = DEFS.map((d) => EN("external", "GBM", d)), exL = DEFS.map((d) => EN("external", "LR", d));
const inG = DEFS.map((d) => EN("internal", "GBM", d)), inL = DEFS.map((d) => EN("internal", "LR", d));
const T1 = (row, col) => get(N.table1, { Characteristic: row })[col];
const K = { none: "assembled, none", death: "assembled, death-only (3)", comp: "assembled, per-component (33)",
  ded0: "dedicated, none", ded: "dedicated, per-definition intercept (216)" };
const crG = DEFS.map((d) => CR("GBM", d, K.comp)), crL = DEFS.map((d) => CR("LR", d, K.comp));
const crGd = DEFS.map((d) => CR("GBM", d, K.death));
const passCR = (arr) => arr.filter((r) => Math.abs(r.cal_int) <= 0.2 && r.d_auroc >= -0.02).length;
const cmG = N.comp_mv.GBM, cmL = N.comp_mv.LR;
const xG = N.cross.GBM, xL = N.cross.LR;
const eMG = N.ext_mv["external|GBM"], eML = N.ext_mv["external|LR"], iMG = N.ext_mv["internal|GBM"], iML = N.ext_mv["internal|LR"];
const exPassG = exG.filter((r) => r.passed).length, exPassL = exL.filter((r) => r.passed).length;
const inPassG = inG.filter((r) => r.passed).length, inPassL = inL.filter((r) => r.passed).length;
const cnPassG = cnG.filter((r) => r.passed).length, cnPassL = cnL.filter((r) => r.passed).length;
const ES = (subset, fit, l, d) => get(N.ext_sens, { subset, fit, learner: l, definition: d });
const nCap = get(N.ext_sens, { subset: "no capped creatinine", fit: "external", learner: "GBM", definition: "D1" }).n_subset;
const nCTS = get(N.ext_sens, { subset: "cardiothoracic surgery", fit: "external", learner: "GBM", definition: "D1" }).n_subset;
const capG = DEFS.map((d) => ES("no capped creatinine", "external", "GBM", d.slice(0, 2)));
const ctsG = DEFS.map((d) => ES("cardiothoracic surgery", "external", "GBM", d.slice(0, 2)));
const othG = DEFS.map((d) => ES("other surgery", "external", "GBM", d.slice(0, 2)));
const origG = DEFS.map((d) => ES("all INSPIRE", "orig", "GBM", d.slice(0, 2)));
const ri = N.recal_int.GBM;
const B = N.bin;
const shareE = (l, d) => get(N.ext_share, { fit: "external", learner: l, definition: d });

// ------------------------------------------------------------------ docx helpers ----------------------------------
const FONT = "Arial";
function runs(text, base = {}) {
  const out = [];
  const re = /\[\[c:([^\]]+)\]\]|\^([^^]+)\^|\*\*([^*]+)\*\*|_([^_]+)_/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) {
      const seg = text.slice(last, m.index);
      out.push(new TextRun({ text: m[1] ? seg.replace(/\s+$/, "") : seg, font: FONT, ...base }));
    }
    if (m[1]) out.push(new TextRun({ text: cite(m[1].split(",").map((s) => s.trim())), superScript: true, font: FONT, ...base }));
    else if (m[2]) out.push(new TextRun({ text: m[2], superScript: true, font: FONT, ...base }));
    else if (m[3]) out.push(new TextRun({ text: m[3], bold: true, font: FONT, ...base }));
    else if (m[4]) out.push(new TextRun({ text: m[4], italics: true, font: FONT, ...base }));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const WORDS = { main: 0, abstract: 0 };
let counting = false;
const wc = (t) => t.replace(/\[\[c:[^\]]+\]\]/g, "").split(/\s+/).filter(Boolean).length;
function P(text, opts = {}) {
  if (counting) WORDS.main += wc(text);
  return new Paragraph({ children: runs(text, opts.run || {}), spacing: { after: 160, line: 360 },
    alignment: opts.align || AlignmentType.JUSTIFIED, ...(opts.para || {}) });
}
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })], spacing: { before: 360, after: 160 } });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })], spacing: { before: 240, after: 120 } });
function abs(head, text) {
  WORDS.abstract += wc(head) + wc(text);
  return new Paragraph({ children: [new TextRun({ text: head + ": ", bold: true, font: FONT }), ...runs(text)],
    spacing: { after: 120, line: 320 }, alignment: AlignmentType.JUSTIFIED });
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, fs = 16) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (txt, w, head, first) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: "D5E8F0", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ children: runs(String(txt), { size: fs, bold: head }),
      alignment: first ? AlignmentType.LEFT : AlignmentType.CENTER })],
  });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true, i === 0)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, i === 0)) }))] });
}
const caption = (t) => new Paragraph({ children: runs(t, { size: 20 }), spacing: { before: 80, after: 280, line: 280 }, alignment: AlignmentType.JUSTIFIED });
const tnote = (t) => new Paragraph({ children: runs(t, { size: 16 }), spacing: { before: 60, after: 280 }, alignment: AlignmentType.JUSTIFIED });
function image(file, widthIn = 6.5) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const W = Math.round(widthIn * 96);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: W, height: Math.round(W * h / w) } })] });
}

// ------------------------------------------------------------------ content ---------------------------------------
const ch = [];
ch.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: TITLE, bold: true, size: 32, font: FONT })] }));
ch.push(P("**Authors:** [to be completed]", { align: AlignmentType.LEFT }));
ch.push(P("**Affiliations:** [to be completed]", { align: AlignmentType.LEFT }));
ch.push(P("**Corresponding author:** [to be completed]", { align: AlignmentType.LEFT }));
ch.push(P("**Running title:** One prediction model for many MAKE definitions", { align: AlignmentType.LEFT }));

// ---- revision helpers ----
const TR = (l, u, noD6 = false) => (noD6 ? N.transfer_noD6 : N.transfer)[`${l}|${u}`];
const SIM = (l, c) => N.simple[`${l}|${c}`];
const NCI = (s, l, d, k = "assembled") => get(N.named_ci, { setting: s, learner: l, definition: d, kind: k });
const CV = (s, l, c) => get(N.compval, { setting: s, learner: l, component: c });
const STR = (s, l) => get(N.strata, { stratum: s, learner: l });
const SUR = (g, l) => get(N.surg, { group: g, learner: l });
const SPL = (l, k) => get(N.comprecal_splits, { learner: l, kind: k });
const BYT = (l, k, t) => get(N.comprecal_by_T_all, { learner: l, kind: k, T: t }).ok;
const IPW = (s, l) => get(N.ipw, { setting: s, learner: l });
const pv = (s) => s.replace(/.*\(/, "").replace(")", "") + "%";
const K2 = { comp2: "assembled, per-component intercept+slope (66)", asmdef: "assembled, per-definition intercept (216)",
  ded2: "dedicated, per-definition intercept+slope (432)" };
const PT = "MIMIC-IV primary test", HT = "MIMIC-IV harmonised test", IN = "INSPIRE";
const C_D = "death", C_K = "KRT | alive", C_M = "creatinine measured | alive, no KRT", C_F = "dysfunction | measured";
const mvNE = N.mv_by_M.no_event, mvCC = N.mv_by_M.complete_case;
const nKrtH = FC["excluded: KRT before landmark"], nKrtI = FI["excluded: KRT before landmark"];
const entH = FC["first ICU stays with AKI (all diagnoses; existing cohort)"] - FC["excluded: no creatinine-defined AKI in the ICU (T0_MODE=cr)"];
const entI = nIns + FI["excluded: hospital discharge before landmark"] + nKrtI + FI["excluded: death before landmark (t0 + 24 h)"];
const exBelowG = N.ext_below["external|GBM"];
const cvi = (s, l) => DEFS.map((d) => NCI(s, l, d));
const ciG = cvi(PT, "GBM"), ciIG = cvi(IN, "GBM");
const surCV = SUR("cardiovascular ICU (mostly cardiac surgery)", "GBM"), surMed = SUR("medical and other ICUs", "GBM");
const surCVL = SUR("cardiovascular ICU (mostly cardiac surgery)", "LR");
const MEM = N.membership;
const d1CI = get(N.comprecal_named, { learner: "GBM", definition: DEFS[0], kind: K.comp });

// ---- abstract ----
ch.push(new Paragraph({ children: [new PageBreak()] }));  // title page stands alone
ch.push(H1("Abstract"));
const d1G = CN("GBM", DEFS[0]);
ch.push(abs("Background", "Major adverse kidney events (MAKE) are a common endpoint after acute kidney injury (AKI), but definitions vary widely. We asked whether prediction models depend on the definition, and whether models of MAKE's components can serve any definition."));
ch.push(abs("Methods", `In ${n0(nPrim)} adults with AKI in the intensive care unit (ICU) of MIMIC-IV, we predicted ${N.mv.n} MAKE definitions 24 hours after AKI onset. Dedicated models (logistic regression, gradient boosting; trained 2008–2016, tested 2017–2022) were compared with a component model: 33 submodels for death, kidney replacement therapy, creatinine measurement and creatinine change, combined into any definition. External validation used ${n0(nIns)} surgical ICU patients from INSPIRE (Korea).`));
ch.push(abs("Results", `MAKE rates ranged from ${pct(mvNE.min)} to ${pct(mvNE.max)} (missing creatinine counted as no event); ${pct(N.flip.status_depends_on_definition)} of patients changed status. Dedicated gradient-boosting models lost a median ${f(-TR("GBM", "none").median)} in area under the curve (AUROC) on other named definitions; recalibration did not restore it (${TR("GBM", "intercept").auc_ok} of ${TR("GBM", "intercept").n} pairs within 0.02). The gradient-boosting component model met the prespecified criterion for all ${cnPassG} named definitions (extension: ${cmG.npass} of ${N.mv.n}); the logistic version for ${cnPassL} of 7, a pooled model for ${SIM("GBM", "pooled").npass} of ${N.mv.n}. In INSPIRE, discrimination was similar (difference ${f(range(exG, "d_auroc")[0])} to ${sg(range(exG, "d_auroc")[1])}), but no definition met the criterion: the gradient-boosting component model overpredicted risk, mainly of death (calibration intercepts ${f(eMG.int_min, 1)} to ${f(eMG.int_max, 1)}).`));
ch.push(abs("Conclusions", "MAKE models lose discrimination on other MAKE definitions, which recalibration cannot restore. A gradient-boosting component model predicts many definitions about as well as dedicated models and shows each component's contribution, but needed local recalibration in a different surgical population."));
ch.push(P(`**Keywords:** acute kidney injury; major adverse kidney events; composite endpoints; prediction model; external validation; critical care`, { align: AlignmentType.LEFT }));

ch.push(H1("Take-home message"));
ch.push(P(`A MAKE prediction model ranks patients well only for the MAKE definition it was trained on. Predicting the components of MAKE separately gives one set of models that serves many definitions about as well, shows whether risk comes from death or from kidney outcomes, and must be recalibrated locally before use in a new population.`));

// ---- introduction ----
counting = true;
ch.push(H1("Introduction"));
ch.push(P(`Acute kidney injury (AKI) affects more than half of patients in the intensive care unit (ICU) and is associated with higher mortality and later chronic kidney disease [[c:hoste]]. Because a single creatinine value says little about what patients experience after AKI, trials and observational studies increasingly use major adverse kidney events (MAKE): the composite of death, new kidney replacement therapy (KRT) and persistent kidney dysfunction [[c:billings,step]]. MAKE within 30 days (MAKE30) was, for example, the primary outcome of the SMART trial of balanced crystalloids [[c:smart]].`));
ch.push(P(`MAKE is not one endpoint, however. A recent scoping review found that studies differ in the observation window, the definition of KRT (any new KRT or KRT dependence), the threshold for kidney dysfunction, the creatinine value used for assessment, the baseline creatinine and the handling of missing follow-up creatinine [[c:maeda]]. Some definitions use an eGFR decline instead of a creatinine ratio, a threshold that is itself linked to later kidney failure [[c:coresh]]. Several prediction models for MAKE have been published, each trained on one definition [[c:neyra,orakle,wang,luo]].`));
ch.push(P(`Whether a model trained on one MAKE definition also predicts another is unknown. If it does not, a published model can only be reused by centres that adopt exactly its definition, and model comparisons across studies are not meaningful. Several definitions are needed at once when a trial endpoint is being chosen, when event rates must be estimated for sample size calculations, and when studies with different definitions are compared or pooled. A way out is to predict the parts that all definitions share. Every MAKE definition combines death, KRT and kidney dysfunction, and dysfunction can only be assessed if a follow-up creatinine is measured. Chains of conditional models for several binary outcomes are established [[c:martin]]. New here are three elements: the chain is applied to a systematic set of composite definitions, the full distribution of creatinine change is predicted so that any threshold and baseline can be read off without refitting, and whether the outcome is measured at all is modelled explicitly.`));
ch.push(P(`We therefore (1) measured how much the MAKE definition changes who has MAKE, using a systematic multiverse of definitions [[c:steegen]]; (2) tested whether models transfer between definitions, with and without recalibration; (3) developed a component-based model, tested with a prespecified criterion whether it predicts the named definitions as well as a model trained on each definition, and compared it with simpler alternatives; and (4) validated both approaches externally in a Korean surgical ICU cohort.`));

// ---- methods ----
ch.push(H1("Methods"));
ch.push(H2("Data sources and study design"));
ch.push(P(`This retrospective cohort study used MIMIC-IV version 3.1 (Beth Israel Deaconess Medical Center, Boston, USA; 2008–2022) [[c:mimic]] for development and internal validation, accessed through the reprodICU harmonisation software [[c:reprodicu]], with hospital laboratory, discharge, procedure and death data taken directly from MIMIC-IV. External validation used INSPIRE version 1.4.2 (Seoul National University Hospital, Korea; about 130,000 operations, 2011–2020), which includes laboratory values up to six months after discharge and national death registry data [[c:inspire]]. Both databases are de-identified and were accessed under credentialed data use agreements; the original approvals waived informed consent. Reporting follows TRIPOD+AI [[c:tripod]] (checklist provided as a separate file).`));
ch.push(P(`The analysis protocol was written in stages, each dated before the results it governs (full protocol with dates in the supplement). The definition multiverse and the transfer analysis (Part 1) were fixed first. The component model and its success criterion (Part 2) were specified after the Part 1 test-year results had been seen, but before any component model was fitted. The external validation plan was fixed before any external result. The recalibration analyses and all analyses added during revision are post hoc and labelled as such. The study was not registered.`));
ch.push(H2("Population and landmark"));
ch.push(P(`We included adults at the first ICU stay in which they developed AKI by KDIGO creatinine or urine output criteria [[c:kdigo]]. We excluded patients with kidney failure, chronic dialysis or a kidney transplant, and stays with nephrostomy or bladder irrigation. The time of the first KDIGO criterion in the ICU was t0. Predictions were made at a landmark 24 hours after t0, using data up to that time. Patients who had died, had received KRT or had been discharged from hospital before the landmark were excluded. Baseline creatinine was the lowest value 7–365 days before hospital admission, otherwise the lowest value from admission to t0. eGFR was calculated with the CKD-EPI 2021 equation [[c:ckdepi]]. MIMIC-IV shifts dates per patient and reports the true admission year only as a three-year group; the split between 2016 and 2017 coincides with a group boundary, so the temporal split is exact.`));
ch.push(H2("Predictors"));
ch.push(P(`We used 33 predictors available at the landmark: demographics, baseline kidney function, AKI timing and maximum KDIGO stage (creatinine and urine), creatinine level, ratio to baseline, peak ratio and slope, blood urea nitrogen, potassium, bicarbonate, lactate, haemoglobin, urine output summaries, vasopressor and inotrope hours, furosemide dose, fluid balance and mean arterial pressure (Supplementary Methods; missing values by cohort in Supplementary Table S11). Missing values were imputed with the median plus a missing indicator for logistic regression; gradient boosting handled missing values natively.`));
ch.push(H2("MAKE definition multiverse"));
ch.push(P(`Every MAKE definition was death, KRT or kidney dysfunction after the landmark. We varied six design choices found in the literature [[c:maeda,billings,step,adqi]]: window (until hospital discharge, capped at 30 days; 30 days; 90 days); KRT (any new KRT; KRT dependence at the end of the window); dysfunction threshold (creatinine ≥1.5× or ≥2.0× baseline; eGFR decline ≥25%); assessment (last creatinine in the window; value at the end of the window); missing creatinine (counted as no event; complete case); and baseline (reference baseline; first hospital value; pre-admission value if available, otherwise back-calculated for eGFR 75 ml/min/1.73 m²). This gave 3×2×3×2×2×3 = ${N.mv.n} definitions. Seven named definitions represent common practice (Table 2): D1 is MAKE30 as in SMART [[c:smart]]; D2 and D3 change the threshold; D4 is MAKE at discharge with KRT dependence; D5 and D6 are MAKE90 with missing creatinine counted as no event or excluded; and D7 uses the hybrid back-calculated baseline. As in SMART, D1–D4 end at hospital discharge (at most 30 days), so deaths after discharge are not counted; the fixed 30-day window is part of the multiverse but not of the named definitions. Follow-up creatinine included all hospital, outpatient and readmission values. KRT after discharge was identified from procedure codes, dialysis-status codes and end-stage kidney disease diagnoses on readmission.`));
ch.push(H2("Models"));
ch.push(P(`Each learner (logistic regression with log-transformed skewed predictors; histogram-based gradient boosting) was trained on admissions from 2008–2016 and tested on 2017–2022. Hyperparameters were fixed in advance and identical for all models (learning rate 0.05, 300 iterations, 15 leaves, at least 50 patients per leaf), so that differences between approaches could not arise from unequal tuning. **Dedicated models** were trained for each definition. The **component model** factorised MAKE into conditional parts that all definitions share: P(MAKE) = P(death) + [1 − P(death)] × P(KRT | alive) + [1 − P(death)] × [1 − P(KRT | alive)] × P(creatinine measured | alive, no KRT) × P(creatinine ≥ cut-off | measured). Death was modelled per window, KRT per window and KRT definition, and measurement and the creatinine distribution per window, KRT definition and assessment rule: 21 binary submodels (3 death, 6 KRT, 12 measurement) and 12 distribution submodels per learner. "One model" in this paper therefore means one set of 33 submodels that together serve all definitions. The distribution of log(creatinine/baseline) was predicted as a full predictive distribution (linear regression with empirical residuals; or gradient-boosted classification over 40 quantile bins), so that any threshold and any baseline could be read off without refitting. For complete-case definitions the probability was divided by the probability that MAKE could be determined. The share of predicted risk due to death, KRT and dysfunction follows this order: a patient with KRT who dies counts as death. It is a hierarchical decomposition, not a causal attribution.`));
ch.push(P(`Two simpler comparators were added during revision (post hoc): the dedicated D1 model with intercept and slope recalibrated to each definition on cross-fitted development predictions, and one pooled model with the 33 predictors plus indicator variables for the six design choices, trained on 12 randomly sampled definitions per development patient.`));
ch.push(H2("Evaluation"));
ch.push(P(`We report the area under the receiver operating characteristic curve (AUROC), Brier score, calibration intercept (calibration-in-the-large), calibration slope [[c:achilles,hierarchy]] and smoothed calibration curves. Differences in AUROC used a paired bootstrap with 1,000 resamples; 95% CIs for AUROC, intercept and slope of the named definitions used 500 resamples. Transfer between definitions was prespecified as acceptable when a model lost no more than 0.02 in AUROC compared with the target definition's own model and had a calibration intercept within ±0.2. The component model was prespecified as successful when, for each of D1–D7, its AUROC was no more than 0.02 below that of the dedicated model and its calibration intercept was within ±0.2. A margin of ±0.2 on the logit scale corresponds to a relative error of about 20% in the predicted odds; the margin of 0.02 is smaller than the differences usually considered relevant between prediction models. The criterion uses point estimates; we report CI lower bounds alongside and use "similar" rather than "non-inferior" where a lower bound falls below −0.02. Applying the criterion to all ${N.mv.n} definitions is an extension of the protocol.`));
ch.push(P(`Additional analyses during revision (post hoc) were: transfer between named definitions after recalibration of the intercept, or the intercept and slope, on cross-fitted development predictions, reported separately for AUROC and calibration and without D6, whose denominator differs; validation of each component on its own risk set; results by AKI criterion, KDIGO stage, sex and ethnicity, and in the harmonised MIMIC-IV cohort; and an "all survivors measured" estimand. For this estimand the component model was evaluated with P(measured) set to 1, against complete-case outcomes weighted by the inverse of the predicted probability of measurement (weights truncated at 50).`));
ch.push(H2("External validation"));
ch.push(P(`INSPIRE contains surgical patients admitted to the ICU after an operation. ICU urine output was recorded in fewer than 5% of stays, drug records lack doses and infusion times, and diagnoses are coded to three characters; comorbidities, sepsis and ventilation could therefore not be harmonised. We built a harmonised MIMIC-IV cohort with t0 defined by the creatinine criterion only, and 21 predictors available in both data sets. Kidney failure and chronic dialysis in INSPIRE were excluded by baseline eGFR <15 ml/min/1.73 m² and dialysis before admission. Models were fitted on all harmonised MIMIC-IV years and applied unchanged to INSPIRE, with the same success criterion (protocol written before the external results). Prespecified sensitivity analyses compared cardiothoracic with other surgery and applied the original 33-predictor models. To separate case mix from setting (post hoc), we evaluated the harmonised models in MIMIC-IV ICU types (cardiovascular, other surgical or trauma, medical or mixed) and fitted a cohort membership model [[c:debray]]. INSPIRE codes laboratory values into about 21 representative values per test (5% quantile bins) and age into 5-year groups. We discovered this when tabulating the data and quantified its effect by applying the same coding to the MIMIC-IV test years. This check recomputed the labels and predictors but not AKI onset, KDIGO stage or cohort entry.`));
ch.push(H2("Recalibration (post hoc, exploratory)"));
ch.push(P(`Because both approaches were miscalibrated in INSPIRE, we explored local updating in 200 random 50/50 splits of INSPIRE [[c:janssen,vergouwe]]. The component model was updated by intercepts only: first for death alone (3 parameters), then for each component (33 parameters in total for all definitions). The intercept for kidney dysfunction was estimated once per window, KRT definition and assessment rule, at the 1.5× threshold with the reference baseline, and the same shift was applied to all thresholds and baselines. Comparators were one updated intercept per dedicated model (216 parameters for all definitions, one for a single definition), per-definition intercepts for the component model, and intercept-and-slope updates of both approaches. Updates were estimated in one half and evaluated in the other.`));
ch.push(H2("Statistical analysis"));
ch.push(P(`Continuous variables were assessed for distributional symmetry by visual inspection of histograms (Supplementary Figure S1); because most were skewed or had floor effects, all are summarised as median (IQR) and compared with the Mann–Whitney U test. Categorical variables are given as n (%) and compared with Pearson's chi-square test without continuity correction, appropriate for these sample sizes [[c:lydersen]]. Because p-values mainly reflect sample size, Table 1 also gives standardised mean differences (SMD) between the harmonised MIMIC-IV cohort and INSPIRE. The share of variance in MAKE rates explained by each design choice depends on the levels we chose, each weighted equally. No formal sample size calculation was performed; all eligible patients were included. With ${exG[0].events} MAKE30 events, the external cohort was below the sizes recommended for precise estimation of calibration [[c:rileyss]]. Two-sided p<0.05 was considered significant. Analyses used Python 3 (pandas, numpy, scipy, statsmodels, scikit-learn); the complete code, including cohort construction, is publicly available (see Data availability).`));

// ---- results ----
ch.push(H1("Results"));
ch.push(H2("Cohorts"));
ch.push(P(`Of ${n0(nCoh)} first ICU stays with AKI in MIMIC-IV, ${n0(nPrim)} patients were alive, without KRT and in hospital at the landmark (development ${n0(nDev)}; test ${n0(nTest)}; Supplementary Table S1). In ${T1("   Stage 0 (no creatinine criterion; AKI by urine output)", "MIMIC-IV primary").replace(/.*\(/, "").replace(")", "")}% of them, AKI was defined by urine output alone at the landmark. The harmonised cohort with creatinine-defined AKI included ${n0(nHar)} patients (development ${n0(nHarDev)}; test ${n0(nHarTest)}). In INSPIRE, ${n0(nIns)} of ${n0(nInsStays)} ICU stays after surgery met the same criteria; ${pv(T1("   Cardiothoracic surgery", "INSPIRE"))} followed cardiothoracic surgery and ${pv(T1("Emergency surgery, n (%)", "INSPIRE"))} emergency surgery. KRT before the landmark excluded ${n0(nKrtI)} of ${n0(entI)} otherwise eligible INSPIRE patients (${pct(nKrtI / entI)}) but only ${pct(nKrtH / entH)} in the harmonised MIMIC-IV cohort. INSPIRE patients were younger and lighter, had spent longer in hospital before the ICU, had less severe AKI, received vasopressors less often and died far less often (30-day mortality ${pv(T1("Death within 30 days, n (%)", "INSPIRE"))} vs ${pv(T1("Death within 30 days, n (%)", "MIMIC-IV harmonised"))}; SMD ${T1("Death within 30 days, n (%)", "SMD")}; Table 1). Among patients discharged alive, a creatinine was measured within 30 days after discharge in ${pv(T1("   among patients discharged alive, n (%)", "INSPIRE"))} vs ${pv(T1("   among patients discharged alive, n (%)", "MIMIC-IV harmonised"))}. The equal number of D2 and D3 events in INSPIRE is a coincidence (63 patients met only one and 63 only the other definition).`));
ch.push(H2("The MAKE definition changes who has MAKE"));
ch.push(P(`Across the 108 definitions that count missing creatinine as no event, the MAKE rate ranged from ${pct(mvNE.min)} to ${pct(mvNE.max)} (median ${pct(mvNE.median)}); complete-case definitions, which drop survivors without a follow-up creatinine, ranged from ${pct(mvCC.min)} to ${pct(mvCC.max)}, and all rates above ${pct(mvNE.max)} were complete-case definitions (Figure 1). With equal weighting of the chosen levels, the observation window (${pct(N.anova.W, 0)} of the variance between definitions) and the handling of missing creatinine (${pct(N.anova.M, 0)}) mattered most, followed by the assessment rule (${pct(N.anova.A, 0)}), the threshold (${pct(N.anova.T, 0)}) and the baseline (${pct(N.anova.B, 1)}); the KRT definition hardly mattered (${pct(N.anova.K, 1)}), and ${pct(N.anova.Residual, 0)} came from interactions. Across the 108 no-event definitions, ${pct(N.flip.status_depends_on_definition)} of patients had MAKE under some definitions but not under others; of the ${pct(N.flip.positive_any)} who had MAKE under at least one, ${pct(N.flip.among_positive_any_share_unstable, 0)} did not have it under all. Agreement between the named definitions ranged from κ=${f(N.kappa.min, 2)} to κ=0.96; D1 and D7 agree closely because the hybrid baseline equals the reference baseline whenever a pre-admission value exists (${pv(T1("Baseline creatinine from before admission, n (%)", "MIMIC-IV primary"))}).`));
ch.push(H2("Dedicated models lose discrimination on other definitions"));
ch.push(P(`Dedicated gradient-boosting models reached test AUROCs from ${f(range(ownG, "auroc")[0])} to ${f(range(ownG, "auroc")[1])} for D1–D7 (logistic regression ${f(range(ownL, "auroc")[0])}–${f(range(ownL, "auroc")[1])}; Table 2). Applied to another named definition, a gradient-boosting model lost a median ${f(-TR("GBM", "none").median)} AUROC (worst ${f(TR("GBM", "none").min)}; logistic regression ${f(-TR("LR", "none").median)}, worst ${f(TR("LR", "none").min)}; Figure 2). The AUROC part of the transfer criterion was met in ${TR("GBM", "none").auc_ok} of ${TR("GBM", "none").n} pairs (${TR("GBM", "none").auc_ok_ci} with the 95% CI lower bound above −0.02) for gradient boosting and ${TR("LR", "none").auc_ok} (${TR("LR", "none").auc_ok_ci}) for logistic regression, and the calibration part in ${TR("GBM", "none").cal_ok} and ${TR("LR", "none").cal_ok}. Recalibrating the intercept to the target definition fixed calibration (${TR("GBM", "intercept").cal_ok} and ${TR("LR", "intercept").cal_ok} of ${TR("GBM", "intercept").n} pairs within ±0.2) but, by construction, not discrimination, so that ${TR("GBM", "intercept").both} (gradient boosting) and ${TR("LR", "intercept").both} (logistic regression) pairs met the full criterion; adding a slope update changed nothing (Supplementary Table S10). Without D6 the median AUROC loss was ${f(-TR("GBM", "none", true).median)} (gradient boosting; worst ${f(TR("GBM", "none", true).min)}) and ${f(-TR("LR", "none", true).median)} (logistic regression).`));
ch.push(H2("One component model for many definitions"));
ch.push(P(`The gradient-boosting component model met the prespecified criterion for all ${cnPassG} named definitions (Table 2; Figure 3). Its AUROC differed from that of the dedicated models by ${f(range(cnG, "d_auroc")[0])} to ${sg(range(cnG, "d_auroc")[1])} (all 95% CI lower bounds ≥${f(range(cnG, "lo")[0])}), and calibration intercepts ranged from ${f(range(cnG, "cal_int_assembled")[0], 2)} to ${f(range(cnG, "cal_int_assembled")[1], 2)}; calibration slopes were lower than those of the dedicated models (${f(range(cnG, "cal_slope_assembled")[0], 2)}–${f(range(cnG, "cal_slope_assembled")[1], 2)} vs ${f(range(cnG, "cal_slope_dedicated")[0], 2)}–${f(range(cnG, "cal_slope_dedicated")[1], 2)}), indicating some overfitting (smoothed calibration curves in Supplementary Figure S4; CIs in Supplementary Table S7). The logistic component model did not meet the criterion: it discriminated slightly better than the dedicated logistic models (median ${sg(cmL.median)}) but overpredicted several definitions and met the criterion for ${cnPassL} of 7. In the extension to all ${N.mv.n} definitions, the median AUROC difference was ${sg(cmG.median)} (range ${f(cmG.min)} to ${sg(cmG.max)}) and ${cmG.npass} definitions met the criterion with gradient boosting (${cmL.npass} with logistic regression).`));
ch.push(P(`The simpler comparators performed as follows (Table 3). The D1 model recalibrated to each definition was well calibrated but lost a median ${f(-SIM("GBM", "D1 recalibrated").d_median)} AUROC and met the criterion for ${SIM("GBM", "D1 recalibrated").npass} of ${N.mv.n} definitions. The pooled gradient-boosting model with design-choice indicators came close to the component model (median AUROC difference ${sg(SIM("GBM", "pooled").d_median)}; ${SIM("GBM", "pooled").npass} of ${N.mv.n} definitions met the criterion), whereas the pooled logistic model did not (${SIM("LR", "pooled").npass} of ${N.mv.n}).`));
ch.push(P(`Validated on their own risk sets in the test years, the gradient-boosting components discriminated well (median AUROC: death ${f(CV(PT, "GBM", C_D).auroc_med, 2)}, KRT ${f(CV(PT, "GBM", C_K).auroc_med, 2)}, measurement ${f(CV(PT, "GBM", C_M).auroc_med, 2)}, dysfunction ${f(CV(PT, "GBM", C_F).auroc_med, 2)}; Supplementary Table S6). Death was well calibrated (intercepts ${f(CV(PT, "GBM", C_D).int_min, 2)} to ${f(CV(PT, "GBM", C_D).int_max, 2)}). The gradient-boosting KRT submodels underpredicted KRT (intercepts ${f(CV(PT, "GBM", C_K).int_min, 2)} to ${f(CV(PT, "GBM", C_K).int_max, 2)}, slopes about ${f(CV(PT, "GBM", C_K).slope_med, 2)}), most strongly for KRT dependence, which had only 63–72 events in the test years; the logistic dysfunction submodels overpredicted dysfunction (median intercept ${f(CV(PT, "LR", C_F).int_med, 2)}). Errors in different components can partly cancel in the composite. Read as a hierarchical decomposition, ${pct(SH("GBM", DEFS[0]).death, 0)} of the predicted MAKE30 (D1) risk came from death, ${pct(SH("GBM", DEFS[0]).krt, 0)} from KRT and ${pct(SH("GBM", DEFS[0]).dysfunction, 0)} from persistent dysfunction; for MAKE90 (D5) the death share was ${pct(SH("GBM", DEFS[4]).death, 0)}.`));
ch.push(H2("Subgroups and the harmonised cohort"));
ch.push(P(`In patients with creatinine-defined AKI (n=${n0(STR("AKI criterion: creatinine by landmark", "GBM").n_stratum)} in the test years), AUROC differences between the gradient-boosting component and dedicated models ranged from ${f(STR("AKI criterion: creatinine by landmark", "GBM").d_min)} to ${sg(STR("AKI criterion: creatinine by landmark", "GBM").d_max)} and intercepts from ${f(STR("AKI criterion: creatinine by landmark", "GBM").int_min, 2)} to ${f(STR("AKI criterion: creatinine by landmark", "GBM").int_max, 2)} (urine output only: ${f(STR("AKI criterion: urine output only by landmark", "GBM").d_min)} to ${sg(STR("AKI criterion: urine output only by landmark", "GBM").d_max)}; ${f(STR("AKI criterion: urine output only by landmark", "GBM").int_min, 2)} to ${f(STR("AKI criterion: urine output only by landmark", "GBM").int_max, 2)}). Results were similar by KDIGO stage, sex and ethnicity, except that intercepts reached ${f(STR("female", "GBM").int_min, 2)} in women and ${f(STR("ethnicity: Unknown", "GBM").int_max, 2)} in patients with unknown ethnicity (Supplementary Table S8). In the harmonised MIMIC-IV test years, the component model met the criterion for ${inPassG} of 7 named definitions with gradient boosting and ${inPassL} of 7 with logistic regression (Supplementary Table S9).`));
ch.push(H2("Missing follow-up creatinine"));
ch.push(P(`Counting missing creatinine as no event lowers the predicted risk of patients unlikely to be tested. Under the alternative estimand, "MAKE if every survivor had a follow-up creatinine", the gradient-boosting component model predicted a median ${pct(IPW(PT, "GBM").mean_pred_all)} across the 108 matched definitions, against ${pct(IPW(PT, "GBM").ipw_observed)} observed after inverse-probability weighting (no-event definitions ${pct(IPW(PT, "GBM").rate_no_event)}; complete case ${pct(IPW(PT, "GBM").rate_complete_case)}; AUROC ${f(IPW(PT, "GBM").ipw_auroc, 2)}, intercept ${f(IPW(PT, "GBM").ipw_intercept, 2)}). In INSPIRE the same predictions were too high (${pct(IPW(IN, "GBM").mean_pred_all)} vs ${pct(IPW(IN, "GBM").ipw_observed)}), in line with the overprediction of death below.`));
ch.push(H2("External validation in INSPIRE"));
ch.push(P(`In INSPIRE, discrimination of the gradient-boosting component model was similar to that of the dedicated models: AUROC differences for D1–D7 ranged from ${f(range(exG, "d_auroc")[0])} to ${sg(range(exG, "d_auroc")[1])}, but the 95% CI lower bounds reached ${f(range(exG, "lo")[0])}, so non-inferiority within 0.02 was not shown for every definition (Table 2). Across the ${N.mv.n} definitions the median difference was ${sg(eMG.median)}, and ${exBelowG.n_below} definitions fell below −0.02 (lowest ${f(exBelowG.min)}; Figure 4A). AUROCs were ${f(range(exG, "auroc_assembled")[0])}–${f(range(exG, "auroc_assembled")[1])}. Dedicated models applied to other named definitions again lost discrimination (median ${f(-N.ext_cross.GBM.median)}).`));
ch.push(P(`The external validation failed on calibration. No named definition met the criterion with either learner. The gradient-boosting component model overpredicted MAKE (intercepts ${f(range(exG, "cal_int_assembled")[0], 2)} to ${f(range(exG, "cal_int_assembled")[1], 2)} for D1–D7 and ${f(eMG.int_min, 2)} to ${f(eMG.int_max, 2)} across all ${N.mv.n} definitions; D1–D7 slopes ${f(range(exG, "cal_slope_assembled")[0], 2)}–${f(range(exG, "cal_slope_assembled")[1], 2)}), as did the dedicated models (median intercept ${f(eMG.int_med_ded, 2)}; Figure 4B–C). The overprediction came mainly from death (component intercepts ${f(CV(IN, "GBM", C_D).int_min, 2)} to ${f(CV(IN, "GBM", C_D).int_max, 2)}): 90-day death was predicted for ${pct(get(N.ext_share, { fit: "external", learner: "GBM", definition: DEFS[4] }).death * get(N.ext_share, { fit: "external", learner: "GBM", definition: DEFS[4] }).mean_risk, 0)} of patients but occurred in ${pv(T1("Death within 90 days, n (%)", "INSPIRE"))}. The KRT component, by contrast, was well calibrated for any new KRT (intercepts about ${f(CV(IN, "GBM", C_K).int_med, 2)}). Miscalibration was larger after cardiothoracic surgery (n=${n0(nCTS)}; intercepts ${f(range(ctsG, "cal_intercept")[0], 2)} to ${f(range(ctsG, "cal_intercept")[1], 2)}) than after other surgery (${f(range(othG, "cal_intercept")[0], 2)} to ${f(range(othG, "cal_intercept")[1], 2)}). Within MIMIC-IV, the same models also overpredicted MAKE in the cardiovascular ICU (n=${n0(surCV.n_group)}; 30-day mortality ${pct(surCV.death30)}; intercepts ${f(surCV.int_min, 2)} to ${f(surCV.int_max, 2)}), but not in medical or mixed ICUs (${f(surMed.int_min, 2)} to ${f(surMed.int_max, 2)}). A membership model separated INSPIRE from MIMIC-IV almost perfectly, even after coding the MIMIC-IV values (AUROC ${f(MEM.auroc_coded_all21, 3)}; without laboratory values ${f(MEM.auroc_coded_nonlab, 3)}), mainly through hospital days before the ICU and body weight; INSPIRE is therefore a population with a different case mix rather than a sample of the same population.`));
ch.push(P(`The original 33-predictor models gave similar AUROCs (${f(range(origG, "auroc")[0])}–${f(range(origG, "auroc")[1])}) and, for gradient boosting, no better calibration; logistic component intercepts improved but remained outside ±0.2 (Supplementary Table S3). Applying INSPIRE's value coding to the MIMIC-IV test years changed labels only moderately (κ ${f(B.kappa_min, 2)}–${f(B.kappa_max, 2)}), AUROC by ${f(B.d_auroc_min)} to ${sg(B.d_auroc_max)} and calibration intercepts by ${f(B.d_int_min, 2)} to ${sg(B.d_int_max, 2)} (Supplementary Table S4). Because AKI onset, staging and cohort entry were not recomputed, this check does not capture how coding changes who enters the cohort; creatinine values above 1.68 mg/dl jump to 3.03 and 5.54 mg/dl.`));
ch.push(H2("Local recalibration (exploratory)"));
ch.push(P(`Updating only the death component (odds ratio for death about ${f(Math.exp(ri.a_30d), 2)}–${f(Math.exp(ri.a_discharge), 2)} of the MIMIC-IV level) moved the median intercept across all definitions from ${f(CRM("GBM", K.none).int_med, 2)} to ${f(CRM("GBM", K.death).int_med, 2)} but left intercepts of ${f(range(crGd, "cal_int")[0], 2)} to ${f(range(crGd, "cal_int")[1], 2)} for D1–D7. Updating each component (33 parameters) brought the median intercept of ${pct(CRM("GBM", K.comp).share_ok, 0)} of the ${N.mv.n} definitions within ±0.2 (logistic regression ${pct(CRM("LR", K.comp).share_ok, 0)}; Figure 5). Within single evaluation halves of about 900 patients, ${pct(SPL("GBM", K.comp).mean, 0)} of split-by-definition intercepts were within ±0.2 for the component model and ${pct(SPL("GBM", K.ded).mean, 0)} for dedicated models with one updated intercept each, so the evaluation samples themselves limited precision; for MAKE30 the component intercept ranged from ${f(d1CI.cal_int_lo, 2)} to ${f(d1CI.cal_int_hi, 2)} across splits. Success depended on the threshold, because the dysfunction shift was estimated at 1.5×: ${pct(BYT("GBM", K.comp, "cr1.5"), 0)} of definitions at 1.5×, ${pct(BYT("GBM", K.comp, "cr2.0"), 0)} at 2.0× and ${pct(BYT("GBM", K.comp, "egfr25"), 0)} for the eGFR threshold. For a user of a single definition, one updated intercept is simpler and brought every definition within ±0.2 in the median, whether applied to the dedicated (${pct(CRM("GBM", K.ded).share_ok, 0)}) or to the component model (${pct(CRM("GBM", K2.asmdef).share_ok, 0)}). Slopes stayed below 1 after intercept updating (median ${f(CRM("GBM", K.comp).slope_med, 2)}). Updating intercept and slope of each dedicated model corrected this (median slope ${f(CRM("GBM", K2.ded2).slope_med, 2)}), whereas updating slopes per component overshot in the composite (median slope ${f(CRM("GBM", K2.comp2).slope_med, 2)}) and brought only ${pct(CRM("GBM", K2.comp2).share_ok, 0)} of definitions within ±0.2 (Supplementary Table S5). Brier scores were similar across approaches (median ${f(CRM("GBM", K.comp).brier_med)} vs ${f(CRM("GBM", K.ded).brier_med)}).`));

// ---- discussion ----
ch.push(H1("Discussion"));
ch.push(P(`In ${n0(nPrim)} ICU patients with AKI, reasonable MAKE definitions differed several-fold in event rate and disagreed on the MAKE status of one in three patients. Models trained on one definition lost discrimination on another, and recalibration did not restore it. One gradient-boosting component model, built from submodels for death, KRT, measurement and the distribution of creatinine change, predicted the named definitions as well as models trained on each definition and met the same criterion for most of the ${N.mv.n} definitions; the logistic version did not. In a Korean surgical cohort with a very different case mix, discrimination remained similar to that of dedicated models, but neither approach was calibrated, and the external validation failed by our own criterion.`));
ch.push(P(`The heterogeneity of MAKE definitions has so far been described as a problem of comparing trials [[c:maeda]]. Our results show that it is also a problem for prediction. Several MAKE models have been published [[c:neyra,orakle,wang,luo]], each for one definition. Because event rates differ between definitions, a transferred model is expected to be miscalibrated, and this was easily corrected. The loss in discrimination, a median of ${f(-TR("GBM", "none").median)} and up to ${f(-TR("GBM", "none").min, 2)}, persisted after recalibration and is therefore a property of the definition, not of the event rate. A reader who wants to reuse a published model should adopt its definition, including how missing follow-up creatinine was handled.`));
ch.push(P(`Similar discrimination of the component and dedicated models is partly expected, because the component model is a chain-rule factorisation of the same labels in the same patients [[c:martin]]. It is a check rather than a surprise. A pooled gradient-boosting model with indicators for the design choices performed almost as well, so the component model's advantage lies less in accuracy than in what it can do. It reads any threshold or baseline from one predicted creatinine distribution; in principle this extends to thresholds outside our grid, which we did not test. It makes the measurement process explicit. It reports each component separately, which matters because a MAKE prediction dominated by death says little about kidney recovery [[c:adqi]]. The component checks also showed what the composite hides: the gradient-boosting KRT submodels underpredicted rare KRT dependence, and the logistic dysfunction submodels overpredicted dysfunction, errors that partly cancel in MAKE. Lower calibration slopes for the component model than for dedicated models point to overfitting with fixed hyperparameters; tuning within the development data, and penalisation for rare components, should be tested.`));
ch.push(P(`Who needs many definitions at once? Mainly trial planners and researchers: when an endpoint is chosen, expected event rates and the contribution of death determine sample size and interpretation; when studies with different definitions are compared or pooled, one model can supply all of them. A hospital that uses only MAKE30 gains little: a dedicated model is simpler and needs one parameter to recalibrate. Modelling measurement also exposes a choice that is usually hidden. Counting missing creatinine as no event lowers the predicted risk of patients who are unlikely to be tested, and complete-case definitions select sicker patients; in MIMIC-IV fewer than four in ten survivors had a creatinine within 30 days after discharge, in line with low rates of follow-up after AKI [[c:siew]], and whether a test is ordered carries information in itself [[c:agniel]]. The "all survivors measured" estimand avoids both problems and can be estimated directly from the component model.`));
ch.push(P(`External validation showed the limits of transporting any model to a different population [[c:debray,riley,finlayson]]. INSPIRE patients were surgical, mostly after cardiothoracic surgery, a group in which AKI has distinct causes and course [[c:csaki,csaki2]]; they were almost perfectly separable from MIMIC-IV patients, and the same models overpredicted MAKE in the MIMIC-IV cardiovascular ICU. Part of the miscalibration therefore reflects case mix rather than the health system, and one external hospital cannot separate the two. With ${exG[0].events} MAKE30 events, INSPIRE was also small for precise external calibration [[c:rileyss]]. The exploratory recalibration showed that errors sat in identifiable components (mainly death, then dysfunction) and that 33 local parameters can calibrate most definitions at once. In single splits of about 900 patients, however, many definitions missed the target, even with one intercept per dedicated model; the single dysfunction shift did not fit all thresholds; and calibration slopes below 1 were corrected by slope updates of dedicated models but not by slope updates of individual components [[c:vergouwe]]. Updating the component model locally probably needs larger samples than were available here.`));
ch.push(P(`Strengths of this study are the systematic definition multiverse, temporal validation, an external cohort from a different continent with long follow-up for death and creatinine, prespecified criteria, comparisons with simpler alternatives, and validation of each component. The study has limitations. Both data sets are single-centre and retrospective. The component model was specified after the transfer results were seen, and the recalibration and revision analyses are post hoc. KRT after discharge was identified only from readmissions to the same hospital. Most patients in the primary cohort had AKI by urine output alone, although results were similar in creatinine-defined AKI. The external cohort was small, purely surgical and required a reduced set of predictors and a creatinine-only AKI definition; INSPIRE excluded more patients for KRT before the landmark (${pct(nKrtI / entI)} vs ${pct(nKrtH / entH)}), which removes the most severe AKI; comorbidities, sepsis and ventilation could not be compared; and its laboratory coding affects cohort entry in ways we could not quantify. Hyperparameters were not tuned, and we did not model the timing of events, which a multistate approach could add. Data use agreements do not allow the fitted models to be shared.`));
ch.push(P(`For clinical research, our findings support reporting MAKE predictions for the definition that matters for the question at hand, and reporting their components alongside the composite. A component model offers one tool for doing so when several definitions are needed, and makes clear whether a predicted MAKE reflects death or kidney outcomes. Before such a model is used in a new population, its components should be recalibrated with local data, including how often creatinine is measured after discharge. The same approach applies to other composite endpoints with variable definitions, such as major adverse cardiovascular events.`));
counting = false;

// ---- declarations ----
ch.push(H1("Declarations"));
ch.push(P("**Funding:** [to be completed]", { align: AlignmentType.LEFT }));
ch.push(P("**Competing interests:** [to be completed]", { align: AlignmentType.LEFT }));
ch.push(P("**Ethics approval:** MIMIC-IV and INSPIRE were approved by the institutional review boards of the contributing institutions, which waived informed consent for the de-identified data. The authors completed credentialed access and signed the data use agreements. [Local statement to be completed]", { align: AlignmentType.LEFT }));
ch.push(P("**Data availability:** MIMIC-IV and INSPIRE are available to credentialed users on PhysioNet. The dated protocol is provided in the supplement; the complete analysis code, including cohort construction, is available at https://github.com/awbene/make-component-prediction (archived on Zenodo, doi:10.5281/zenodo.25836190). Fitted models cannot be shared under the data use agreements.", { align: AlignmentType.LEFT }));
ch.push(P("**Patient and public involvement:** None.", { align: AlignmentType.LEFT }));
ch.push(P("**Use of AI tools:** [to be completed by the authors]", { align: AlignmentType.LEFT }));
ch.push(P("**Author contributions:** [to be completed]", { align: AlignmentType.LEFT }));

// ---- references ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("References"));
for (const k of order) ch.push(new Paragraph({ numbering: { reference: "refs", level: 0 }, children: runs(REFS[k], { size: 20 }), spacing: { after: 80 } }));

// ---- tables ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(P("**Table 1.** Patient characteristics at the landmark (24 hours after AKI onset) and outcomes", { align: AlignmentType.LEFT }));
const t1rows = N.table1.slice(1).map((r) => [r.Characteristic, r["MIMIC-IV primary"], r["MIMIC-IV harmonised"], r.INSPIRE, r.p, r.SMD]);
ch.push(table([`Characteristic`, `MIMIC-IV primary (n=${n0(nPrim)})`, `MIMIC-IV harmonised (n=${n0(nHar)})`, `INSPIRE (n=${n0(nIns)})`, "p (harmonised vs INSPIRE)", "SMD"],
  t1rows, [3500, 1450, 1450, 1400, 900, 700], 15));
ch.push(tnote("Continuous variables are median (IQR), compared with the Mann–Whitney U test; categorical variables n (%), compared with Pearson's chi-square test without continuity correction. SMD, standardised mean difference between the harmonised MIMIC-IV cohort and INSPIRE (pooled standard deviation). Primary cohort: AKI onset by creatinine or urine output; harmonised cohort and INSPIRE: AKI onset by the creatinine criterion only. ICU type is the first care unit in MIMIC-IV and the surgical department in INSPIRE; emergency status is not recorded in MIMIC-IV. Vasopressor use: any infusion before the landmark (MIMIC-IV) or any vasopressor record (INSPIRE). INSPIRE codes laboratory values into quantile groups and age into 5-year groups. eGFR, estimated glomerular filtration rate (CKD-EPI 2021); ICU, intensive care unit; IQR, interquartile range; KRT, kidney replacement therapy; MAKE, major adverse kidney events; n/a, not available."));

ch.push(P("**Table 2.** Component model versus dedicated models for the seven named MAKE definitions (gradient boosting)", { align: AlignmentType.LEFT }));
const T2 = DEFS.map((d, i) => {
  const r = rate(d), c = cnG[i], e = exG[i];
  return [d.replace("MAKE30-SMART back-calc", "MAKE30, back-calculated baseline").replace("MAKE30-SMART", "MAKE30 (SMART)").replace("cr1.5x", "creatinine ≥1.5×").replace("eGFR-25%", "eGFR −25%").replace("complete-case", "complete case"),
    pct(r.rate_test), `${f(c.auroc_assembled)} / ${f(c.auroc_dedicated)}`, `${sg(c.d_auroc)} (${ci(c.lo, c.hi)})`, `${f(c.cal_int_assembled, 2)} / ${f(c.cal_slope_assembled, 2)}`,
    pct(e.rate), `${f(e.auroc_assembled)} / ${f(e.auroc_dedicated)}`, `${sg(e.d_auroc)} (${ci(e.lo, e.hi)})`, `${f(e.cal_int_assembled, 2)} / ${f(e.cal_slope_assembled, 2)} (${f(e.cal_int_dedicated, 2)})`];
});
ch.push(table(["Definition", "MIMIC-IV test: MAKE rate", "AUROC component / dedicated", "ΔAUROC (95% CI)", "Component: calibration intercept / slope",
  "INSPIRE: MAKE rate", "AUROC component / dedicated", "ΔAUROC (95% CI)", "Component: intercept / slope (dedicated intercept)"], T2,
  [1800, 800, 1100, 1350, 1050, 800, 1100, 1350, 1150], 14));
ch.push(tnote(`MIMIC-IV: primary cohort, models trained on 2008–2016 and tested on 2017–2022 (n=${n0(nTest)}; D6 complete case n=${n0(get(N.own, { learner: "GBM", target: DEFS[5] }).n)}). INSPIRE: harmonised models (21 predictors, creatinine-defined AKI) trained on all MIMIC-IV years and applied unchanged (n=${n0(nIns)}; D6 n=${n0(exG[5].n)}). ΔAUROC: component minus dedicated, paired bootstrap (1,000 resamples). Prespecified success criterion: ΔAUROC ≥−0.02 and calibration intercept within ±0.2 (point estimates). 95% CIs for AUROC, intercept and slope in Supplementary Table S7. D1: death, any new KRT or last creatinine ≥2× baseline until hospital discharge (≤30 days); D2: threshold 1.5×; D3: eGFR decline ≥25%; D4: KRT dependence and creatinine ≥1.5× at the end of the hospital stay; D5: 90 days, KRT dependence, creatinine ≥1.5× at day 60–120, missing creatinine counted as no event; D6: as D5, complete case; D7: as D1 with pre-admission baseline, otherwise back-calculated. Logistic regression results in Supplementary Table S2. AUROC, area under the receiver operating characteristic curve.`));

ch.push(P(`**Table 3.** Four ways to predict ${N.mv.n} MAKE definitions, MIMIC-IV test years`, { align: AlignmentType.LEFT }));
const APP = [["dedicated", `Dedicated models (${N.mv.n} models)`], ["component", "Component model (33 submodels)"],
  ["pooled", "Pooled model with design-choice indicators (1 model)"], ["D1 recalibrated", "D1 model, intercept and slope recalibrated per definition"]];
const T3 = [];
for (const l of ["GBM", "LR"]) {
  T3.push([`**${l === "GBM" ? "Gradient boosting" : "Logistic regression"}**`, "", "", "", "", ""]);
  for (const [k, lab] of APP) {
    const s = SIM(l, k);
    T3.push([lab, k === "dedicated" ? "reference" : `${sg(s.d_median)} (${f(s.d_min)} to ${sg(s.d_max)})`, pct(s.int_ok, 0), f(s.slope_med, 2), f(s.brier_med), `${s.npass}`]);
  }
}
ch.push(table(["Approach", "ΔAUROC vs dedicated, median (range)", "Intercept within ±0.2", "Median calibration slope", "Median Brier score", `Definitions meeting criterion (of ${N.mv.n})`],
  T3, [3400, 1700, 1100, 1100, 1000, 1300], 15));
ch.push(tnote(`Test years 2017–2022 (n=${n0(nTest)}). Criterion: AUROC no more than 0.02 below the dedicated model and calibration intercept within ±0.2 (applied to all ${N.mv.n} definitions as an extension of the protocol). The pooled model and the recalibrated D1 model were added during revision (post hoc); both used the development years only. Dedicated models do not all meet the calibration part of the criterion themselves. AUROC, area under the receiver operating characteristic curve.`));

// ---- figures ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("Figures"));
const FIGS = [
  ["multiverse.png", `**Figure 1.** MAKE event rate for all ${N.mv.n} definitions in the MIMIC-IV primary cohort (n=${n0(nPrim)} patients). Upper panel: event rate of each definition, ordered from lowest to highest; blue, missing creatinine counted as no event (n=108 definitions); orange, patients without follow-up creatinine excluded (complete case, n=108); named definitions D1–D7 are labelled. Lower panel: the design choices that make up each definition. KRT, kidney replacement therapy; MAKE, major adverse kidney events.`],
  ["cross_eval.png", `**Figure 2.** Transfer of dedicated models between MAKE definitions, MIMIC-IV test years (n=${n0(nTest)}). Each cell shows the AUROC of the model trained on the row definition when evaluated on the column definition; the diagonal is each definition's own model; all cells share one colour scale. (A) Logistic regression; (B) gradient boosting. C1, death within 30 days; C2, new KRT within 30 days. AUROC, area under the receiver operating characteristic curve.`],
  ["components.png", `**Figure 3.** Component model compared with separate (dedicated) models for each of ${N.mv.n} definitions, MIMIC-IV test years (n=${n0(nTest)}). (A) AUROC of the component model against the AUROC of the model trained for each definition; each point is one definition (n=${N.mv.n} per learner); the solid line is identity and the dashed line marks a loss of 0.02. (B) Calibration intercepts of the component model and the dedicated models; the shaded band is ±0.2; the number of definitions meeting both criteria is given for each learner.`],
  ["external.png", `**Figure 4.** External validation in INSPIRE (n=${n0(nIns)} patients). (A) AUROC of the component model against dedicated models for all ${N.mv.n} definitions; lines as in Figure 3; the number of definitions below the margin is given for each learner. (B) Calibration intercepts of both approaches (shaded band ±0.2). (C) Smoothed (lowess) calibration curves of the gradient-boosting component model for D1–D7, shown between the 1st and 99th percentile of predicted risk; the number of patients per definition is shown in the legend; the diagonal indicates perfect calibration.`],
  ["component_recalibration.png", `**Figure 5.** Local recalibration in INSPIRE (exploratory). Calibration intercept of each of the ${N.mv.n} definitions in the evaluation halves (median over 200 random 50/50 splits) for the component model without updating, with an updated death component (3 parameters) and with updated intercepts of all components (33 parameters), and for dedicated models without updating and with one updated intercept per definition (216 parameters). Each point is one definition (n=${N.mv.n} per group); violins show the distribution; the black line is the median; the shaded band is ±0.2; the percentage of definitions within ±0.2 is shown above each group. (A) Logistic regression; (B) gradient boosting.`],
];
for (const [file, cap] of FIGS) { ch.push(image(file)); ch.push(caption(cap)); }

// ------------------------------------------------------------------ document ----------------------------------------
const doc = new Document({
  creator: "MAKE definitions project", title: TITLE,
  styles: { default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 32, bold: true, font: FONT } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 28, bold: true, font: FONT } }] },
  numbering: { config: [{ reference: "refs", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 540 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: ch,
  }],
});
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(path.join(HERE, "make_component_prediction.docx"), buf);
  console.log(`written make_component_prediction.docx; abstract ~${WORDS.abstract} words; main text ~${WORDS.main} words; ${order.length} references`);
});
