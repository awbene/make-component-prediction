// Journal of Clinical Epidemiology version. Build the manuscript (make_component_prediction_jce.docx) from numbers.json, pubmed_refs.json and the figure PNGs.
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
const TITLE = "One Prediction Model for Many Definitions of a Composite Endpoint: Component-Based Prediction of Major Adverse Kidney Events after Acute Kidney Injury";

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
      out.push(new TextRun({ text: seg, font: FONT, ...base }));
    }
    if (m[1]) out.push(new TextRun({ text: "[" + cite(m[1].split(",").map((s) => s.trim())) + "]", font: FONT, ...base }));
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
ch.push(P("Benedikt Marahrens^1,2^, Oliver Ritter^1,2^, Daniel Patschan^1,2^", { align: AlignmentType.LEFT }));
ch.push(P("^1^University Hospital Brandenburg an der Havel, Internal Medicine 1, Brandenburg an der Havel, Germany; ^2^Brandenburg Medical School Theodor Fontane, Brandenburg, Germany", { align: AlignmentType.LEFT }));
ch.push(P("**Corresponding author:** Dr. med. Benedikt Marahrens, M. Sc., University Hospital Brandenburg an der Havel, Internal Medicine 1, Hochstr. 29, 14770 Brandenburg, Germany. Telephone: 0049 3381 41 1521; Fax: 0049 3381 41 1509; E-mail: b.marahrens@uk-brandenburg.de", { align: AlignmentType.LEFT }));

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
ch.push(H1("Abstract"));
ch.push(abs("Objectives", "Composite endpoints such as major adverse kidney events (MAKE: death, new kidney replacement therapy [KRT] or persistent kidney dysfunction) are defined in many ways. We examined whether prediction models depend on the definition of the composite, and whether models of its components can predict any definition."));
ch.push(abs("Study Design and Setting", `Retrospective cohort study of ${n0(nPrim)} adults with acute kidney injury in the intensive care unit (MIMIC-IV, USA), with external validation in ${n0(nIns)} surgical intensive care patients (INSPIRE, Korea). We built ${N.mv.n} MAKE definitions from six design choices and predicted each 24 hours after kidney injury onset. Dedicated models for each definition (logistic regression, gradient boosting; trained 2008–2016, tested 2017–2022) were compared with a component model (33 submodels for death, KRT, follow-up creatinine measurement and the distribution of creatinine change), a pooled model and a recalibrated single-definition model. The prespecified criterion was a loss in the area under the receiver operating characteristic curve (AUROC) of at most 0.02 and a calibration intercept within ±0.2.`));
ch.push(abs("Results", `With missing creatinine counted as no event, MAKE rates ranged from ${pct(mvNE.min)} to ${pct(mvNE.max)}, and ${pct(N.flip.status_depends_on_definition)} of patients changed status across definitions. Dedicated gradient-boosting models lost a median ${f(-TR("GBM", "none").median)} AUROC on other named definitions; recalibration corrected calibration but not discrimination (${TR("GBM", "intercept").auc_ok} of ${TR("GBM", "intercept").n} pairs within 0.02). The gradient-boosting component model met the criterion for all ${cnPassG} named definitions and, in an extension, for ${cmG.npass} of ${N.mv.n}; a pooled model with definition indicators met it for ${SIM("GBM", "pooled").npass}, a recalibrated single-definition model for ${SIM("GBM", "D1 recalibrated").npass}, and the logistic component model for ${cnPassL} of 7 named definitions. In INSPIRE, discrimination remained similar to that of dedicated models (AUROC difference ${f(range(exG, "d_auroc")[0])} to ${sg(range(exG, "d_auroc")[1])}), but all models overpredicted risk, mainly of death (component model calibration intercepts ${f(eMG.int_min, 1)} to ${f(eMG.int_max, 1)}), and no definition met the criterion.`));
ch.push(abs("Conclusion", "Prediction models for a composite endpoint are specific to its definition: recalibration repairs calibration but not discrimination. Modelling the components, including whether the outcome is measured, lets one model serve many definitions with similar discrimination and shows each component's contribution, but local recalibration remains necessary in new populations."));
ch.push(P(`**Keywords:** composite endpoints; outcome definition; prediction model; multiverse analysis; external validation; acute kidney injury`, { align: AlignmentType.LEFT }));
ch.push(P(`**Running title:** One prediction model for many composite endpoint definitions`, { align: AlignmentType.LEFT }));

ch.push(H1("What is new?"));
const bullet = (t) => new Paragraph({ children: runs(t), bullet: { level: 0 }, spacing: { after: 80, line: 320 } });
ch.push(P("**Key findings**", { align: AlignmentType.LEFT }));
ch.push(bullet(`Across ${N.mv.n} definitions of major adverse kidney events, event rates varied several-fold, and models trained on one definition lost discrimination on others that recalibration could not restore.`));
ch.push(bullet("A component model predicted most definitions as well as dedicated models; a pooled model came close, and external calibration failed for all approaches."));
ch.push(P("**What this adds to what is known**", { align: AlignmentType.LEFT }));
ch.push(bullet("Chains of conditional models can be extended with a predicted outcome distribution and an explicit measurement component, so that any threshold, baseline and missing-data rule can be read from one model."));
ch.push(P("**What is the implication and what should change now?**", { align: AlignmentType.LEFT }));
ch.push(bullet("Prediction studies of composite endpoints should report the exact definition, the handling of missing outcome measurements and the performance for each component."));
ch.push(bullet("Where several definitions are needed, as in trial planning or evidence synthesis, the components can be predicted and combined, but they must be recalibrated locally."));

ch.push(H1("Plain language summary"));
ch.push(P("Studies of patients with acute kidney injury often measure success with a combined outcome: death, the need for dialysis, or lasting loss of kidney function. Researchers define this combined outcome in many different ways. We found that the choice of definition changed which patients had the outcome for one in three patients, and that a prediction model built for one definition ranked patients less well under another. A model that predicts each part separately, including whether a follow-up blood test is done at all, predicted many definitions about as well as models built for each definition. In a hospital in Korea with different patients, however, all models overestimated risk and needed local adjustment."));

// ---- introduction ----
counting = true;
ch.push(H1("Introduction"));
ch.push(P(`Composite endpoints combine several events into one outcome and are common in clinical research, for example major adverse cardiovascular events or, after acute kidney injury (AKI), major adverse kidney events (MAKE): death, new kidney replacement therapy (KRT) or persistent kidney dysfunction [[c:billings,step]]. AKI affects more than half of patients in the intensive care unit (ICU) [[c:hoste]], and MAKE within 30 days was, for example, the primary outcome of the SMART trial [[c:smart]]. Composite endpoints are rarely defined the same way twice. For MAKE, a scoping review found variation in the observation window, the definition of KRT, the threshold for kidney dysfunction, the creatinine value used for assessment, the baseline creatinine and the handling of missing follow-up creatinine [[c:maeda]]; some definitions use a decline in estimated glomerular filtration rate (eGFR) instead of a creatinine ratio [[c:coresh]].`));
ch.push(P(`This heterogeneity is usually discussed as a problem of comparing trials. It may also be a problem for prediction. Several MAKE prediction models have been published, each for one definition [[c:neyra,orakle,wang,luo]]. Whether such a model also predicts another definition is unknown; if it does not, a model can only be reused under its own definition. Researchers often need several definitions at once: when they choose a trial endpoint, estimate event rates for a sample size calculation, or compare studies. Every definition combines the same components, and dysfunction can only be assessed if a follow-up creatinine is measured. Chains of conditional models for several binary outcomes are established [[c:martin]]. We extend this idea with a predicted distribution of creatinine change, from which any threshold and baseline can be read without refitting, and with an explicit model of whether the outcome is measured at all.`));
ch.push(P(`Using a systematic multiverse of MAKE definitions [[c:steegen]], we (1) quantified how much the definition changes who has the outcome; (2) tested whether models transfer between definitions, with and without recalibration; (3) compared a component model with dedicated models, a pooled model and a recalibrated single-definition model against a prespecified criterion; and (4) validated the approaches in an external cohort.`));

// ---- methods ----
ch.push(H1("Methods"));
ch.push(H2("Data sources, protocol and reporting"));
ch.push(P(`This retrospective cohort study used MIMIC-IV version 3.1 (Beth Israel Deaconess Medical Center, Boston, USA; 2008–2022) [[c:mimic]] for development and internal validation, accessed through the reprodICU harmonisation software [[c:reprodicu]], with hospital laboratory, discharge, procedure and death data taken directly from MIMIC-IV. External validation used INSPIRE version 1.4.2 (Seoul National University Hospital, Korea; about 130,000 operations, 2011–2020), which includes laboratory values up to six months after discharge and national death registry data [[c:inspire]]. Both databases are de-identified and were accessed under credentialed data use agreements; the original approvals waived informed consent. Reporting follows TRIPOD+AI [[c:tripod]] (checklist provided as a separate file).`));
ch.push(P(`The protocol was written in stages, each dated before the results it governs (supplement). The definition multiverse and the transfer analysis were fixed first. The component model and its success criterion were specified after the transfer results in the test years had been seen, but before any component model was fitted. The external validation plan was fixed before any external result. Recalibration analyses and analyses added after an internal methodological review are post hoc and labelled as such. The study was not registered.`));
ch.push(H2("Population, landmark and predictors"));
ch.push(P(`We included adults at the first ICU stay in which they developed AKI by KDIGO creatinine or urine output criteria [[c:kdigo]], excluding kidney failure, chronic dialysis, kidney transplantation, nephrostomy and bladder irrigation. The time of the first KDIGO criterion in the ICU was t0, and predictions were made at a landmark 24 hours later; patients who had died, received KRT or left hospital before the landmark were excluded. Baseline creatinine was the lowest value 7–365 days before admission, otherwise the lowest value from admission to t0; eGFR used the CKD-EPI 2021 equation [[c:ckdepi]]. MIMIC-IV reports the admission year as three-year groups; the split between 2016 and 2017 falls on a group boundary. We used 33 predictors available at the landmark (demographics, baseline kidney function, AKI timing and stage, creatinine course, laboratory values, urine output, vasoactive drugs, diuretics, fluid balance and blood pressure; Supplementary Methods; missing values in Supplementary Table S11).`));
ch.push(H2("MAKE definition multiverse"));
ch.push(P(`Every definition was death, KRT or kidney dysfunction after the landmark. We varied six design choices found in the literature [[c:maeda,billings,step,adqi]]: window (until hospital discharge, capped at 30 days; 30 days; 90 days); KRT (any new KRT; KRT dependence at the end of the window); dysfunction threshold (creatinine ≥1.5× or ≥2.0× baseline; eGFR decline ≥25%); assessment (last creatinine in the window; value at the end of the window); missing creatinine (counted as no event; complete case); and baseline (reference; first hospital value; pre-admission value if available, otherwise back-calculated for eGFR 75 ml/min/1.73 m²). This gave 3×2×3×2×2×3 = ${N.mv.n} definitions. Seven named definitions represent common practice (Table 2): D1 is MAKE30 as in SMART [[c:smart]], which ends at hospital discharge (at most 30 days); D2 and D3 change the threshold; D4 uses KRT dependence at discharge; D5 and D6 are MAKE90 with missing creatinine counted as no event or excluded; and D7 uses the hybrid back-calculated baseline. Follow-up creatinine included all hospital, outpatient and readmission values; KRT after discharge was identified from procedure codes, dialysis-status codes and end-stage kidney disease diagnoses on readmission.`));
ch.push(H2("Models"));
ch.push(P(`Logistic regression (log-transformed skewed predictors; median imputation with missing indicators) and histogram-based gradient boosting (native handling of missing values) were trained on 2008–2016 and tested on 2017–2022. Hyperparameters were fixed in advance and identical for all models (learning rate 0.05, 300 iterations, 15 leaves, at least 50 patients per leaf), so that approaches could not differ by tuning. **Dedicated models** were trained for each definition. The **component model** factorised MAKE into parts shared by all definitions: P(MAKE) = P(death) + [1 − P(death)] × P(KRT | alive) + [1 − P(death)] × [1 − P(KRT | alive)] × P(creatinine measured | alive, no KRT) × P(creatinine ≥ cut-off | measured). It comprised 21 binary submodels (death per window; KRT per window and KRT definition; measurement per window, KRT definition and assessment rule) and 12 distribution submodels per learner. The distribution of log(creatinine/baseline) was predicted in full (linear regression with empirical residuals, or gradient-boosted classification over 40 quantile bins), so that any threshold and baseline could be read off. Complete-case probabilities were divided by the probability that MAKE could be determined. Shares of risk due to death, KRT and dysfunction follow this order (a patient with KRT who dies counts as death) and are a hierarchical decomposition, not a causal attribution. Two comparators were added post hoc: the dedicated D1 model with intercept and slope recalibrated to each definition, and one pooled model with indicator variables for the six design choices, trained on 12 randomly sampled definitions per development patient.`));
ch.push(H2("Evaluation"));
ch.push(P(`We report AUROC, Brier score, calibration intercept and slope [[c:achilles,hierarchy]] and smoothed calibration curves, with paired bootstrap CIs for AUROC differences (1,000 resamples) and bootstrap CIs for the named definitions (500 resamples). Transfer between definitions was prespecified as acceptable, and the component model as successful for each of D1–D7, when the AUROC was no more than 0.02 below that of the target definition's dedicated model and the calibration intercept was within ±0.2. A margin of ±0.2 on the logit scale corresponds to an error of about 20% in the predicted odds. The criterion uses point estimates; we report CI lower bounds and avoid claims of non-inferiority where they fall below −0.02. Applying the criterion to all ${N.mv.n} definitions extends the protocol. Post hoc, we repeated the transfer analysis after recalibrating the intercept, or the intercept and slope, on cross-fitted development predictions, and without D6, whose denominator differs; validated each component on its own risk set; examined results by AKI criterion, stage, sex and ethnicity; and estimated MAKE "if every survivor had a follow-up creatinine" by setting P(measured) to 1 and comparing with inverse-probability-weighted complete-case outcomes.`));
ch.push(H2("External validation and recalibration"));
ch.push(P(`INSPIRE contains surgical patients admitted to the ICU after an operation. Because urine output, drug doses and detailed diagnoses were largely unavailable, we built a harmonised MIMIC-IV cohort with creatinine-defined AKI and 21 predictors available in both data sets, fitted it on all MIMIC-IV years and applied it unchanged to INSPIRE. Prespecified sensitivity analyses compared cardiothoracic with other surgery and applied the original 33-predictor models. Post hoc, we evaluated the harmonised models across MIMIC-IV ICU types and fitted a cohort membership model [[c:debray]]. INSPIRE codes laboratory values into about 21 representative values per test and age into 5-year groups; we quantified the effect by coding the MIMIC-IV test years in the same way, without recomputing AKI onset or cohort entry (Supplementary Methods). Local updating was explored post hoc in 200 random 50/50 splits of INSPIRE [[c:janssen,vergouwe]]: the component model by intercepts for death only (3 parameters) or for each component (33 parameters; the dysfunction shift estimated at 1.5× with the reference baseline and applied to all thresholds), against one intercept per dedicated model and against intercept-and-slope updates.`));
ch.push(H2("Statistical analysis"));
ch.push(P(`Continuous variables were assessed by visual inspection of histograms (Supplementary Figure S1); because most were skewed, they are summarised as median (IQR) and compared with the Mann–Whitney U test. Categorical variables were compared with Pearson's chi-square test without continuity correction [[c:lydersen]]; Table 1 also gives standardised mean differences (SMD). Variance shares of the design choices depend on the levels chosen, each weighted equally. No formal sample size calculation was performed; with ${exG[0].events} MAKE30 events, the external cohort was below the sizes recommended for precise estimation of calibration [[c:rileyss]]. Analyses used Python 3 (pandas, numpy, scipy, statsmodels, scikit-learn); the complete code, including cohort construction, is in the supplement.`));

// ---- results ----
ch.push(H1("Results"));
ch.push(H2("Cohorts"));
ch.push(P(`Of ${n0(nCoh)} first ICU stays with AKI in MIMIC-IV, ${n0(nPrim)} patients were eligible at the landmark (development ${n0(nDev)}; test ${n0(nTest)}; Supplementary Table S1); in ${T1("   Stage 0 (no creatinine criterion; AKI by urine output)", "MIMIC-IV primary").replace(/.*\(/, "").replace(")", "")}% AKI was defined by urine output alone. The harmonised cohort included ${n0(nHar)} patients. In INSPIRE, ${n0(nIns)} of ${n0(nInsStays)} ICU stays after surgery met the criteria (${pv(T1("   Cardiothoracic surgery", "INSPIRE"))} after cardiothoracic surgery; ${pv(T1("Emergency surgery, n (%)", "INSPIRE"))} emergency surgery). INSPIRE patients were younger and lighter, had spent longer in hospital before the ICU, had less severe AKI and died far less often (30-day mortality ${pv(T1("Death within 30 days, n (%)", "INSPIRE"))} vs ${pv(T1("Death within 30 days, n (%)", "MIMIC-IV harmonised"))}; SMD ${T1("Death within 30 days, n (%)", "SMD")}; Table 1). Among patients discharged alive, a creatinine was measured within 30 days after discharge in ${pv(T1("   among patients discharged alive, n (%)", "INSPIRE"))} vs ${pv(T1("   among patients discharged alive, n (%)", "MIMIC-IV harmonised"))}. KRT before the landmark excluded ${pct(nKrtI / entI)} of otherwise eligible INSPIRE patients and ${pct(nKrtH / entH)} in MIMIC-IV.`));
ch.push(H2("The definition changes who has the outcome"));
ch.push(P(`Across the 108 definitions that count missing creatinine as no event, the MAKE rate ranged from ${pct(mvNE.min)} to ${pct(mvNE.max)}; complete-case definitions, which drop survivors without follow-up creatinine, ranged from ${pct(mvCC.min)} to ${pct(mvCC.max)} (Figure 1). The window (${pct(N.anova.W, 0)} of the variance between definitions) and the handling of missing creatinine (${pct(N.anova.M, 0)}) mattered most, followed by the assessment rule (${pct(N.anova.A, 0)}), the threshold (${pct(N.anova.T, 0)}) and the baseline (${pct(N.anova.B, 1)}); the KRT definition hardly mattered (${pct(N.anova.K, 1)}), and ${pct(N.anova.Residual, 0)} came from interactions. Across the 108 no-event definitions, ${pct(N.flip.status_depends_on_definition)} of patients had MAKE under some definitions but not under others. Agreement between named definitions ranged from κ=${f(N.kappa.min, 2)} to κ=0.96.`));
ch.push(H2("Dedicated models lose discrimination on other definitions"));
ch.push(P(`Dedicated gradient-boosting models reached test AUROCs of ${f(range(ownG, "auroc")[0])}–${f(range(ownG, "auroc")[1])} for D1–D7 (logistic regression ${f(range(ownL, "auroc")[0])}–${f(range(ownL, "auroc")[1])}; Table 2). Applied to another named definition, a gradient-boosting model lost a median ${f(-TR("GBM", "none").median)} AUROC (worst ${f(TR("GBM", "none").min)}; logistic regression ${f(-TR("LR", "none").median)}; Figure 2). The AUROC part of the criterion was met in ${TR("GBM", "none").auc_ok} of ${TR("GBM", "none").n} pairs (${TR("GBM", "none").auc_ok_ci} with the CI lower bound above −0.02) for gradient boosting and ${TR("LR", "none").auc_ok} for logistic regression. Recalibrating the intercept to the target definition brought ${TR("GBM", "intercept").cal_ok} of ${TR("GBM", "intercept").n} pairs within ±0.2 but could not change discrimination, so that ${TR("GBM", "intercept").both} (gradient boosting) and ${TR("LR", "intercept").both} (logistic regression) pairs met the full criterion; a slope update changed nothing (Supplementary Table S10). Without D6 the median loss was ${f(-TR("GBM", "none", true).median)}.`));
ch.push(H2("One component model for many definitions"));
ch.push(P(`The gradient-boosting component model met the prespecified criterion for all ${cnPassG} named definitions (Table 2; Figure 3): AUROC differences ${f(range(cnG, "d_auroc")[0])} to ${sg(range(cnG, "d_auroc")[1])} (CI lower bounds ≥${f(range(cnG, "lo")[0])}), calibration intercepts ${f(range(cnG, "cal_int_assembled")[0], 2)} to ${f(range(cnG, "cal_int_assembled")[1], 2)}, but calibration slopes lower than those of dedicated models (${f(range(cnG, "cal_slope_assembled")[0], 2)}–${f(range(cnG, "cal_slope_assembled")[1], 2)} vs ${f(range(cnG, "cal_slope_dedicated")[0], 2)}–${f(range(cnG, "cal_slope_dedicated")[1], 2)}; Supplementary Figure S4, Table S7). The logistic component model discriminated slightly better than dedicated logistic models (median ${sg(cmL.median)}) but overpredicted several definitions and met the criterion for ${cnPassL} of 7. Across all ${N.mv.n} definitions, ${cmG.npass} met the criterion with gradient boosting (${cmL.npass} with logistic regression). Among the comparators (Table 3), the recalibrated D1 model lost a median ${f(-SIM("GBM", "D1 recalibrated").d_median)} AUROC and met the criterion for ${SIM("GBM", "D1 recalibrated").npass} definitions; the pooled gradient-boosting model came close to the component model (${SIM("GBM", "pooled").npass} definitions), the pooled logistic model did not (${SIM("LR", "pooled").npass}).`));
ch.push(P(`On their own risk sets, the gradient-boosting components discriminated well (median AUROC: death ${f(CV(PT, "GBM", C_D).auroc_med, 2)}, KRT ${f(CV(PT, "GBM", C_K).auroc_med, 2)}, measurement ${f(CV(PT, "GBM", C_M).auroc_med, 2)}, dysfunction ${f(CV(PT, "GBM", C_F).auroc_med, 2)}; Supplementary Table S6). Death was well calibrated, but the gradient-boosting KRT submodels underpredicted KRT (intercepts ${f(CV(PT, "GBM", C_K).int_min, 2)} to ${f(CV(PT, "GBM", C_K).int_max, 2)}; slopes about ${f(CV(PT, "GBM", C_K).slope_med, 2)}), most for KRT dependence with 63–72 events, and the logistic dysfunction submodels overpredicted dysfunction (median intercept ${f(CV(PT, "LR", C_F).int_med, 2)}). As a hierarchical decomposition, ${pct(SH("GBM", DEFS[0]).death, 0)} of the predicted MAKE30 risk came from death, ${pct(SH("GBM", DEFS[0]).krt, 0)} from KRT and ${pct(SH("GBM", DEFS[0]).dysfunction, 0)} from dysfunction (MAKE90: ${pct(SH("GBM", DEFS[4]).death, 0)} death). Results were similar in creatinine-defined AKI (AUROC differences ${f(STR("AKI criterion: creatinine by landmark", "GBM").d_min)} to ${sg(STR("AKI criterion: creatinine by landmark", "GBM").d_max)}), across KDIGO stages, sex and ethnicity (Supplementary Table S8), and in the harmonised cohort (${inPassG} of 7 named definitions; Supplementary Table S9). For the estimand "every survivor measured", the component model predicted a median ${pct(IPW(PT, "GBM").mean_pred_all)} against ${pct(IPW(PT, "GBM").ipw_observed)} observed after inverse-probability weighting (no-event definitions ${pct(IPW(PT, "GBM").rate_no_event)}; complete case ${pct(IPW(PT, "GBM").rate_complete_case)}; Supplementary Table S13).`));
ch.push(H2("External validation"));
ch.push(P(`In INSPIRE, discrimination of the gradient-boosting component model was similar to that of dedicated models (AUROC differences for D1–D7 ${f(range(exG, "d_auroc")[0])} to ${sg(range(exG, "d_auroc")[1])}; CI lower bounds down to ${f(range(exG, "lo")[0])}; AUROCs ${f(range(exG, "auroc_assembled")[0])}–${f(range(exG, "auroc_assembled")[1])}), and ${exBelowG.n_below} of ${N.mv.n} definitions fell below −0.02 (Figure 4A). Dedicated models applied to other definitions again lost discrimination (median ${f(-N.ext_cross.GBM.median)}). Calibration failed: no named definition met the criterion with either learner. The component model overpredicted MAKE (intercepts ${f(range(exG, "cal_int_assembled")[0], 2)} to ${f(range(exG, "cal_int_assembled")[1], 2)} for D1–D7; slopes ${f(range(exG, "cal_slope_assembled")[0], 2)}–${f(range(exG, "cal_slope_assembled")[1], 2)}), as did the dedicated models (median intercept ${f(eMG.int_med_ded, 2)}; Figure 4B–C), mainly through death (death component intercepts ${f(CV(IN, "GBM", C_D).int_min, 2)} to ${f(CV(IN, "GBM", C_D).int_max, 2)}; 90-day death predicted for ${pct(get(N.ext_share, { fit: "external", learner: "GBM", definition: DEFS[4] }).death * get(N.ext_share, { fit: "external", learner: "GBM", definition: DEFS[4] }).mean_risk, 0)} of patients, observed in ${pv(T1("Death within 90 days, n (%)", "INSPIRE"))}). Overprediction was larger after cardiothoracic surgery (intercepts ${f(range(ctsG, "cal_intercept")[0], 2)} to ${f(range(ctsG, "cal_intercept")[1], 2)}) than after other surgery (${f(range(othG, "cal_intercept")[0], 2)} to ${f(range(othG, "cal_intercept")[1], 2)}), and was also present in the MIMIC-IV cardiovascular ICU (${f(surCV.int_min, 2)} to ${f(surCV.int_max, 2)}) but not in medical or mixed ICUs. A membership model separated the cohorts almost perfectly, even after coding MIMIC-IV values (AUROC ${f(MEM.auroc_coded_all21, 3)}). The original 33-predictor models gave similar results (Supplementary Table S3), and applying INSPIRE's value coding to MIMIC-IV changed AUROC by ${f(B.d_auroc_min)} to ${sg(B.d_auroc_max)} and intercepts by ${f(B.d_int_min, 2)} to ${sg(B.d_int_max, 2)} (Supplementary Table S4).`));
ch.push(H2("Local recalibration (exploratory)"));
ch.push(P(`Updating only the death component moved the median intercept across definitions from ${f(CRM("GBM", K.none).int_med, 2)} to ${f(CRM("GBM", K.death).int_med, 2)}. Updating each component (33 parameters) brought the median intercept of ${pct(CRM("GBM", K.comp).share_ok, 0)} of definitions within ±0.2 (Figure 5), with ${pct(BYT("GBM", K.comp, "cr1.5"), 0)} at the 1.5× threshold but ${pct(BYT("GBM", K.comp, "cr2.0"), 0)} at 2.0× and ${pct(BYT("GBM", K.comp, "egfr25"), 0)} for eGFR. Within single evaluation halves of about 900 patients, ${pct(SPL("GBM", K.comp).mean, 0)} of results were within ±0.2, against ${pct(SPL("GBM", K.ded).mean, 0)} for dedicated models with one updated intercept each. One intercept per definition calibrated every definition in the median, whether applied to the dedicated or the component model. Intercept updates left slopes below 1 (median ${f(CRM("GBM", K.comp).slope_med, 2)}); slope updates of dedicated models corrected this (${f(CRM("GBM", K2.ded2).slope_med, 2)}), whereas slope updates of individual components overshot (${f(CRM("GBM", K2.comp2).slope_med, 2)}; Supplementary Table S5).`));

// ---- discussion ----
ch.push(H1("Discussion"));
ch.push(P(`Reasonable definitions of one composite endpoint differed several-fold in event rate and disagreed on the status of one in three patients. Models trained on one definition lost discrimination on others, and recalibration did not restore it. A gradient-boosting component model, built from submodels for death, KRT, measurement and the distribution of creatinine change, predicted the named definitions as well as dedicated models and met the same criterion for most of the ${N.mv.n} definitions; the logistic version did not, and a pooled model came close. In a surgical cohort with a very different case mix, discrimination remained similar but no approach was calibrated.`));
ch.push(P(`Definitional heterogeneity of composite endpoints is usually treated as a problem of comparing trials [[c:maeda]]. Our results show that it also limits the reuse of prediction models. Because event rates differ, a transferred model is expected to be miscalibrated, and this was easily corrected. The loss in discrimination, a median ${f(-TR("GBM", "none").median)} AUROC and up to ${f(-TR("GBM", "none").min, 2)}, persisted after recalibration and is therefore a property of the definition, not of the event rate: different definitions rank patients differently. Users of published MAKE models [[c:neyra,orakle,wang,luo]] should adopt the exact definition, including how missing follow-up creatinine was handled, and developers should report it.`));
ch.push(P(`Similar discrimination of component and dedicated models is partly expected, because the component model is a chain-rule factorisation of the same labels in the same patients [[c:martin]]. A pooled model with indicators for the design choices performed almost as well, so the component model's advantage lies less in accuracy than in what it offers. It reads any threshold or baseline from one predicted creatinine distribution (in principle also outside our grid, which we did not test), it makes the measurement process explicit, and it reports each component, which matters because a MAKE prediction dominated by death says little about kidney recovery [[c:adqi]]. Component checks showed errors that the composite hides: underprediction of rare KRT dependence by gradient boosting and overprediction of dysfunction by logistic regression, partly cancelling in MAKE. Calibration slopes below those of dedicated models point to overfitting with fixed hyperparameters; tuning and penalisation of rare components should be tested.`));
ch.push(P(`Modelling measurement exposes a choice that composite endpoints usually hide. Counting missing creatinine as no event lowers the predicted risk of patients unlikely to be tested, while complete-case definitions select sicker patients; fewer than four in ten MIMIC-IV survivors had a creatinine within 30 days after discharge, in line with low follow-up rates after AKI [[c:siew]], and whether a test is ordered is itself informative [[c:agniel]]. The estimand "every survivor measured" avoids both problems and follows directly from the component model. The same issue applies to any composite with a measured component, such as a biomarker threshold within a cardiovascular composite.`));
ch.push(P(`The external validation shows the limits of transporting any model to a different population [[c:debray,riley,finlayson]]. INSPIRE patients, mostly after cardiothoracic surgery, a group in which AKI has distinct causes and course [[c:csaki,csaki2]], were almost perfectly separable from MIMIC-IV patients, and the same models overpredicted in the MIMIC-IV cardiovascular ICU; part of the miscalibration therefore reflects case mix, which one external hospital cannot separate from setting. With ${exG[0].events} MAKE30 events, INSPIRE was also small for precise calibration [[c:rileyss]]. Errors sat in identifiable components, mainly death, and 33 local parameters calibrated most definitions at once; but single half-samples often missed the target even for dedicated models, one dysfunction shift did not fit all thresholds, and slope updates worked for dedicated models but not for individual components [[c:vergouwe]]. A user of a single definition is better served by a dedicated model with one updated intercept.`));
ch.push(P(`Strengths of this study are the systematic multiverse, temporal and external validation, prespecified criteria, simpler comparators and validation of each component. Limitations are that both data sets are single-centre and retrospective; the component model was specified after the transfer results were seen, and several analyses are post hoc; KRT after discharge was identified only from readmissions to the same hospital; most primary-cohort patients had AKI by urine output alone; the external cohort was small, purely surgical, required reduced predictors and a creatinine-only AKI definition, excluded more patients for KRT before the landmark, and coded its laboratory values in ways that affect cohort entry; hyperparameters were not tuned; event timing was not modelled; and the fitted models cannot be shared.`));
ch.push(P(`Prediction studies of composite endpoints should state the exact definition, handle missing outcome measurements explicitly and report performance for each component. Where several definitions are needed, as in trial planning or evidence synthesis, predicting and combining the components offers one model for all of them, provided its components are recalibrated in each new population.`));
counting = false;

// ---- declarations (Elsevier) ----
ch.push(H1("Declarations"));
ch.push(P("**CRediT authorship contribution statement:** **Benedikt Marahrens:** Conceptualization, Methodology, Software, Formal analysis, Data curation, Visualization, Project administration, Writing – original draft, Writing – review & editing. **Oliver Ritter:** Resources, Supervision, Writing – review & editing. **Daniel Patschan:** Methodology, Validation, Writing – review & editing.", { align: AlignmentType.LEFT }));
ch.push(P("**Declaration of competing interest:** The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.", { align: AlignmentType.LEFT }));
ch.push(P("**Funding:** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.", { align: AlignmentType.LEFT }));
ch.push(P("**Ethics statement:** MIMIC-IV and INSPIRE were approved by the institutional review boards of the contributing institutions, which waived informed consent for the de-identified data. The authors completed credentialed access and signed the data use agreements. The study was conducted in accordance with the Declaration of Helsinki. Because only these de-identified, publicly available databases were analysed and no data were collected from patients, no additional approval by a local ethics committee was required. Sex was used as recorded in the health records (female or male); gender identity was not recorded.", { align: AlignmentType.LEFT }));
ch.push(P("**Data availability:** MIMIC-IV and INSPIRE are available to credentialed users on PhysioNet. The complete analysis code, including cohort construction, and the dated protocol are provided in the supplement and at https://github.com/awbene/make-component-prediction (archived on Zenodo, doi:10.5281/zenodo.25836191). Fitted models cannot be shared under the data use agreements.", { align: AlignmentType.LEFT }));
ch.push(P("**Patient and public involvement:** None.", { align: AlignmentType.LEFT }));
ch.push(P("**Declaration of generative AI and AI-assisted technologies in the writing process:** During the preparation of this work the authors used Claude (Anthropic), through the Claude Code agent, to write and run analysis code under the authors' instructions, to search and format references, to draft and edit the manuscript text, and to generate an automated critical review of an earlier draft. All data remained on local computers; only aggregate results were processed by the tool. After using this tool, the authors checked the code, the results and every reference, reviewed and edited the content as needed, and take full responsibility for the content of the published article.", { align: AlignmentType.LEFT }));

// ---- references ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("References"));
// JCE (Elsevier) reference style has no PMIDs; they stay in refs/pubmed_refs.json for checking
for (const k of order) ch.push(new Paragraph({ numbering: { reference: "refs", level: 0 }, children: runs(REFS[k].replace(/\s*PMID: \d+\.?/g, ""), { size: 20 }), spacing: { after: 80 } }));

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
  ["cross_eval.png", `**Figure 2.** Transfer of dedicated models between MAKE definitions, MIMIC-IV test years (n=${n0(nTest)}). Each cell shows the AUROC of the model trained on the row definition when evaluated on the column definition; the diagonal is each definition's own model. Left, logistic regression; right, gradient boosting. C1, death within 30 days; C2, new KRT within 30 days. AUROC, area under the receiver operating characteristic curve.`],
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
  fs.writeFileSync(path.join(HERE, "make_component_prediction_jce.docx"), buf);
  console.log(`written make_component_prediction_jce.docx; abstract ~${WORDS.abstract} words; main text ~${WORDS.main} words; ${order.length} references`);
});
