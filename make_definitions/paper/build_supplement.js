// Build the supplement (make_component_prediction_supplement.docx): supplementary methods, tables, figures and the
// complete analysis code. Run: python collect_numbers.py && NODE_PATH=./node_modules node build_supplement.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, PageNumber, Footer, Table, TableRow,
  TableCell, WidthType, ShadingType, BorderStyle, ImageRun, PageBreak,
} = require("docx");

const HERE = __dirname, ROOT = path.join(HERE, ".."), FIG = path.join(ROOT, "figures");
const N = JSON.parse(fs.readFileSync(path.join(HERE, "numbers.json"), "utf8"));
const FONT = "Arial";
const JCE = process.env.VARIANT === "jce";
const TITLE = JCE ? "One Prediction Model for Many Definitions of a Composite Endpoint: Component-Based Prediction of Major Adverse Kidney Events after Acute Kidney Injury" : "Component-Based Prediction of Major Adverse Kidney Events Across Definitions after Acute Kidney Injury in Intensive Care: A Retrospective Multicohort Study";
const z0 = (x, d) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x);
const f = (x, d = 3) => (x === null || x === undefined ? "NA" : (z0(x, d) < 0 ? "−" : "") + Math.abs(Number(x)).toFixed(d));
const sg = (x, d = 3) => (z0(x, d) >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const n0 = (x) => Number(x).toLocaleString("en-US");
const get = (arr, cond) => {
  const r = arr.find((o) => Object.entries(cond).every(([k, v]) => o[k] === v));
  if (!r) throw new Error("missing " + JSON.stringify(cond));
  return r;
};
const DEFS = ["D1 MAKE30-SMART", "D2 MAKE30 cr1.5x", "D3 MAKE30 eGFR-25%", "D4 MAKE-discharge", "D5 MAKE90",
  "D6 MAKE90 complete-case", "D7 MAKE30-SMART back-calc"];

const P = (t, o = {}) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 22, ...o })], spacing: { after: 120, line: 300 }, alignment: AlignmentType.JUSTIFIED });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })], spacing: { before: 360, after: 160 } });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })], spacing: { before: 240, after: 120 } });
const border = { style: BorderStyle.SINGLE, size: 4, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, fs = 16) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (txt, w, head, first) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: "D5E8F0", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ alignment: first ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(txt), font: FONT, size: fs, bold: head })] })],
  });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true, i === 0)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, i === 0)) }))] });
}
const note = (t) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 16 })], spacing: { before: 60, after: 240 }, alignment: AlignmentType.JUSTIFIED });
const caption = (t) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 20 })], spacing: { before: 80, after: 280 }, alignment: AlignmentType.JUSTIFIED });
function image(file, widthIn = 6.5) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const W = Math.round(widthIn * 96);
  return new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data: buf, transformation: { width: W, height: Math.round(W * h / w) } })] });
}
function code(file) {
  const src = fs.readFileSync(path.join(ROOT, file), "utf8").replace(/\t/g, "    ").split("\n");
  return src.map((line) => new Paragraph({ spacing: { after: 0, line: 240 },
    children: [new TextRun({ text: line.length ? line : " ", font: "Courier New", size: 20 })] }));
}

const today = new Date().toISOString().slice(0, 10);
const ch = [];
ch.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: "Supplementary Material", bold: true, size: 32, font: FONT })] }));
ch.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 }, children: [new TextRun({ text: `${TITLE} — ${today}`, italics: true, size: 22, font: FONT })] }));
ch.push(H1("Contents"));
for (const t of ["Supplementary Methods", "Supplementary Table S1. Patient flow", "Supplementary Table S2. Named definitions, logistic regression",
  "Supplementary Table S3. External validation, sensitivity analyses", "Supplementary Table S4. Effect of INSPIRE value coding (MIMIC-IV test years)",
  "Supplementary Table S5. Local recalibration in INSPIRE, named definitions",
  "Supplementary Table S6. Validation of each component", "Supplementary Table S7. Named definitions with 95% confidence intervals",
  "Supplementary Table S8. Subgroups in the MIMIC-IV test years", "Supplementary Table S9. Harmonised MIMIC-IV test years",
  "Supplementary Table S10. Transfer between named definitions with and without recalibration",
  "Supplementary Table S11. Missing predictor values", "Supplementary Table S12. MIMIC-IV ICU types and cohort membership",
  "Supplementary Table S13. Estimand 'all survivors measured'",
  "Supplementary Figure S1. Histograms of continuous variables",
  "Supplementary Figure S2. Logistic regression coefficients by definition", "Supplementary Figure S3. Death-only recalibration",
  "Supplementary Figure S4. Smoothed calibration curves, MIMIC-IV test years", "Study protocol (PROTOCOL.md, dated sections 1–15)",
  "Code availability (public repository; scripts behind each result)"]) ch.push(P("• " + t));

// ---- supplementary methods ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("Supplementary Methods"));
ch.push(H2("Predictors (33; harmonised set of 21 marked *)"));
ch.push(P("Age*, female sex*, weight*, baseline creatinine*, baseline eGFR*, baseline from before admission (yes/no)*, AKI onset time after ICU admission*, hospital days before ICU admission*, discharge from the ICU before the landmark*, AKI first detected by creatinine, maximum KDIGO creatinine stage*, maximum urine output stage, maximum overall stage, creatinine at the landmark*, ratio to baseline*, peak ratio*, creatinine slope from t0 − 24 hours to the landmark*, blood urea nitrogen*, potassium*, bicarbonate*, lactate*, haemoglobin*, mean urine output (ml/kg/h), hours with urine output <0.5 and <0.3 ml/kg/h, hours of anuria, urine output coverage, vasopressor hours, inotrope hours, furosemide-equivalent dose, net fluid balance, mean and 5th percentile of mean arterial pressure*. Laboratory values were the last value up to the landmark; time-varying summaries covered t0 − 24 hours to the landmark. Logistic regression used log-transformed creatinine values, ratios, urea, lactate, drug and urine summaries."));
ch.push(H2("Outcome components"));
ch.push(P("Death: in-hospital death time, otherwise the date of death after discharge (MIMIC-IV: state death records linked to the hospital; INSPIRE: national registry), set to midday and not before discharge. KRT in the ICU: haemodialysis, CRRT, peritoneal dialysis or ultrafiltration records; after ICU discharge: KRT procedure codes during the index stay and, on readmissions, KRT procedure codes, dialysis-status codes (Z99.2, V45.11) or end-stage kidney disease diagnoses (N18.6, 585.6) (MIMIC-IV), or the dialysis/CRRT flag in ward and ICU charting (INSPIRE). KRT dependence: KRT within the 72 hours before the end of the index stay or window, or after discharge within the window. Follow-up creatinine: all values after the landmark up to day 120 from any setting of the same hospital."));
ch.push(H2("Component model"));
ch.push(P("Baselines: reference = lowest value 7–365 days before admission, otherwise lowest value from admission to t0; first = first hospital value; back-calculated = the pre-admission value if available (41.6% of the primary cohort), otherwise back-calculated for eGFR 75 ml/min/1.73 m² (a hybrid). For each learner, 21 binary submodels and 12 distribution submodels: 3 death models (one per window), 6 KRT models (window × KRT definition; fitted in patients alive at the end of the window), 12 measurement models and 12 distribution models (window × KRT definition × assessment rule; fitted in patients alive without KRT, and additionally with a measured creatinine for the distribution). The distribution of z = log(assessed creatinine / reference baseline) was predicted by linear regression with the empirical residual distribution (logistic-regression variant) or by a gradient-boosted multiclass model over 40 quantile bins with a piecewise-linear cumulative distribution (gradient-boosting variant). For a threshold c and baseline b, P(dysfunction | measured) = P(z ≥ log(c·b / reference baseline)); for the eGFR threshold c is the creatinine at which eGFR is 75% of the baseline eGFR. Complete-case probabilities were divided by P(death) + P(no death)·P(KRT) + P(no death)·P(no KRT)·P(measured)."));
ch.push(H2("INSPIRE harmonisation and value coding"));
ch.push(P("INSPIRE lists ICU admissions within 24 hours after surgery. AKI onset was defined by the KDIGO creatinine criterion with the same algorithm as in MIMIC-IV. Kidney failure was excluded by baseline eGFR <15 ml/min/1.73 m² and chronic dialysis by a dialysis record before the index admission; kidney transplantation, nephrostomy and bladder drainage by ICD-10-PCS codes of the operations. Mean arterial pressure came from non-invasive measurements only. INSPIRE reports laboratory values as about 12–21 representative values per test (5% quantile groups) and age in 5-year groups; creatinine takes the values 0.41, 0.47, 0.53, 0.58, 0.61, 0.65, 0.68, 0.71, 0.74, 0.77, 0.80, 0.84, 0.88, 0.92, 0.98, 1.05, 1.15, 1.33, 1.68, 3.03 and 5.54 mg/dl. To estimate the effect of this coding, all laboratory values and age in the MIMIC-IV test years were mapped to the nearest INSPIRE value, labels and features were recomputed and the models were re-evaluated (AKI onset and KDIGO stage were not recomputed)."));
ch.push(H2("Protocol and deviations"));
ch.push(P("The full protocol with dates is reproduced at the end of this supplement. Sections 1–8 (Part 1: definition multiverse and transfer) were written before the definition and model analyses. Section 9 (Part 2: component model and its success criterion) was written after the Part 1 test-year results had been seen, but before any component model was fitted. The external validation plan (sections 10–11) was written before any external model result. Recalibration (sections 12–13), the coding sensitivity analysis (section 14) and the revision analyses (section 15) were added afterwards and are reported as post hoc. Deviations: an additional exclusion of patients discharged from hospital before the landmark (n=916); log transforms for logistic regression; INSPIRE-specific harmonisation as above."));

// ---- Table S1 flow ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("Supplementary Table S1. Patient flow"));
const flowRows = [];
const addFlow = (name, fl) => { flowRows.push([`**${name}**`, ""]); for (const [k, v] of Object.entries(fl)) flowRows.push([k.replace(/\(T0_MODE=cr\)/, ""), n0(v)]); };
addFlow("MIMIC-IV primary cohort", N.flow); addFlow("MIMIC-IV harmonised cohort (creatinine-defined AKI)", N.flow_cr); addFlow("INSPIRE", N.flow_ins);
ch.push(table(["Step", "n"], flowRows.map((r) => [r[0].replace(/\*\*/g, ""), r[1]]), [7600, 1400]));
ch.push(note("MIMIC-IV first ICU stays with AKI come from 94,458 ICU stays after exclusion of minors, kidney failure, chronic dialysis, kidney transplantation, nephrostomy, bladder irrigation, missing weight and missing ICU length of stay (86,630 eligible stays). KRT, kidney replacement therapy."));

// ---- Table S2 LR named ----
ch.push(H1("Supplementary Table S2. Named definitions, logistic regression"));
const t2 = DEFS.map((d) => {
  const c = get(N.comp_named, { learner: "LR", definition: d }), e = get(N.ext_named, { fit: "external", learner: "LR", definition: d });
  return [d, `${f(c.auroc_assembled)} / ${f(c.auroc_dedicated)}`, `${sg(c.d_auroc)} (${f(c.lo)} to ${f(c.hi)})`, `${f(c.cal_int_assembled, 2)} / ${f(c.cal_slope_assembled, 2)}`, c.passed ? "yes" : "no",
    `${f(e.auroc_assembled)} / ${f(e.auroc_dedicated)}`, `${sg(e.d_auroc)} (${f(e.lo)} to ${f(e.hi)})`, `${f(e.cal_int_assembled, 2)} / ${f(e.cal_int_dedicated, 2)}`];
});
ch.push(table(["Definition", "MIMIC-IV AUROC component / dedicated", "ΔAUROC (95% CI)", "Intercept / slope (component)", "Criterion met", "INSPIRE AUROC component / dedicated", "ΔAUROC (95% CI)", "Intercept component / dedicated"],
  t2, [2000, 1200, 1400, 1100, 800, 1200, 1400, 1100], 14));
ch.push(note("MIMIC-IV primary cohort, test years 2017–2022; INSPIRE external validation with harmonised models. Criterion: ΔAUROC ≥−0.02 and calibration intercept within ±0.2."));

// ---- Table S3 sensitivity ----
ch.push(H1("Supplementary Table S3. External validation in INSPIRE: sensitivity analyses"));
const subsets = ["all INSPIRE", "no capped creatinine", "cardiothoracic surgery", "other surgery"];
const t3 = [];
for (const l of ["GBM", "LR"]) for (const fit of ["external", "orig"]) for (const s of subsets) {
  const a = DEFS.map((d) => get(N.ext_sens, { subset: s, fit, learner: l, definition: d.slice(0, 2) }));
  const dd = DEFS.map((d) => get(N.ext_sens_ded, { subset: s, fit, learner: l, definition: d.slice(0, 2) }));
  const rngA = (arr, k, dg = 3) => `${f(Math.min(...arr.map((r) => r[k])), dg)} to ${f(Math.max(...arr.map((r) => r[k])), dg)}`;
  t3.push([l === "GBM" ? "Gradient boosting" : "Logistic regression", fit === "external" ? "Harmonised (21 predictors)" : "Original (33 predictors)", `${s} (n=${n0(a[0].n_subset)})`,
    rngA(a, "auroc"), rngA(dd, "auroc"), rngA(a, "cal_intercept", 2), rngA(dd, "cal_intercept", 2)]);
}
ch.push(table(["Learner", "Model", "Subset", "AUROC component (D1–D7 range)", "AUROC dedicated", "Intercept component", "Intercept dedicated"], t3, [1500, 1700, 2100, 1100, 1100, 1000, 1000], 14));
ch.push(note("'No capped creatinine' excludes patients with any creatinine at the lowest or highest INSPIRE code. Original models: primary MIMIC-IV cohort, development years, missing predictors left missing (median imputation with indicator for logistic regression; native handling for gradient boosting)."));

// ---- Table S4 coding ----
ch.push(H1("Supplementary Table S4. Effect of INSPIRE value coding in the MIMIC-IV harmonised test years"));
const t4 = N.bin_labels.map((r) => [r.definition, pct(r.rate_original), pct(r.rate_coarsened), f(r.kappa, 2), n0(r.lost), n0(r.gained)]);
ch.push(table(["Definition", "MAKE rate, original values", "MAKE rate, coded values", "κ", "Events lost", "Events gained"], t4, [3200, 1300, 1300, 900, 1100, 1100]));
ch.push(note(`n=${n0(N.flow_cr["test (>= 2017)"])}. With coded labels and features, AUROC changed by ${f(N.bin.d_auroc_min)} to ${sg(N.bin.d_auroc_max)} and calibration intercepts by ${f(N.bin.d_int_min, 2)} to ${sg(N.bin.d_int_max, 2)} (both learners, component and dedicated models, D1–D7).`));

// ---- Table S5 recalibration ----
ch.push(H1("Supplementary Table S5. Local recalibration in INSPIRE, named definitions (exploratory)"));
const KINDS = [["assembled, death-only (3)", "Component, death only (3)"], ["assembled, per-component (33)", "Component, intercept per component (33)"],
  ["assembled, per-component intercept+slope (66)", "Component, intercept + slope per component (66)"], ["assembled, per-definition intercept (216)", "Component, intercept per definition (216)"],
  ["dedicated, per-definition intercept (216)", "Dedicated, intercept each (216)"], ["dedicated, per-definition intercept+slope (432)", "Dedicated, intercept + slope each (432)"]];
const t5 = [];
for (const l of ["GBM", "LR"]) for (const d of DEFS) {
  const row = [l === "GBM" ? "GB" : "LR", d];
  for (const [k] of KINDS) { const r = get(N.comprecal_named, { learner: l, definition: d, kind: k }); row.push(`${f(r.cal_int, 2)} (${f(r.cal_int_lo, 2)} to ${f(r.cal_int_hi, 2)})`); }
  const r33 = get(N.comprecal_named, { learner: l, definition: d, kind: "assembled, per-component (33)" });
  row.push(`${sg(r33.d_auroc)} (${f(r33.d_lo)} to ${f(r33.d_hi)})`);
  t5.push(row);
}
ch.push(table(["Learner", "Definition", ...KINDS.map((k) => `Intercept: ${k[1]}`), "ΔAUROC per component vs dedicated"], t5, [500, 1500, 1150, 1150, 1150, 1150, 1150, 1150, 1150], 13));
const spl = (l, k) => get(N.comprecal_splits, { learner: l, kind: k });
const crm = (l, k) => get(N.comprecal_mv, { learner: l, kind: k });
ch.push(note("Median (2.5th–97.5th percentile) over 200 random 50/50 splits; updates estimated in one half, evaluated in the other. Number of parameters for all 216 definitions in parentheses. The dysfunction intercept of the per-component update is estimated at the 1.5× threshold with the reference baseline and applied to all thresholds and baselines. All 216 definitions, gradient boosting — share of definitions with median intercept within ±0.2 / mean share of split-by-definition results within ±0.2 / median calibration slope: " +
  KINDS.map(([k, lab]) => `${lab}: ${pct(crm("GBM", k).share_ok, 0)} / ${pct(spl("GBM", k).mean, 0)} / ${f(crm("GBM", k).slope_med, 2)}`).join("; ") + ". GB, gradient boosting; LR, logistic regression."));

// ---- Table S6 component validation ----
ch.push(H1("Supplementary Table S6. Validation of each component on its own risk set"));
const COMPS = [["death", "Death (3 windows)"], ["KRT | alive", "KRT | alive (6)"], ["creatinine measured | alive, no KRT", "Creatinine measured | alive, no KRT (12)"], ["dysfunction | measured", "Dysfunction | measured (108: 12 × 9 thresholds/baselines)"]];
const t6 = [];
for (const st of ["MIMIC-IV primary test", "MIMIC-IV harmonised test", "INSPIRE"]) for (const l of ["GBM", "LR"]) for (const [c, lab] of COMPS) {
  const r = get(N.compval, { setting: st, learner: l, component: c });
  t6.push([st, l === "GBM" ? "GB" : "LR", lab, `${f(r.auroc_med, 2)} (${f(r.auroc_min, 2)}–${f(r.auroc_max, 2)})`, `${f(r.int_med, 2)} (${f(r.int_min, 2)} to ${f(r.int_max, 2)})`, `${f(r.slope_med, 2)} (${f(r.slope_min, 2)}–${f(r.slope_max, 2)})`]);
}
ch.push(table(["Setting", "Learner", "Component (number of submodel outputs)", "AUROC, median (range)", "Calibration intercept, median (range)", "Calibration slope, median (range)"], t6, [1650, 750, 2600, 1300, 1500, 1400], 14));
const krt = N.compval_krt.filter((r) => r.learner === "GBM" && r.K === "dependence");
ch.push(note("Each component is evaluated in the patients for whom it is defined, using the stored predictions (no refitting); for the eGFR threshold and the dysfunction component, all 9 combinations of threshold and baseline are included. Slopes were not estimable where events were too few (KRT dependence over 90 days in INSPIRE, 4 events). Gradient-boosting KRT-dependence predictions (events per window: " + krt.map((r) => `${r.setting} ${r.events_min}–${r.events_max}`).join("; ") + ") were too low (median predicted " + krt.map((r) => pct(r.mean_pred, 2)).join(", ") + " vs observed " + krt.map((r) => pct(r.observed, 2)).join(", ") + "). The distribution submodels are checked through the dysfunction component at nine thresholds and baselines (threshold-wise calibration); a continuous ranked probability score was not computed because the predictive distributions were not stored. AUROC, area under the receiver operating characteristic curve; GB, gradient boosting; KRT, kidney replacement therapy; LR, logistic regression."));

// ---- Table S7 named with CIs ----
ch.push(H1("Supplementary Table S7. Named definitions: AUROC, calibration intercept and slope with 95% confidence intervals"));
const t7 = [];
for (const st of ["MIMIC-IV primary test", "MIMIC-IV harmonised test", "INSPIRE"]) for (const l of ["GBM", "LR"]) for (const d of DEFS) for (const k of ["assembled", "dedicated"]) {
  const r = get(N.named_ci, { setting: st, learner: l, definition: d, kind: k });
  t7.push([st, l === "GBM" ? "GB" : "LR", d.slice(0, 2), k === "assembled" ? "component" : "dedicated", `${n0(r.n)} / ${n0(r.events)}`,
    `${f(r.auroc)} (${f(r.auroc_lo)}–${f(r.auroc_hi)})`, `${f(r.cal_intercept, 2)} (${f(r.int_lo, 2)} to ${f(r.int_hi, 2)})`, `${f(r.cal_slope, 2)} (${f(r.slope_lo, 2)}–${f(r.slope_hi, 2)})`]);
}
ch.push(table(["Setting", "Learner", "Def.", "Model", "n / events", "AUROC (95% CI)", "Intercept (95% CI)", "Slope (95% CI)"], t7, [1750, 700, 500, 1000, 1200, 1500, 1500, 1350], 13));
ch.push(note("Bootstrap with 500 resamples (percentile intervals). Harmonised test: 21-predictor models trained on the development years of the harmonised cohort; INSPIRE: harmonised models trained on all MIMIC-IV years."));

// ---- Table S8 strata ----
ch.push(H1("Supplementary Table S8. Component versus dedicated models by subgroup, MIMIC-IV primary test years (D1–D7)"));
const t8 = N.strata.map((r) => [r.stratum, n0(r.n_stratum), r.learner === "GBM" ? "GB" : "LR", `${sg(r.d_min)} to ${sg(r.d_max)}`, `${f(r.auc_min)}–${f(r.auc_max)}`, `${f(r.int_min, 2)} to ${f(r.int_max, 2)}`, `${r.npass} of 7`]);
ch.push(table(["Subgroup", "n", "Learner", "ΔAUROC (range over D1–D7)", "AUROC component", "Intercept component", "Criterion met"], t8, [2850, 800, 750, 1500, 1200, 1300, 900], 14));
ch.push(note("AKI criterion and stage refer to the landmark (t0 + 24 h). Ethnicity as recorded in MIMIC-IV (the four most frequent categories). Subgroups were not prespecified; criterion counts are descriptive."));

// ---- Table S9 harmonised internal ----
ch.push(H1("Supplementary Table S9. Harmonised MIMIC-IV cohort (creatinine-defined AKI, 21 predictors), test years"));
const t9 = [];
for (const l of ["GBM", "LR"]) for (const d of DEFS) {
  const e = get(N.ext_named, { fit: "internal", learner: l, definition: d });
  t9.push([l === "GBM" ? "GB" : "LR", d, `${n0(e.n)} / ${n0(e.events)}`, `${f(e.auroc_assembled)} / ${f(e.auroc_dedicated)}`, `${sg(e.d_auroc)} (${f(e.lo)} to ${f(e.hi)})`, `${f(e.cal_int_assembled, 2)} / ${f(e.cal_slope_assembled, 2)}`, `${f(e.cal_int_dedicated, 2)} / ${f(e.cal_slope_dedicated, 2)}`, e.passed ? "yes" : "no"]);
}
ch.push(table(["Learner", "Definition", "n / events", "AUROC component / dedicated", "ΔAUROC (95% CI)", "Component intercept / slope", "Dedicated intercept / slope", "Criterion met"], t9, [600, 2200, 1100, 1300, 1500, 1200, 1200, 800], 14));
ch.push(note(`Models trained on the development years (n=${n0(N.flow_cr["development (admission year <= 2016)"])}) and tested on 2017–2022 (n=${n0(N.flow_cr["test (>= 2017)"])}). This is the internal reference for the external validation.`));

// ---- Table S10 transfer ----
ch.push(H1("Supplementary Table S10. Transfer of dedicated models between named definitions, MIMIC-IV test years"));
const t10 = [];
for (const [lab, T] of [["All 42 pairs", N.transfer], ["Without D6 (30 pairs)", N.transfer_noD6]]) for (const l of ["GBM", "LR"]) for (const u of ["none", "intercept", "intercept+slope"]) {
  const r = T[`${l}|${u}`];
  t10.push([lab, l === "GBM" ? "GB" : "LR", u, `${f(r.median)} (worst ${f(r.min)})`, `${r.auc_ok} / ${r.auc_ok_ci}`, `${r.cal_ok}`, `${r.both}`, `${r.n}`]);
}
ch.push(table(["Pairs", "Learner", "Update", "ΔAUROC median (worst)", "AUROC part met: point / CI lower bound", "Intercept within ±0.2", "Both parts met", "Pairs"], t10, [1650, 750, 1300, 1600, 1600, 1100, 1000, 700], 14));
ch.push(note("Source models applied to each other named definition. Updates were estimated on 5-fold cross-fitted development predictions for the target definition and applied to the test years; recalibration cannot change the AUROC. ΔAUROC: transferred model minus the target's own model; CI lower bound from a paired bootstrap (1,000 resamples)."));

// ---- Table S11 missing predictors ----
ch.push(H1("Supplementary Table S11. Missing predictor values (%)"));
const preds = [...new Set(Object.values(N.missing_pred).flatMap((o) => Object.keys(o)))];
const coh = Object.keys(N.missing_pred);
ch.push(table(["Predictor", ...coh], preds.map((pp) => [pp, ...coh.map((c) => (N.missing_pred[c][pp] === undefined ? "0" : f(N.missing_pred[c][pp], 1)))]), [3000, 2000, 2000, 2000], 15));
ch.push(note("Predictors not listed had no missing values in any cohort. Urine output, vasopressor and inotrope hours, furosemide dose and fluid balance are unavailable in INSPIRE (100%) and are not part of the harmonised 21-predictor set."));

// ---- Table S12 ICU type and membership ----
ch.push(H1("Supplementary Table S12. Harmonised models in MIMIC-IV ICU types (test years) and cohort membership"));
const t12 = N.surg.map((r) => [r.group, n0(r.n_group), r.learner === "GBM" ? "GB" : "LR", pct(r.death30), `${f(r.auc_min)}–${f(r.auc_max)}`, `${f(r.int_min, 2)} to ${f(r.int_max, 2)}`, `${f(r.slope_min, 2)}–${f(r.slope_max, 2)}`]);
ch.push(table(["ICU type (first care unit)", "n", "Learner", "30-day death", "AUROC component (D1–D7)", "Intercept component", "Slope component"], t12, [2850, 800, 750, 1000, 1300, 1400, 1200], 14));
const M = N.membership;
ch.push(note(`Harmonised models trained on the development years. 'Surgical, trauma or cardiovascular' excludes the mixed medical/surgical ICU. Membership model (gradient boosting, 5-fold cross-validation, 21 harmonised predictors): AUROC ${f(M.uncoded.auroc, 3)} for MIMIC-IV harmonised (all years, n=${n0(M.uncoded.n_mimic)}) vs INSPIRE; ${f(M.auroc_coded_all21, 3)} after coding the MIMIC-IV test-year values to INSPIRE codes (n=${n0(M.n_mimic_coded_test)}); ${f(M.auroc_coded_nonlab, 3)} without laboratory predictors. Predictors that best separated the cohorts on their own (AUROC): ` + Object.entries(M.univariate).slice(0, 5).map(([k, v]) => `${k} ${f(v, 2)}`).join(", ") + "."));

// ---- Table S13 IPW estimand ----
ch.push(H1("Supplementary Table S13. Estimand 'MAKE if every survivor without KRT had a follow-up creatinine'"));
const t13 = N.ipw.map((r) => [r.setting, r.learner === "GBM" ? "GB" : "LR", pct(r.rate_no_event), pct(r.rate_complete_case), pct(r.ipw_observed), pct(r.mean_pred_all), f(r.ipw_auroc, 3), f(r.ipw_intercept, 2)]);
ch.push(table(["Setting", "Learner", "Observed, missing = no event", "Observed, complete case", "Observed, IPW", "Predicted (P(measured) = 1)", "AUROC (IPW)", "Intercept (IPW)"], t13, [1850, 750, 1200, 1200, 1100, 1300, 1000, 1000], 14));
ch.push(note("Medians over the 108 pairs of definitions that differ only in the handling of missing creatinine. Complete-case outcomes were weighted by 1 / predicted probability of measurement from the component model (probabilities truncated at 0.02). IPW, inverse probability weighting."));

// ---- figures ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("Supplementary Figures"));
ch.push(image("histograms_table1.png"));
ch.push(caption(`Supplementary Figure S1. Histograms (density) of continuous variables in the MIMIC-IV primary (n=${n0(N.flow["analysed (alive, no KRT and in hospital at t0 + 24 h)"])}), harmonised (n=${n0(N.flow_cr["analysed (alive, no KRT and in hospital at t0 + 24 h)"])}) and INSPIRE (n=${n0(N.flow_ins["analysed (alive, no KRT and in hospital at t0 + 24 h)"])}) cohorts. Extreme values are shown in the last bin. Spikes in INSPIRE reflect its coding of values into quantile groups.`));
ch.push(image("coefficients.png"));
ch.push(caption("Supplementary Figure S2. Standardised logistic regression coefficients of the dedicated models for D1–D7 and the components C1 (death within 30 days) and C2 (new KRT within 30 days), MIMIC-IV development years."));
ch.push(image("recalibration.png"));
ch.push(caption("Supplementary Figure S3. Calibration intercepts of the 216 definitions in INSPIRE after death-only recalibration of the component model (3 parameters) compared with dedicated models with one intercept per definition (median over 200 splits; each point is one definition; shaded band ±0.2)."));

ch.push(image("calibration_internal.png"));
ch.push(caption(`Supplementary Figure S4. Smoothed (lowess) calibration curves of the component model for D1–D7 in the MIMIC-IV primary test years (n=${n0(N.flow["test (>= 2017)"])}; D6 complete case smaller, see legend), shown between the 1st and 99th percentile of predicted risk. (A) Logistic regression; (B) gradient boosting. The diagonal indicates perfect calibration.`));

// ---- protocol ----
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("Study protocol (PROTOCOL.md)"));
ch.push(P("Reproduced unchanged. Each section states the date and the stage of the analysis at which it was written.", { italics: true }));
ch.push(...code("PROTOCOL.md"));

// ---- code ----
const SECTIONS = [
  ["0a. Cohort construction (AKI onset, baseline creatinine)", "../t0_mi_aki_recovery/01_build_cohort.py", "Builds the MIMIC-IV ICU AKI cohort from reprodICU and MIMIC-IV: exclusions, KDIGO staging, t0 and baseline creatinine. Run with POPULATION=all and DATA_TAG=_all to produce all_aki_all.parquet; 01_build.py also executes the first part of this script for shared helper functions."],
  ["0. Shared definition logic", "make_core.py", "Functions that turn the raw component data of one patient into MAKE labels for any of the 216 definitions."],
  ["1. Feasibility of follow-up data", "00_feasibility.py", "Counts of deaths, creatinine values and readmissions after discharge in MIMIC-IV (aggregates)."],
  ["2. MIMIC-IV cohort and landmark features", "01_build.py", "Builds the primary cohort (T0_MODE=any) and the harmonised cohort (T0_MODE=cr): predictors at the landmark and raw outcome data. Output: records.pkl, records_cr.pkl, flow files."],
  ["3. Definition multiverse", "02_definitions.py", "Event rates, variance decomposition, status changes and agreement for all 216 definitions; Figure 1."],
  ["4. Dedicated models and cross-definition transfer", "03_models.py", "Dedicated models for D1–D7 and two components, transfer matrix with bootstrap, coefficients and importance; Figure 2, Supplementary Figure S2."],
  ["5. Component model (fits)", "04_components.py", "Component model and dedicated models for all 216 definitions (test years)."],
  ["6. Component model (metrics)", "05_summary.py", "Metrics, bootstrap and risk shares; Figure 3."],
  ["7. INSPIRE cohort", "06_inspire_build.py", "External cohort with the same landmark design and harmonised definitions."],
  ["8. External validation (fits)", "07_external.py", "Harmonised internal reference, external fits and the original-model sensitivity analysis."],
  ["9. External validation (metrics)", "08_external_summary.py", "Metrics, bootstrap, cross-definition transfer and sensitivity analyses in INSPIRE; Figure 4."],
  ["10. Death-only recalibration (post hoc)", "09_recalibration.py", "200 random splits; Supplementary Figure S3."],
  ["11. Per-component recalibration (post hoc)", "10_component_recal.py", "33-parameter update versus 216 dedicated intercepts; Figure 5, Supplementary Table S5."],
  ["12. INSPIRE value coding (sensitivity)", "11_binning.py", "Coding of MIMIC-IV test values to INSPIRE codes; Supplementary Table S4."],
  ["13. Transfer after recalibration and simple comparators (revision)", "12_transfer_pooled.py", "Transfer between named definitions with intercept and slope updates; recalibrated D1 model and pooled model for all 216 definitions; Table 3, Supplementary Table S10."],
  ["14. Component validation, confidence intervals, subgroups, estimand (revision)", "13_component_checks.py", "Supplementary Tables S6–S9 and S11–S13."],
  ["15. Cohort membership with coded values (revision)", "14_membership.py", "Supplementary Table S12."],
  ["16. Figures with plain-language labels (revision)", "paper/figures.py", "Figures 1, 3, 4, 5 and Supplementary Figure S4."],
  ["17. Table 1 and histograms", "paper/table1.py", "Table 1 and Supplementary Figure S1."],
  ["18. Numbers for the manuscript", "paper/collect_numbers.py", "Collects all reported numbers from the result files."],
];
// The code itself is in the public repository; the supplement lists which script produces which result.
ch.push(new Paragraph({ children: [new PageBreak()] }));
ch.push(H1("Code availability"));
ch.push(P("The complete analysis code is available at https://github.com/awbene/make-component-prediction (archived on Zenodo, doi:10.5281/zenodo.25836190). The scripts, in run order, and the results they produce:"));
for (const [title, file, desc] of SECTIONS) ch.push(P(`${title}: ${file.replace("../t0_mi_aki_recovery/", "t0_mi_aki_recovery/")}. ${desc}`));

const doc = new Document({
  creator: "MAKE definitions project", title: "Supplement",
  styles: { default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 32, bold: true, font: FONT } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 28, bold: true, font: FONT } }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: ch,
  }],
});
Packer.toBuffer(doc).then((buf) => {
  const OUTF = JCE ? "make_component_prediction_jce_supplement.docx" : "make_component_prediction_supplement.docx";
  fs.writeFileSync(path.join(HERE, OUTF), buf);
  console.log("written " + OUTF);
});
