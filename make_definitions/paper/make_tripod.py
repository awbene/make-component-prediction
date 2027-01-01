"""
TRIPOD+AI checklist and TRIPOD+AI for Abstracts checklist (Collins et al., BMJ 2024;385:e078378) for the
component-based MAKE prediction manuscript. Page numbers are looked up in the LibreOffice rendering of
make_component_prediction.docx (recheck after the final journal layout).
Run after: NODE_PATH=./node_modules node build_manuscript.js
Output: checklists/TRIPODAI_checklist.docx, checklists/TRIPODAI_abstracts_checklist.docx
"""
import copy
import re
import subprocess
import tempfile
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Twips

HERE = Path(__file__).resolve().parent
SRC = HERE / "checklists" / "TRIPODAI_template.docx"
import os
JCE = os.environ.get("VARIANT") == "jce"
TAG = "_jce" if JCE else ""
MS = HERE / ("make_component_prediction_jce_manuscript.docx" if JCE else "make_component_prediction.docx")
OUT1 = HERE / "checklists" / f"TRIPODAI_checklist{TAG}.docx"
OUT2 = HERE / "checklists" / f"TRIPODAI_abstracts_checklist{TAG}.docx"

tmp = Path(tempfile.mkdtemp())
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(tmp), str(MS)], check=True,
               capture_output=True)
PDF = tmp / MS.with_suffix(".pdf").name
npages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(PDF)], capture_output=True,
                                                          text=True).stdout).group(1))
norm = lambda t: re.sub(r"-\s+", "-", re.sub(r"\s+", " ", t.replace("\xa0", " ").replace("\u2009", " "))).strip()
PAGES = [norm(subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(PDF), "-"], capture_output=True,
                             text=True).stdout) for i in range(1, npages + 1)]
MISSING = []


SUBS = {
    "Major adverse kidney events (MAKE) are a common endpoint": "Composite endpoints such as major adverse kidney events",
    "Several prediction models for MAKE have been published": "Several MAKE prediction models have been published",
    "Several definitions are needed at once": "researchers often need several definitions at once",
    "Who needs many definitions at once?": "Where several definitions are needed, as in trial planning or evidence synthesis",
    "Results were similar by KDIGO stage, sex and ethnicity": "across KDIGO stages, sex and ethnicity",
    "We therefore (1) measured how much the MAKE definition changes": "we (1) quantified how much the definition changes who has the outcome",
    "the temporal split is exact": "temporal split falls on a boundary",
    "Kidney failure and chronic dialysis in INSPIRE were excluded": "excluding kidney failure, chronic dialysis",
    "vasopressor and inotrope hours, furosemide dose": "urine output, vasoactive drugs and fluid balance",
    "INSPIRE contains surgical patients admitted to the ICU after an operation": "INSPIRE contains surgical ICU patients",
    "Both databases are de-identified and were accessed under credentialed data use agreements": "MIMIC-IV and INSPIRE were approved by the institutional review boards",
    "INSPIRE patients were younger and lighter": "INSPIRE patients were younger, had less severe AKI",
    "Every MAKE definition was death, KRT or kidney dysfunction after the landmark": "Every definition was death, KRT or kidney dysfunction after the landmark",
    "Missing values were imputed with the median plus a missing indicator": "median imputation with missing indicators",
    "was trained on admissions from 2008–2016 and tested on 2017–2022": "were trained on 2008–2016 and tested on 2017–2022",
    "Models were fitted on all harmonised MIMIC-IV years and applied unchanged to INSPIRE": "applied it unchanged to INSPIRE",
    "logistic regression with log-transformed skewed predictors": "Logistic regression (log-transformed skewed predictors",
    "we evaluated the harmonised models in MIMIC-IV ICU types": "we evaluated the harmonised models across MIMIC-IV ICU types",
    "We report the area under the receiver operating characteristic curve (AUROC), Brier score": "We report AUROC, Brier score, calibration intercept and slope",
    "we explored local updating in 200 random 50/50 splits of INSPIRE": "Local updating was explored post hoc in 200 random 50/50 splits of INSPIRE",
    "The component model factorised MAKE into conditional parts": "factorised MAKE into parts shared by all definitions",
    "The analysis protocol was written in stages": "The protocol was written in stages",
    "A membership model separated INSPIRE from MIMIC-IV": "A membership model separated the cohorts almost perfectly",
    "Within MIMIC-IV, the same models also overpredicted MAKE in the cardiovascular ICU": "also present in the MIMIC-IV cardiovascular ICU",
    "In 39,646 ICU patients with AKI, reasonable MAKE definitions differed": "Reasonable definitions of one composite endpoint differed several-fold",
    "The study has limitations": "Limitations are that both data sets are single-centre",
    "Before such a model is used in a new population, its components should be recalibrated": "provided its components are recalibrated in each new population",
    "The same approach applies to other composite endpoints": "The same issue applies to any composite with a measured component",
} if JCE else {}


def pg(snippet):
    s = norm(SUBS.get(snippet, snippet))
    hits = [i + 1 for i, t in enumerate(PAGES) if s in t]
    if not hits:
        MISSING.append(snippet)
        return 0
    return hits[0]


def P(*snips):
    ps = sorted({pg(s) for s in snips})
    return ("pp. " if len(ps) > 1 else "p. ") + ", ".join(map(str, ps))


S = {
    "1": f"{P('Component-Based Prediction of Major Adverse Kidney Events')} (Title: prediction of MAKE after AKI in "
         "intensive care; retrospective multicohort study)",
    "2": f"{P('Major adverse kidney events (MAKE) are a common endpoint')} (Abstract); see the TRIPOD+AI for Abstracts "
         "checklist",
    "3a": f"{P('affects more than half of patients in the intensive care unit', 'Several prediction models for MAKE have been published')} "
          "(Introduction, paragraphs 1–3: prognostic context, existing MAKE models each for one definition, rationale)",
    "3b": f"{P('Several definitions are needed at once', 'Who needs many definitions at once?')} (Introduction, "
          "paragraph 3; Discussion: adults with AKI in the ICU; intended users are trial planners and clinical "
          "researchers; a hospital using one definition gains little)",
    "3c": "Not described in the Introduction; performance by sex and ethnicity is reported "
          f"({P('Results were similar by KDIGO stage, sex and ethnicity')}; Supplementary Table S8).",
    "4": f"{P('We therefore (1) measured how much the MAKE definition changes')} (Introduction, last paragraph: "
         "development, temporal and external validation)",
    "5a": f"{P('This retrospective cohort study used MIMIC-IV version 3.1')} (Methods: Data sources; routinely "
          "collected ICU and hospital data; MIMIC-IV for development and temporal validation, INSPIRE for external "
          "validation)",
    "5b": f"{P('This retrospective cohort study used MIMIC-IV version 3.1', 'the temporal split is exact')} (MIMIC-IV "
          "2008–2022, development 2008–2016, test 2017–2022; INSPIRE 2011–2020; follow-up up to 90 days, creatinine to "
          "day 120)",
    "6a": f"{P('Beth Israel Deaconess Medical Center', 'Seoul National University Hospital')} (one academic centre each "
          "in Boston, USA, and Seoul, Korea; intensive care units)",
    "6b": f"{P('We included adults at the first ICU stay', 'Kidney failure and chronic dialysis in INSPIRE were excluded')} "
          "(Methods: Population and landmark; External validation)",
    "6c": f"{P('vasopressor and inotrope hours, furosemide dose')} (treatments before the landmark as predictors; KRT "
          "before the landmark was an exclusion criterion and KRT after the landmark part of the outcome)",
    "7": f"{P('accessed through the reprodICU harmonisation software', 'INSPIRE codes laboratory values')} "
         "(harmonisation; value coding in INSPIRE and its quantification); public code repository, scripts 0a, 2, 7 (identical "
         "processing for all patients). Quality checks by sociodemographic group were not done.",
    "8a": f"{P('Every MAKE definition was death, KRT or kidney dysfunction after the landmark')} (Methods: MAKE definition "
          "multiverse; 216 definitions, windows to 90 days, rationale from the literature; Supplementary Methods: "
          "outcome components; same definitions in both cohorts)",
    "8b": "Not applicable: outcomes were derived algorithmically from recorded creatinine, death and KRT data.",
    "8c": "Not applicable: algorithmic outcome assessment (no assessors to blind).",
    "9a": f"{P('We used 33 predictors available at the landmark', 'and 21 predictors available in both data sets')} "
          "(routinely recorded variables relevant to AKI course, chosen before modelling; harmonised subset for the "
          "external validation)",
    "9b": f"{P('We used 33 predictors available at the landmark')} (Methods); Supplementary Methods: Predictors "
          "(definitions and time of measurement up to the landmark)",
    "9c": "Not applicable (objective measurements)",
    "10": f"{P('No formal sample size calculation was performed')} (Methods: Statistical analysis; all eligible patients; "
          "external event numbers discussed with reference to minimum sample size guidance)",
    "11": f"{P('Missing values were imputed with the median plus a missing indicator', 'counted as no event; complete case')} "
          "(predictors; missing outcome creatinine as a design choice and the 'all survivors measured' estimand; "
          "Supplementary Table S11)",
    "12a": f"{P('was trained on admissions from 2008–2016 and tested on 2017–2022', 'Models were fitted on all harmonised MIMIC-IV years and applied unchanged to INSPIRE')} "
           "(temporal split; external validation; random 50/50 splits for exploratory recalibration)",
    "12b": f"{P('logistic regression with log-transformed skewed predictors')} (log transforms and standardisation for "
           "logistic regression; none for gradient boosting; public code, scripts 4–5)",
    "12c": f"{P('Hyperparameters were fixed in advance and identical for all models', 'The **component model** factorised MAKE'.replace('**', ''))} "
           "(model types, no hyperparameter tuning, component structure with 21 binary and 12 distribution submodels, "
           "temporal validation)",
    "12d": f"Not applicable for clustering by hospital (single-centre data sets); heterogeneity across ICU types and "
           f"surgical departments was examined ({P('we evaluated the harmonised models in MIMIC-IV ICU types')}).",
    "12e": f"{P('We report the area under the receiver operating characteristic curve (AUROC), Brier score')} "
           "(AUROC, Brier score, calibration intercept and slope, smoothed calibration curves; prespecified criteria "
           "and their rationale)",
    "12f": f"{P('we explored local updating in 200 random 50/50 splits of INSPIRE')} (Methods: Recalibration, post hoc)",
    "12g": "Predictions were computed in Python with the publicly available code (scripts 5 and 8; Supplementary Material: Code availability).",
    "13": "No class imbalance methods were used.",
    "14": f"No specific fairness methods were used; performance by sex and ethnicity is reported "
          f"({P('Results were similar by KDIGO stage, sex and ethnicity')}).",
    "15": f"{P('The component model factorised MAKE into conditional parts')} (output: predicted probability of MAKE for "
          "any definition and its decomposition into death, KRT and dysfunction; no classification thresholds)",
    "16": f"{P('INSPIRE contains surgical patients admitted to the ICU after an operation')} (Methods: External "
          "validation; Table 1; differences in setting, AKI definition, predictors and laboratory coding)",
    "17": f"{P('Both databases are de-identified and were accessed under credentialed data use agreements')} "
          "(Methods; Declarations: Ethics approval)",
    "18a": "Declarations: Funding (no specific funding)" if JCE else "Declarations: Funding [to be completed by the authors]",
    "18b": "Declarations: Competing interests (none declared)" if JCE else "Declarations: Competing interests [to be completed by the authors]",
    "18c": f"{P('The analysis protocol was written in stages')} (Methods; full dated protocol in the supplement)",
    "18d": f"{P('The study was not registered')}",
    "18e": f"{P('MIMIC-IV and INSPIRE are available to credentialed users on PhysioNet')} (Declarations: Data availability)",
    "18f": f"{P('complete analysis code, including cohort construction')} (Declarations: Data availability; "
           "GitHub repository archived on Zenodo)",
    "19": f"{P('Patient and public involvement:')} (Declarations: none)",
    "20a": f"{P('first ICU stays with AKI in MIMIC-IV')} (Results: Cohorts; Supplementary Table S1; event numbers in "
           "Table 1 and Supplementary Table S7)",
    "20b": f"{P('INSPIRE patients were younger and lighter')} (Results; Table 1 for each data source)",
    "20c": f"{P('INSPIRE patients were younger and lighter', 'A membership model separated INSPIRE from MIMIC-IV')} "
           "(Table 1 with standardised mean differences; Supplementary Table S12)",
    "21": "Table 2 and Supplementary Tables S1, S7 and S9 (participants and events per analysis); no hyperparameter "
          "tuning",
    "22": "The fitted models cannot be shared under the data use agreements (Declarations: Data availability); the "
          "complete code to refit them is publicly available.",
    "23a": f"{P('Dedicated gradient-boosting models reached test AUROCs')} (Results; Tables 2–3; Figures 2–5; "
           "Supplementary Tables S7 [95% CIs] and S8 [subgroups]; Supplementary Figure S4)",
    "23b": f"{P('Within MIMIC-IV, the same models also overpredicted MAKE in the cardiovascular ICU')} (ICU types and "
           "surgical departments; Supplementary Tables S3 and S12)",
    "24": f"{P('Updating only the death component')} (Results: Local recalibration; Figure 5; Supplementary Table S5)",
    "25": f"{P('In 39,646 ICU patients with AKI, reasonable MAKE definitions differed')} (Discussion, paragraphs 1–5)",
    "26": f"{P('The study has limitations')} (Discussion: limitations, including sample size, overfitting with fixed "
          "hyperparameters, missing outcome data and the post hoc analyses)",
    "27a": f"{P('Before such a model is used in a new population, its components should be recalibrated')} (local "
           "recalibration; handling of missing predictors as in Methods)",
    "27b": "Not applicable: the model is a research tool; no user interaction or clinical deployment is proposed.",
    "27c": f"{P('The same approach applies to other composite endpoints')} (Discussion, last paragraphs: tuning, "
           "prospective testing, multistate modelling, other composite endpoints)",
}


def set_cell(cell, text):
    p0 = cell.paragraphs[0]
    for p in cell.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    rpr = p0.runs[0]._r.find(qn("w:rPr")) if p0.runs else None
    for r in list(p0.runs):
        r._r.getparent().remove(r._r)
    run = p0.add_run(text)
    if rpr is not None:
        run._r.insert(0, copy.deepcopy(rpr))
    run.font.highlight_color = None
    for e in cell._tc.iter(qn("w:shd")):
        if (e.get(qn("w:fill")) or "").upper() in ("FFFF00", "FFFF99", "FFF2CC"):
            e.set(qn("w:fill"), "auto")


d = docx.Document(SRC)
t = d.tables[0]
done = set()
items = [row.cells[1].text.strip() for row in t.rows if re.fullmatch(r"\d+[a-g]?", row.cells[1].text.strip())]
for row in t.rows:
    it = row.cells[1].text.strip()
    if it in S:
        set_cell(row.cells[4], S[it])
        done.add(it)
assert not MISSING, MISSING
assert done == set(S) == set(items), (set(items) - set(S), set(S) - set(items))
d.paragraphs[0].insert_paragraph_before(
    "TRIPOD+AI checklist — " + ("One Prediction Model for Many Definitions of a Composite Endpoint: Component-Based "
    "Prediction of Major Adverse Kidney Events after Acute Kidney Injury" if JCE else "Component-Based Prediction of Major "
    "Adverse Kidney Events Across Definitions after Acute Kidney Injury in Intensive Care: A Retrospective Multicohort Study")
    + ". Page numbers refer to the submitted manuscript.")
d.save(OUT1)

# ---- TRIPOD+AI for Abstracts ----
ABS = [
    ("Title", "1", "Identify the study as developing or evaluating the performance of a multivariable prediction "
     "model, the target population, and the outcome to be predicted",
     "Yes (prediction of MAKE after AKI in intensive care; retrospective multicohort study)"),
    ("Background", "2", "Provide a brief explanation of the healthcare context and rationale for developing or "
     "evaluating the performance of all models", "Yes (MAKE as endpoint; variable definitions)"),
    ("Objectives", "3", "Specify the study objectives, including whether the study describes model development, "
     "evaluation, or both", "Yes (dependence on the definition; component model; development and external validation)"),
    ("Methods", "4", "Describe the sources of data", "Yes (MIMIC-IV; INSPIRE)"),
    ("Methods", "5", "Describe the eligibility criteria and setting where the data were collected",
     "Setting and population (adults with AKI in the ICU; surgical ICU patients); detailed criteria in the main text"),
    ("Methods", "6", "Specify the outcome to be predicted by the model, including time horizon of predictions in case "
     "of prognostic models", "Yes (216 MAKE definitions, 24 hours after AKI onset); time windows in the main text"),
    ("Methods", "7", "Specify the type of model, a summary of the model-building steps, and the method for internal "
     "validation", "Yes (logistic regression, gradient boosting; dedicated and component models; temporal split)"),
    ("Methods", "8", "Specify the measures used to assess model performance (eg, discrimination, calibration, clinical "
     "utility)", "Yes (AUROC, calibration intercept)"),
    ("Results", "9", "Report the number of participants and outcome events",
     "Participants given; event rates given as ranges; numbers of events in the main text"),
    ("Results", "10", "Summarise the predictors in the final model", "Not reported in the abstract (word limit)"),
    ("Results", "11", "Report model performance estimates (with confidence intervals)",
     "Estimates given; confidence intervals in the main text (word limit)"),
    ("Discussion", "12", "Give an overall interpretation of the main results", "Yes"),
    ("Registration", "13", "Give the registration number and name of the registry or repository",
     "Not applicable: study not registered (stated in the Methods)"),
]
a = docx.Document()
sec = a.sections[0]
sec.page_width, sec.page_height = Twips(12240), Twips(15840)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Twips(1000))
st = a.styles["Normal"]
st.font.name, st.font.size = "Arial", Pt(9)
r = a.add_paragraph().add_run("TRIPOD+AI for Abstracts checklist")
r.bold, r.font.size = True, Pt(13)
a.add_paragraph("From: Collins GS, Moons KGM, Dhiman P, et al. BMJ 2024;385:e078378 (table 3). Manuscript: "
                "Component-Based Prediction of Major Adverse Kidney Events Across Definitions after Acute Kidney "
                "Injury in Intensive Care.")
tb = a.add_table(rows=1, cols=4)
tb.style = "Table Grid"
for c, txt in zip(tb.rows[0].cells, ["Section", "Item", "Checklist item", "Reported in abstract"]):
    c.text = ""
    c.paragraphs[0].add_run(txt).bold = True
for row in ABS:
    for c, v in zip(tb.add_row().cells, row):
        c.text = v
tb.autofit = False
lay = tb._tbl.tblPr.find(qn("w:tblLayout"))
if lay is None:
    lay = OxmlElement("w:tblLayout")
    tb._tbl.tblPr.append(lay)
lay.set(qn("w:type"), "fixed")
for row in tb.rows:
    for c, w in zip(row.cells, [1300, 600, 4700, 3600]):
        c.width = Twips(w)
a.save(OUT2)
print("saved", OUT1.name, OUT2.name, f"(manuscript PDF {npages} pages)")
