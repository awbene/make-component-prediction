// Highlights for the Journal of Clinical Epidemiology (separate file; 3-5 bullets, each at most 85 characters).
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun } = require("docx");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const H = [
  `MAKE definitions differed several-fold in event rate and in who had the outcome`,
  `Models trained on one definition lost discrimination on others despite recalibration`,
  `A component model met the criterion for ${N.comp_mv.GBM.npass} of ${N.mv.n} definitions in internal validation`,
  `Modelling whether creatinine is measured makes missing outcome data explicit`,
  `Externally, all approaches overpredicted risk and needed local recalibration`,
];
for (const h of H) if (h.length > 85) throw new Error(`highlight too long (${h.length}): ${h}`);
const doc = new Document({ styles: { default: { document: { run: { font: "Arial", size: 24 } } } },
  sections: [{ children: [new Paragraph({ children: [new TextRun({ text: "Highlights", bold: true })], spacing: { after: 200 } }),
    ...H.map((h) => new Paragraph({ children: [new TextRun(h)], bullet: { level: 0 }, spacing: { after: 120 } }))] }] });
Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync(path.join(__dirname, "make_component_prediction_jce_highlights.docx"), b);
  console.log("written make_component_prediction_jce_highlights.docx"); H.forEach((h) => console.log(`  ${h.length}  ${h}`));
});
