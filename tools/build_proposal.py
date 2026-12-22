"""Builds docs/Phase2_Proposal_Group10.docx from the notebook outputs (run after the notebook)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG, MET, DOCS = ROOT / "outputs" / "figures", ROOT / "outputs" / "metrics", ROOT / "docs"
REPO = "https://github.com/BhoomikaHonawad1/malimg-cnn-classifier"
DOI = (DOCS / "zenodo_doi.txt").read_text().strip() if (DOCS / "zenodo_doi.txt").exists() else "to be added after the first GitHub release (Zenodo)"
S = json.load(open(MET / "summary.json"))
COMP = pd.read_csv(MET / "model_comparison.csv", index_col=0)
DIST = pd.read_csv(MET / "duplicate_audit.csv", index_col=0)
NAVY = RGBColor(0x1F, 0x38, 0x64)

# ---------- pipeline figure ----------
steps = ["Malimg\n9,339 PNG\nbyteplots", "Exact-duplicate\nremoval\n(MD5 of pixels)", "Resize R×R\n(32/64/128)\n+ normalise",
         "Stratified split\n70/15/15", "Light\naugmentation", "Custom CNN\n& ResNet-18 (TL)", "Evaluation\nacc, macro-F1,\nCM, ROC, Grad-CAM",
         "Web front end\n(Streamlit)"]
fig, ax = plt.subplots(figsize=(12, 1.9)); ax.axis("off")
for i, t in enumerate(steps):
    ax.add_patch(plt.Rectangle((i * 1.5, 0), 1.25, 1, fc=["#DCE6F2", "#E2EFDA", "#E2EFDA", "#E2EFDA", "#E2EFDA", "#FCE4D6", "#FCE4D6", "#EDE7F6"][i], ec="#2F5597"))
    ax.text(i * 1.5 + 0.625, 0.5, t, ha="center", va="center", fontsize=8)
    if i < len(steps) - 1:
        ax.annotate("", xy=(i * 1.5 + 1.48, 0.5), xytext=(i * 1.5 + 1.27, 0.5), arrowprops=dict(arrowstyle="->", color="#404040"))
ax.set_xlim(-0.05, len(steps) * 1.5); ax.set_ylim(-0.05, 1.05)
plt.savefig(FIG / "00_methodology_pipeline.png", dpi=200, bbox_inches="tight"); plt.close()

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.3); s.top_margin = s.bottom_margin = Cm(2.0)


def H(text, lvl=1):
    h = doc.add_heading(text, lvl)
    for r in h.runs: r.font.color.rgb = NAVY; r.font.name = "Calibri"
    return h


def P(text, bold_lead=None, size=None, align=None, italic=False):
    p = doc.add_paragraph()
    if bold_lead: r = p.add_run(bold_lead); r.bold = True
    r = p.add_run(text); r.italic = italic
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    p.paragraph_format.space_after = Pt(6)
    return p


def B(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple): r = p.add_run(it[0]); r.bold = True; p.add_run(it[1])
        else: p.add_run(it)


def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)


def T(header, rows, widths=None, caption=None, size=9):
    if caption:
        c = doc.add_paragraph(); r = c.add_run(caption); r.bold = True; r.font.size = Pt(10); r.font.color.rgb = NAVY
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); shade(c, "1F3864")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def F_(name, caption, width=15.5):
    doc.add_picture(str(FIG / name), width=Cm(width)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph(); r = c.add_run(caption); r.italic = True; r.font.size = Pt(9.5); c.alignment = WD_ALIGN_PARAGRAPH.CENTER


best = S["best_model"]; R = COMP
fmt = lambda m, k: f"{100 * R.loc[m, k]:.2f}%"
cnn_names = [m for m in R.index if m.startswith("CNN")]
best_cnn = R.loc[cnn_names, "macro_f1"].idxmax()

# ---------- title page ----------
for _ in range(3): doc.add_paragraph()
P("Phase 2 – Proposal and Code Implementation – Solomon Chilumula", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("How Small Can a Malware Image Be?"); r.bold = True; r.font.size = Pt(24); r.font.color.rgb = NAVY
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("CNN-based malware family recognition from de-duplicated byteplot images, with a transfer-learning comparison and a web front end")
r.font.size = Pt(13); r.italic = True
doc.add_paragraph()
for line in ["Pattern Recognition (PW26 – SE-RE-SM01) – Project Phase 2", "Group 10: Bhoomika Lingaraj Honawad and Solomon Chilumula",
             "M.Sc. Software Engineering, University of Europe for Applied Sciences, Potsdam", "Submitted: 22 December 2026"]:
    P(line, align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()
T(["Deliverable", "Link"], [["Public GitHub repository", REPO], ["Zenodo DOI (GitHub release)", DOI],
                            ["Notebook", REPO + "/blob/main/notebooks/Malimg_CNN_Classification.ipynb"],
                            ["Dataset", "https://huggingface.co/datasets/yanjunxi/Malimg (Malimg, Nataraj et al., 2011)"]], widths=[5, 11])
doc.add_page_break()

# ---------- 1-3 ----------
H("1. Project title")
P("How Small Can a Malware Image Be? CNN-based malware family recognition from de-duplicated byteplot images.")
H("2. Background and motivation")
P("Static malware analysis has to decide what a file is before it runs, often for very large numbers of files. Nataraj et al. "
  "(2011) showed that a binary can be read as a sequence of bytes and drawn as a greyscale image, a byteplot, in which every byte "
  "becomes one pixel. Samples of the same family produce similar textures, so a classifier can recognise the family without "
  "executing the file. Their Malimg dataset (25 families) is still one of the most used benchmarks for this task.")
P("Since then, most work on Malimg has used larger convolutional networks (VGG, ResNet) on 224 × 224 inputs and reports "
  "98–99 % accuracy (Kalash et al., 2018; Vasan et al., 2020). At the same time, simple models reach almost the same scores "
  "(Bhodia et al., 2019; Jain et al., 2021), and the dataset contains many identical images. This raises two practical questions "
  "for a pattern-recognition system: how much input resolution and model capacity are really needed, and how much of the "
  "reported accuracy survives when duplicate images cannot leak from the training set into the test set.")
P("Building on our Advanced Research Methodologies proposal, this phase implements a complete, reproducible CNN pipeline, "
  "compares it with a transfer-learning model and wraps the best model in a web front end that classifies an uploaded byteplot "
  "or binary file.")
H("3. Problem statement")
P("Malware family classifiers on byteplot images are usually trained with large images and large pre-trained networks, "
  "while the duplicates in Malimg are rarely removed before the data are split. As a result it is unclear (a) how well a "
  "compact CNN trained from scratch performs on a leakage-free split, (b) how small the input image can be, and (c) whether "
  "transfer learning from natural images is worth its higher cost. This project builds and evaluates a CNN-based classifier "
  "that answers these questions on a de-duplicated, stratified train/validation/test split of Malimg.")

# ---------- 4-5 ----------
H("4. Selected dataset and dataset link")
B([("Dataset: ", "Malimg – Malware Images (Nataraj, Karthikeyan, Jacob & Manjunath, 2011)."),
   ("Link (mirror used): ", "https://huggingface.co/datasets/yanjunxi/Malimg (train/val/test zip files; merged and re-split by our notebook)."),
   ("Kaggle: ", "the notebook also detects any Malimg copy attached under /kaggle/input."),
   ("Licence/ethics: ", "the dataset contains only images of malware bytes; no executable malware is stored or run.")])
H("5. Dataset description")
uniq = int(DIST["unique"].sum())
T(["Property", "Value"], [["Number of images", f"{S['images_original']:,} greyscale PNG byteplots"],
                         ["Number of classes", "25 malware families (24 used – Yuner.A has only one unique image)"],
                         ["Image type", "8-bit greyscale (1 channel); width 64–1,024 px depending on file size; variable height"],
                         ["Exact duplicates", f"{S['images_original'] - uniq:,} images ({100 * (1 - uniq / S['images_original']):.1f} %), removed before splitting"],
                         ["Images used", f"{S['images_used']:,} unique images in 24 classes"],
                         ["Split (stratified)", f"train {S['split']['train']:,} / validation {S['split']['val']:,} / test {S['split']['test']:,} (70/15/15)"]],
  widths=[4.5, 11.5], caption="Table 1. Dataset summary")
d = DIST.sort_values("original", ascending=False)
half = (len(d) + 1) // 2
rows = []
for i in range(half):
    a = d.iloc[i]; row = [d.index[i], int(a["original"]), int(a["unique"])]
    if i + half < len(d):
        b = d.iloc[i + half]; row += [d.index[i + half], int(b["original"]), int(b["unique"])]
    else: row += ["", "", ""]
    rows.append(row)
T(["Family", "Images", "Unique", "Family", "Images", "Unique"], rows, widths=[3.4, 1.8, 1.8, 3.4, 1.8, 1.8],
  caption="Table 2. Class distribution of Malimg (original and after exact-duplicate removal)", size=8.5)
F_("01_class_distribution_duplicates.png", "Figure 1. Class distribution (log scale); orange = exact duplicates removed. The data are strongly imbalanced (Allaple.A ≈ 2,900 vs. Skintrim.N 80).")
F_("02_byteplot_examples.png", "Figure 2. Byteplots of five families at 32, 64 and 128 px.", width=9)

# ---------- 6-7 ----------
H("6. Research questions")
B([("RQ1. ", "How accurately does a compact CNN trained from scratch recognise malware families on a de-duplicated, leakage-free split of Malimg (accuracy and macro-F1)?"),
   ("RQ2. ", "How does classification performance change when the input is reduced from 128 × 128 to 64 × 64 and 32 × 32 pixels?"),
   ("RQ3. ", "Does transfer learning with an ImageNet-pre-trained ResNet-18 outperform the custom CNN, and at what cost in parameters, training time and inference time?"),
   ("RQ4. ", "Which families are confused with each other, and which byte regions does the CNN use for its decisions (Grad-CAM)?")])
H("7. Expected results")
P("Based on the literature and our earlier resolution study we expect: (i) the custom CNN to reach more than 95 % accuracy on "
  "the leakage-free split, with macro-F1 a few points lower because of small and closely related families; (ii) little or no "
  "gain above 64 × 64 px, so a small input is sufficient; (iii) ResNet-18 to be at most slightly better while using about 40 times "
  "more parameters and clearly more inference time; and (iv) most errors between variants of the same malware (Swizzor.gen!E/I, "
  "C2LOP.P/gen!g, Allaple.A/L).")
P("Preliminary results from the implementation (test set, de-duplicated data):", bold_lead=None)
T(["Model", "Input", "Parameters", "Accuracy", "Macro-F1", "Macro ROC-AUC", "Inference (ms/img)"],
  [[m, R.loc[m, "input"], f"{int(R.loc[m, 'params']):,}", fmt(m, "accuracy"), fmt(m, "macro_f1"), f"{R.loc[m, 'macro_auc']:.4f}",
    f"{R.loc[m, 'infer_ms_per_img']:.2f}"] for m in R.index], caption="Table 3. Preliminary test-set results", size=9)
P(f"The best model by macro-F1 is {best}. The custom CNN reaches {fmt(best_cnn, 'accuracy')} accuracy at {R.loc[best_cnn, 'input']} "
  "pixels. These numbers come from one stratified split and will be confirmed with repeated runs in Phase 3.", italic=True)

# ---------- 8 ----------
H("8. Proposed methodology")
F_("00_methodology_pipeline.png", "Figure 3. Methodology pipeline")
B([("Data loading: ", "all PNG files are read recursively; the family label is the name of the parent folder."),
   ("Pre-processing: ", "exact duplicates are removed by hashing the decoded pixels (MD5); families with fewer than three unique images are dropped (Yuner.A)."),
   ("Resizing and normalisation: ", "every image is resized to R × R (R = 32, 64, 128) with area averaging, scaled to [0, 1] and standardised with the training-set mean and standard deviation (ImageNet statistics for ResNet-18)."),
   ("Split: ", "stratified 70/15/15 train/validation/test split with a fixed random seed (42); a check guarantees that no image hash occurs in both training and test data."),
   ("Augmentation: ", "only structure-preserving changes – small translations (±4 %), brightness/contrast jitter and light Gaussian noise. Flips and rotations are not used because they move bytes to positions that never occur in real files."),
   ("Imbalance: ", "class-weighted cross-entropy (weights inversely proportional to class frequency)."),
   ("Training: ", "AdamW, ReduceLROnPlateau, early stopping on validation macro-F1, best checkpoint restored."),
   ("Front end: ", "a Streamlit web application loads the trained models, accepts a byteplot PNG or a binary file (converted to a byteplot with Nataraj's width rule, never executed) and shows the predicted family, top-5 probabilities and a Grad-CAM heat-map.")])

# ---------- 9-10 ----------
H("9. CNN model design")
T(["Block", "Layers", "Output (64 × 64 input)"],
  [["Input", "1-channel greyscale byteplot, standardised", "1 × 64 × 64"],
   ["Block 1", "2 × [Conv 3×3 (32) → BatchNorm → ReLU] → MaxPool 2×2 → Dropout2d 0.1", "32 × 32 × 32"],
   ["Block 2", "2 × [Conv 3×3 (64) → BatchNorm → ReLU] → MaxPool 2×2 → Dropout2d 0.1", "64 × 16 × 16"],
   ["Block 3", "2 × [Conv 3×3 (128) → BatchNorm → ReLU] → MaxPool 2×2 → Dropout2d 0.1", "128 × 8 × 8"],
   ["Head", "Global average pooling → Dropout 0.3 → Dense 128 + ReLU → Dropout 0.3 → Dense 24 (softmax)", "24"]],
  widths=[2.2, 10.3, 3.5], caption=f"Table 4. Custom CNN architecture ({int(R.loc[best_cnn, 'params']):,} trainable parameters)")
P("Global average pooling makes the same network usable for every input size (RQ2) and keeps the number of parameters small, "
  "which reduces over-fitting on a dataset of about 8,000 images.")
H("10. Transfer learning model")
P("ResNet-18 pre-trained on ImageNet (torchvision weights IMAGENET1K_V1) is used as the transfer-learning baseline. The "
  "greyscale byteplot (128 px, up-sampled to 224 px) is copied to three channels and normalised with ImageNet statistics; the "
  "final fully connected layer is replaced by a 24-class layer and all layers are fine-tuned with a smaller learning rate "
  f"(3·10⁻⁴). It has {int(R.loc['ResNet18-TL', 'params']):,} parameters, about "
  f"{R.loc['ResNet18-TL', 'params'] / R.loc[best_cnn, 'params']:.0f} times more than the custom CNN.")

# ---------- 11-12 ----------
H("11. Evaluation metrics")
B([("Accuracy ", "– share of correctly classified test images."),
   ("Macro-F1 (main metric) ", "– mean F1 over all families, so small families count as much as large ones (important because of the strong imbalance)."),
   ("Weighted F1, per-family precision/recall/F1 ", "– classification report."),
   ("Confusion matrix ", "– which families are mixed up."),
   ("ROC curves and ROC-AUC ", "– one-vs-rest, micro and macro averaged."),
   ("Cost ", "– number of parameters, training time and inference time per image."),
   ("Explainability ", "– Grad-CAM heat-maps and an error analysis of misclassified images.")])
H("12. Expected figures and tables")
T(["#", "Figure / table", "Purpose"],
  [["F1", "Class distribution with duplicates", "dataset and imbalance"], ["F2", "Byteplots at 32/64/128 px", "effect of resizing"],
   ["F3", "Augmented training batch", "check augmentation"], ["F4", "Accuracy and loss curves", "training behaviour, over-fitting"],
   ["F5", "Model comparison bar chart", "RQ1–RQ3"], ["F6", "Confusion matrix", "RQ4"], ["F7", "ROC curves", "separability"],
   ["F8", "Grad-CAM heat-maps", "RQ4, explainability"], ["F9", "Per-family F1", "weak families"], ["F10", "Misclassified examples", "error analysis"],
   ["T1–T3", "Dataset summary, class distribution, model comparison", "data and results"],
   ["T4", "Classification report", "per-family precision, recall, F1"]], widths=[1.5, 7, 7.5], caption="Table 5. Planned figures and tables (all generated by the notebook into outputs/)")
F_("04_accuracy_loss_curves.png", "Figure 4. Accuracy and loss curves (training dashed, validation solid)")
F_("05_model_comparison.png", "Figure 5. Test accuracy and macro-F1 by model", width=12)
F_(f"06_confusion_matrix_{best}.png", f"Figure 6. Confusion matrix of the best model ({best}) on the test set", width=13.5)
F_("07_roc_curves.png", "Figure 7. Micro-averaged ROC curves (log scale on the false-positive axis)", width=10)
F_("08_gradcam.png", "Figure 8. Grad-CAM heat-maps of the custom CNN")

H("Implementation, repository and reproducibility")
B([("Code: ", "notebooks/Malimg_CNN_Classification.ipynb – dataset loading, pre-processing, resizing and normalisation, split, augmentation, CNN, training, evaluation, confusion matrix, curves, classification report, ResNet-18 comparison, ROC, Grad-CAM, error analysis; all figures saved to outputs/figures."),
   ("Front end: ", "app/app.py (Streamlit): `streamlit run app/app.py`."),
   ("Repository: ", f"{REPO} – README with run instructions, MIT licence, requirements.txt, CITATION.cff, data/README.md with the dataset link, trained models and output figures."),
   ("Archive: ", f"Zenodo DOI: {DOI}.")])

H("References")
for ref in [
    "Bhodia, N., Prajapati, P., Di Troia, F., & Stamp, M. (2019). Transfer learning for image-based malware classification. Proc. ICISSP 2019, 719–726.",
    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. Proc. CVPR 2016, 770–778.",
    "Jain, M., Andreopoulos, W., & Stamp, M. (2021). CNN vs ELM for image-based malware classification. arXiv:2103.13820.",
    "Kalash, M., Rochan, M., Mohammed, N., Bruce, N. D. B., Wang, Y., & Iqbal, F. (2018). Malware classification with deep convolutional neural networks. Proc. NTMS 2018, 1–5.",
    "Nataraj, L., Karthikeyan, S., Jacob, G., & Manjunath, B. S. (2011). Malware images: Visualization and automatic classification. Proc. VizSec 2011. https://doi.org/10.1145/2016904.2016908",
    "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. Proc. ICCV 2017, 618–626.",
    "Vasan, D., Alazab, M., Wassan, S., Naeem, H., Safaei, B., & Zheng, Q. (2020). IMCFN: Image-based malware classification using fine-tuned convolutional neural network architecture. Computer Networks, 171, 107138."]:
    p = doc.add_paragraph(ref); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
    p.runs[0].font.size = Pt(10)

DOCS.mkdir(exist_ok=True)
out = DOCS / "Phase2_Proposal_Group10_Solomon_Chilumula.docx"; doc.save(out); print("wrote", out)
