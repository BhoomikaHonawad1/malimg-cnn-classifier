"""Writes README.md with the real results from outputs/metrics (run after the notebook)."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs" / "metrics"
S = json.load(open(MET / "summary.json"))
C = pd.read_csv(MET / "model_comparison.csv", index_col=0)
DOI = (ROOT / "docs" / "zenodo_doi.txt").read_text().strip() if (ROOT / "docs" / "zenodo_doi.txt").exists() else None
best = S["best_model"]
D = pd.read_csv(MET / "duplicate_audit.csv", index_col=0)
UNIQ = int(D['unique'].sum()); NDUP = S['images_original'] - UNIQ

rows = "\n".join(f"| {m} | {r.input} | {int(r.params):,} | {100*r.accuracy:.2f} % | {100*r.macro_f1:.2f} % | {r.macro_auc:.4f} | {r.train_time_s:.0f} | {r.infer_ms_per_img:.2f} |"
                 for m, r in C.iterrows())
badge = f"[![DOI](https://zenodo.org/badge/DOI/{DOI.split('doi.org/')[-1]}.svg)]({DOI})" if DOI else "DOI: will be added after the first release is archived on Zenodo."

readme = f"""# Malware Family Classification from Byteplot Images with CNNs

{badge}
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

**Pattern Recognition – Project Phase 2 (Proposal and Code Implementation)**
Group 10: **Bhoomika Lingaraj Honawad** and **Solomon Chilumula** · M.Sc. Software Engineering · University of Europe for Applied Sciences, Potsdam

A malware binary can be drawn as a greyscale *byteplot* (one byte = one pixel). This project trains a **custom CNN**
and a **ResNet-18 transfer-learning model** to recognise the malware family of a byteplot from the **Malimg** dataset,
on a **de-duplicated, leakage-free** split, and provides a **Streamlit web front end** with Grad-CAM explanations.

![Pipeline](outputs/figures/00_methodology_pipeline.png)

## Results (test set, {S['split']['test']:,} unique images, 24 families)

| Model | Input | Parameters | Accuracy | Macro-F1 | Macro ROC-AUC | Train time (s) | Inference (ms/img) |
|---|---|---|---|---|---|---|---|
{rows}

Best model by macro-F1: **{best}**. Exact duplicates ({NDUP:,} images, {100*NDUP/S['images_original']:.1f} %) were removed **before** splitting,
so no test image has a copy in the training set.

| Confusion matrix | Grad-CAM |
|---|---|
| ![cm](outputs/figures/06_confusion_matrix_{best}.png) | ![gc](outputs/figures/08_gradcam.png) |

More figures: [`outputs/figures/`](outputs/figures) · metrics and classification reports: [`outputs/metrics/`](outputs/metrics)

## Repository structure

```
malimg-cnn-classifier/
├── notebooks/Malimg_CNN_Classification.ipynb   # full pipeline (Kaggle-ready, executed with outputs)
├── app/app.py, app/model_def.py                # Streamlit front end + shared model code
├── models/                                     # trained weights (CNN 32/64/128 px, ResNet-18), classes, normalisation
├── outputs/figures/                            # all saved figures (PNG)
├── outputs/metrics/                            # CSV/JSON results, classification reports, duplicate audit
├── data/README.md                              # dataset description and download link (data not stored)
├── docs/                                       # Phase 2 proposal document
├── tools/                                      # scripts that build the notebook, README and proposal
├── requirements.txt · LICENSE · CITATION.cff · .zenodo.json
```

## Dataset

**Malimg** (Nataraj et al., 2011): {S['images_original']:,} greyscale PNG byteplots, 25 families.
Link used: <https://huggingface.co/datasets/yanjunxi/Malimg>. See [`data/README.md`](data/README.md).
The notebook downloads the data automatically, finds a Kaggle copy under `/kaggle/input`, or uses `MALIMG_DIR`.

| Pre-processing step | Result |
|---|---|
| Exact-duplicate removal (MD5 of decoded pixels) | {S['images_original']:,} → {UNIQ:,} unique images |
| Families with < 3 unique images removed | Yuner.A → **24 classes**, {S['images_used']:,} images |
| Stratified split 70 / 15 / 15 (seed 42) | train {S['split']['train']:,} · val {S['split']['val']:,} · test {S['split']['test']:,} |
| Resize (area averaging) + normalisation | 32, 64, 128 px; training-set mean/std (ImageNet stats for ResNet-18) |
| Augmentation (train only) | ±4 % translation, brightness/contrast jitter, Gaussian noise – no flips/rotations |

## How to run

```bash
git clone https://github.com/BhoomikaHonawad1/malimg-cnn-classifier.git
cd malimg-cnn-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt

# 1) train and evaluate (downloads Malimg on first run; ~15 min on a Kaggle GPU, longer on a laptop)
jupyter notebook notebooks/Malimg_CNN_Classification.ipynb      # or: Run All on Kaggle (GPU)

# 2) start the web front end (uses the weights in models/)
streamlit run app/app.py
```

In the web app, upload a Malimg byteplot (PNG) or any binary file. Binaries are only read as bytes, converted to a byteplot
with Nataraj's width rule and **never executed**. The app shows the predicted family, the top-5 probabilities and a Grad-CAM heat-map.

## Notebook contents

1. Setup and reproducibility (seeds, device) · 2. Dataset loading · 3. Dataset description and class distribution ·
4. Exact-duplicate removal · 5. Stratified train/val/test split · 6. Resizing and normalisation · 7. Data augmentation ·
8. CNN model · 9. Training (AdamW, class weights, early stopping on macro-F1) · 10. ResNet-18 transfer learning ·
11. Accuracy/loss curves · 12. Test evaluation and model comparison table · 13. Classification report · 14. Confusion matrix ·
15. ROC curves · 16. Grad-CAM · 17. Error analysis · 18. Summary/export

## Citation

If you use this code, please cite it via [`CITATION.cff`](CITATION.cff){' or the Zenodo DOI ' + DOI if DOI else ''}.

## References

- Nataraj, L., Karthikeyan, S., Jacob, G., & Manjunath, B. S. (2011). Malware images: Visualization and automatic classification. *VizSec 2011*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*.

## Licence

MIT – see [`LICENSE`](LICENSE). The Malimg dataset is subject to its original authors' terms.
"""
(ROOT / "README.md").write_text(readme); print("wrote README.md")
