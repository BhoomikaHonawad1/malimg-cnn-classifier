# Malware Family Classification from Byteplot Images with CNNs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25535117.svg)](https://doi.org/10.5281/zenodo.25535117)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

**Pattern Recognition – Project Phase 2 (Proposal and Code Implementation)**
Group 10: **Bhoomika Lingaraj Honawad** and **Solomon Chilumula** · M.Sc. Software Engineering · University of Europe for Applied Sciences, Potsdam

A malware binary can be drawn as a greyscale *byteplot* (one byte = one pixel). This project trains a **custom CNN**
and a **ResNet-18 transfer-learning model** to recognise the malware family of a byteplot from the **Malimg** dataset,
on a **de-duplicated, leakage-free** split, and provides a **Streamlit web front end** with Grad-CAM explanations.

![Pipeline](outputs/figures/00_methodology_pipeline.png)

## Results (test set, 1,203 unique images, 24 families)

| Model | Input | Parameters | Accuracy | Macro-F1 | Macro ROC-AUC | Train time (s) | Inference (ms/img) |
|---|---|---|---|---|---|---|---|
| CNN-32 | 32x32 | 306,488 | 98.50 % | 97.92 % | 0.9997 | 69 | 0.09 |
| CNN-64 | 64x64 | 306,488 | 93.77 % | 92.47 % | 0.9985 | 64 | 0.17 |
| CNN-128 | 128x128 | 306,488 | 94.18 % | 89.76 % | 0.9975 | 184 | 0.50 |
| ResNet18-TL | 224x224 | 11,188,824 | 98.67 % | 97.20 % | 0.9995 | 181 | 1.43 |

Best model by macro-F1: **CNN-32**. Exact duplicates (1,320 images, 14.1 %) were removed **before** splitting,
so no test image has a copy in the training set.

| Confusion matrix | Grad-CAM |
|---|---|
| ![cm](outputs/figures/06_confusion_matrix_CNN-32.png) | ![gc](outputs/figures/08_gradcam.png) |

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

**Malimg** (Nataraj et al., 2011): 9,339 greyscale PNG byteplots, 25 families.
Link used: <https://huggingface.co/datasets/yanjunxi/Malimg>. See [`data/README.md`](data/README.md).
The notebook downloads the data automatically, finds a Kaggle copy under `/kaggle/input`, or uses `MALIMG_DIR`.

| Pre-processing step | Result |
|---|---|
| Exact-duplicate removal (MD5 of decoded pixels) | 9,339 → 8,019 unique images |
| Families with < 3 unique images removed | Yuner.A → **24 classes**, 8,018 images |
| Stratified split 70 / 15 / 15 (seed 42) | train 5,612 · val 1,203 · test 1,203 |
| Resize (area averaging) + normalisation | 32, 64, 128 px; training-set mean/std (ImageNet stats for ResNet-18) |
| Augmentation (train only) | ±4 % translation, brightness/contrast jitter, Gaussian noise – no flips/rotations |

## How to run

```bash
git clone https://github.com/BhoomikaHonawad1/malimg-cnn-classifier.git
cd malimg-cnn-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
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

If you use this code, please cite it via [`CITATION.cff`](CITATION.cff) or the Zenodo DOI https://doi.org/10.5281/zenodo.25535117.

## References

- Nataraj, L., Karthikeyan, S., Jacob, G., & Manjunath, B. S. (2011). Malware images: Visualization and automatic classification. *VizSec 2011*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*.

## Licence

MIT – see [`LICENSE`](LICENSE). The Malimg dataset is subject to its original authors' terms.
