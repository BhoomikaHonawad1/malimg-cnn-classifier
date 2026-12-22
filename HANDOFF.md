# Handoff – Pattern Recognition Phase 2 (Group 10)

**Deadline:** 22 December 2026, 22:59. Only **one** of us submits on Teams.
**Submission title:** `Phase 2 - Proposal and Code Implementation - Solomon Chilumula`

## Done
- Public repo: https://github.com/BhoomikaHonawad1/malimg-cnn-classifier (MIT licence, CITATION.cff, .zenodo.json)
- Notebook builder `tools/build_notebook.py` → `notebooks/Malimg_CNN_Classification.ipynb` (18 sections: loading,
  de-duplication, 70/15/15 split, resize + normalise, augmentation, custom CNN at 32/64/128 px, ResNet-18 transfer learning,
  curves, comparison table, classification reports, confusion matrix, ROC, Grad-CAM, error analysis, summary)
- First full training run (test set):

  | Model | Accuracy | Macro-F1 |
  |---|---|---|
  | ResNet18-TL | 99.33 % | 98.46 % |
  | CNN-32 | 98.59 % | 97.17 % |
  | CNN-64 | 96.51 % | 95.01 % |
  | CNN-128 | 93.93 % | 92.79 % |

- Streamlit front end `app/app.py` (tested): upload a PNG byteplot or a binary file, get top-5 families + Grad-CAM.
- Grad-CAM crash (in-place ReLU) is fixed in both the notebook and the app.

## Still to do (6 steps)
1. **Run the notebook once, top to bottom, so it has clean outputs.** The first run crashed at Grad-CAM (now fixed),
   so figures 08–10, `top_confusions.csv` and `summary.json` are missing.
   - Fastest: **Kaggle** → New Notebook → File → Import → upload `notebooks/Malimg_CNN_Classification.ipynb`
     → Settings: Accelerator **GPU T4**, Internet **On** → Run All (~15 min; the data downloads automatically).
     Then download `/kaggle/working/models` and `/kaggle/working/outputs` and copy them into the repo,
     plus File → Download notebook (with outputs) into `notebooks/`. Save the Kaggle notebook as **public** – that is our Kaggle link.
   - Or locally (~55 min on an M-series Mac):
     ```bash
     pip install -r requirements.txt
     cd notebooks && jupyter nbconvert --to notebook --execute --inplace \
       --ExecutePreprocessor.timeout=7200 Malimg_CNN_Classification.ipynb
     ```
2. **Build the README and the proposal** (from the repo root):
   ```bash
   python tools/build_readme.py
   python tools/build_proposal.py   # → docs/Phase2_Proposal_Group10_Solomon_Chilumula.docx
   ```
   Open the .docx and check it (all 12 required sections, tables and figures are generated from the real results).
3. **Commit and push** notebook, models, outputs, README and docs.
4. **Zenodo DOI:** Solomon logs in at zenodo.org with GitHub → Settings → GitHub → switch on `malimg-cnn-classifier`.
   Then create a release: `gh release create v1.0.0 --title "v1.0.0 – Phase 2 submission" --notes "Phase 2 submission"`.
   After 1–2 minutes the DOI appears on Zenodo (Uploads).
5. Put the DOI link (e.g. `https://doi.org/10.5281/zenodo.XXXXXXX`) into `docs/zenodo_doi.txt`, re-run both
   build scripts from step 2, commit and push.
6. **Submit on Teams:** proposal .docx + GitHub link + Zenodo DOI + Kaggle notebook link.
