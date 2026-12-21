"""Malimg malware family classifier – Streamlit front end.

Run from the repository root:  streamlit run app/app.py
Upload a byteplot PNG (e.g. from the Malimg dataset) or any binary file; the binary is converted to a
greyscale byteplot with the width rule of Nataraj et al. (2011) and classified by the trained CNN or ResNet-18.
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from model_def import ByteplotCNN, build_resnet18, grad_cam

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "models"
FIG = ROOT / "outputs" / "figures"
MET = ROOT / "outputs" / "metrics"

st.set_page_config(page_title="Malimg Malware Family Classifier", page_icon="🧬", layout="wide")


@st.cache_resource
def load_models():
    classes = json.load(open(MOD / "classes.json"))
    norm = {int(k): v for k, v in json.load(open(MOD / "normalisation.json")).items()}
    available = {}
    for r in (32, 64, 128):
        p = MOD / f"cnn_{r}.pt"
        if p.exists():
            m = ByteplotCNN(len(classes)); m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
            available[f"Custom CNN ({r}×{r})"] = ("cnn", r, m)
    p = MOD / "resnet18_tl.pt"
    if p.exists():
        m = build_resnet18(len(classes)); m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
        available["ResNet-18 transfer learning (224×224)"] = ("resnet", 128, m)
    return classes, norm, available


def binary_to_byteplot(data: bytes) -> np.ndarray:
    """Nataraj et al. (2011): image width depends on the file size, one byte = one grey pixel."""
    kb = len(data) / 1024
    width = (32 if kb < 10 else 64 if kb < 30 else 128 if kb < 60 else 256 if kb < 100 else
             384 if kb < 200 else 512 if kb < 500 else 768 if kb < 1000 else 1024)
    arr = np.frombuffer(data, dtype=np.uint8)
    h = max(1, len(arr) // width)
    return arr[: h * width].reshape(h, width)


def to_tensor(img: np.ndarray, kind: str, r: int, norm) -> torch.Tensor:
    small = np.asarray(Image.fromarray(img).resize((r, r), Image.BOX)).astype(np.float32) / 255.0
    x = torch.from_numpy(small)[None, None]
    if kind == "resnet":
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        m = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); s = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (x - m) / s
    mean, std = norm[r]
    return (x - mean) / std


classes, norm, MODELS = load_models()

st.title("🧬 Malware Family Classifier from Byteplot Images")
st.caption("Pattern Recognition – Project Phase 2 · Group 10: Bhoomika Lingaraj Honawad & Solomon Chilumula · "
           "University of Europe for Applied Sciences")

if not MODELS:
    st.error("No trained models found in `models/`. Run the notebook `notebooks/Malimg_CNN_Classification.ipynb` first.")
    st.stop()

tab_pred, tab_res, tab_about = st.tabs(["🔍 Classify a sample", "📊 Model results", "ℹ️ About"])

with tab_pred:
    left, right = st.columns([1, 1.3])
    with left:
        model_name = st.selectbox("Model", list(MODELS.keys()), index=min(1, len(MODELS) - 1))
        mode = st.radio("Input type", ["Byteplot image (PNG)", "Binary file (converted to byteplot)"], horizontal=True)
        up = st.file_uploader("Upload a file", type=["png", "jpg", "jpeg"] if mode.startswith("Byteplot") else None)
        st.info("Safety: binary files are only read as bytes and drawn as an image – they are never executed.")
    if up is not None:
        raw = up.read()
        img = (np.asarray(Image.open(io.BytesIO(raw)).convert("L")) if mode.startswith("Byteplot")
               else binary_to_byteplot(raw))
        kind, r, model = MODELS[model_name]
        x = to_tensor(img, kind, r, norm)
        t0 = time.time()
        with torch.no_grad():
            prob = F.softmax(model(x), 1)[0].numpy()
        ms = 1000 * (time.time() - t0)
        top = np.argsort(prob)[::-1][:5]
        layer = model.features[-4] if kind == "cnn" else model.layer4[-1]
        cam, _ = grad_cam(model, layer, x)
        with left:
            st.image(img, caption=f"Byteplot ({img.shape[1]}×{img.shape[0]} px)", clamp=True, use_container_width=True)
        with right:
            st.subheader(f"Prediction: **{classes[top[0]]}**")
            st.metric("Confidence", f"{100 * prob[top[0]]:.1f} %", help=f"inference time {ms:.1f} ms on CPU")
            st.bar_chart(pd.DataFrame({"probability": prob[top]}, index=[classes[i] for i in top]), horizontal=True)
            small = np.asarray(Image.fromarray(img).resize((cam.shape[1], cam.shape[0]), Image.BOX))
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(6, 3))
            ax[0].imshow(small, cmap="gray"); ax[0].set_title("model input"); ax[0].axis("off")
            ax[1].imshow(small, cmap="gray"); ax[1].imshow(cam, cmap="jet", alpha=0.45); ax[1].set_title("Grad-CAM"); ax[1].axis("off")
            st.pyplot(fig)
            if prob[top[0]] < 0.5:
                st.warning("Low confidence – the sample may belong to a family that is not in the 24 training classes.")
    else:
        with right:
            st.write("Upload a Malimg byteplot (PNG) to see the predicted family, the top-5 probabilities and a Grad-CAM heat-map.")

with tab_res:
    if (MET / "model_comparison.csv").exists():
        comp = pd.read_csv(MET / "model_comparison.csv", index_col=0)
        st.subheader("Test-set comparison")
        st.dataframe(comp.style.format({"params": "{:,.0f}", "accuracy": "{:.4f}", "macro_f1": "{:.4f}", "weighted_f1": "{:.4f}",
                                        "macro_auc": "{:.4f}", "train_time_s": "{:.0f}", "infer_ms_per_img": "{:.2f}"}))
    figs = sorted(FIG.glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for c, f in zip(cols, figs[i:i + 2]):
            c.image(str(f), caption=f.stem.replace("_", " "), use_container_width=True)

with tab_about:
    st.markdown("""
**Problem.** Malware binaries can be drawn as greyscale *byteplot* images (one byte = one pixel). Files of the same
family share visual texture, so image classifiers can recognise the family without running the file.

**Data.** Malimg (Nataraj et al., 2011): 9,339 images from 25 families. Exact duplicates (14.1 %) are removed before
splitting; Yuner.A keeps a single unique image and is dropped, leaving 24 families.

**Models.** A compact 6-layer CNN trained from scratch at 32, 64 and 128 px, and an ImageNet-pre-trained ResNet-18
fine-tuned on 224 px inputs. Evaluation: accuracy, macro-F1, ROC-AUC, confusion matrix, Grad-CAM.

**Limitations.** Only the 24 Malimg families are known to the model; new families or packed/obfuscated samples may be
misclassified. This is a research prototype, not an antivirus.
""")
