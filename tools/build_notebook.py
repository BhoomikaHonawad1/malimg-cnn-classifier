"""Builds notebooks/Malimg_CNN_Classification.ipynb from the cells below (run: python tools/build_notebook.py)."""
import nbformat as nbf
from pathlib import Path

C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Malware Family Classification from Byteplot Images with CNNs
**Pattern Recognition – Project Phase 2 (Group 10: Bhoomika Lingaraj Honawad, Solomon Chilumula)**
M.Sc. Software Engineering, University of Europe for Applied Sciences

This notebook implements the methodology of our proposal *"How Small Can a Malware Image Be?"*:

1. Load the **Malimg** dataset (9,339 greyscale byteplot images, 25 malware families).
2. **Remove exact duplicate images** (pixel-level hash) so that no image appears in both training and test data.
3. Resize and normalise the images, split them into **train / validation / test (70 / 15 / 15, stratified)**.
4. Train a **custom CNN** with light data augmentation and class weights, at several input sizes (32, 64, 128 px).
5. Fine-tune a **transfer-learning model (ResNet-18, ImageNet weights)** and compare.
6. Evaluate with accuracy, macro-F1, classification report, confusion matrix, accuracy/loss curves, ROC curves,
   Grad-CAM and an error analysis. All figures are saved to `outputs/figures/`.

The notebook runs on **Kaggle** (GPU), on a laptop (Apple MPS / CUDA / CPU) and finds or downloads the data automatically.
""")

md("## 1. Setup and reproducibility")
code(r"""
import os, sys, time, json, hashlib, random, zipfile, urllib.request
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import models

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, classification_report, confusion_matrix,
                             roc_curve, auc, roc_auc_score)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
set_seed()

DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
          else "cpu")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT = ROOT / "outputs"; FIG = OUT / "figures"; MET = OUT / "metrics"; MOD = ROOT / "models"
for d in (FIG, MET, MOD): d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})
def savefig(name):
    plt.savefig(FIG / f"{name}.png"); plt.show()
print("PyTorch", torch.__version__, "| device:", DEVICE, "| project root:", ROOT)
""")

md(r"""
## 2. Dataset loading
**Malimg** (Nataraj et al., 2011) – each malware binary is read as a stream of bytes and drawn as a greyscale image
(one byte = one pixel; image width depends on file size).
Dataset link (mirror used here): <https://huggingface.co/datasets/yanjunxi/Malimg> · Kaggle copies are also available
(e.g. search "Malimg" on Kaggle Datasets). The family name is the name of the folder that contains each PNG.

The cell below looks for the data in this order: `MALIMG_DIR` environment variable → `/kaggle/input` → `data/malimg_raw`
→ downloads the three zip files from Hugging Face.
""")
code(r"""
FAMILIES_HINT = {"Allaple.A", "Yuner.A", "Lolyda.AA1"}

def find_malimg_dir():
    cands = [os.environ.get("MALIMG_DIR"), "/kaggle/input", str(ROOT / "data" / "malimg_raw")]
    for c in cands:
        if c and Path(c).exists():
            hits = [p for p in Path(c).rglob("*") if p.is_dir() and p.name in FAMILIES_HINT]
            if hits: return Path(c)
    return None

DATA_DIR = find_malimg_dir()
if DATA_DIR is None:  # download from the Hugging Face mirror (~1 GB)
    DATA_DIR = ROOT / "data" / "malimg_raw"; zdir = ROOT / "data" / "malimg_zip"
    DATA_DIR.mkdir(parents=True, exist_ok=True); zdir.mkdir(parents=True, exist_ok=True)
    for part in ("train", "val", "test"):
        z = zdir / f"{part}.zip"
        if not z.exists():
            print("downloading", part); urllib.request.urlretrieve(
                f"https://huggingface.co/datasets/yanjunxi/Malimg/resolve/main/{part}.zip", z)
        zipfile.ZipFile(z).extractall(DATA_DIR / part)

paths = sorted(p for p in DATA_DIR.rglob("*.png"))
labels_all = [p.parent.name for p in paths]
print(f"Found {len(paths)} images in {len(set(labels_all))} families under {DATA_DIR}")
""")

md("## 3. Dataset description: classes, image types and class distribution")
code(r"""
sizes = []
for p in paths[::25]:                     # sample of image sizes (width x height)
    with Image.open(p) as im: sizes.append((im.width, im.height, im.mode))
sz = pd.DataFrame(sizes, columns=["width", "height", "mode"])
print("Image type:", sz["mode"].value_counts().to_dict(), "| widths:", sorted(sz.width.unique()))
print("Height range:", sz.height.min(), "-", sz.height.max())

dist = pd.Series(labels_all).value_counts().rename("images").to_frame()
dist.to_csv(MET / "class_distribution_original.csv")
display(dist.T)
""")

md(r"""
## 4. Pre-processing: exact-duplicate removal
Malimg contains many **identical images** (e.g. almost all Yuner.A samples are the same picture).
If a copy lands in both training and test sets the model can simply memorise it, which inflates accuracy.
We therefore hash the decoded pixels (MD5 of shape + pixel bytes) and keep one image per (hash, family).
Families with fewer than 3 unique images cannot be split into train/val/test and are removed.
""")
code(r"""
records = []
for p, y in zip(paths, labels_all):
    with Image.open(p) as im:
        a = np.asarray(im.convert("L"))
    h = hashlib.md5(str(a.shape).encode() + a.tobytes()).hexdigest()
    records.append((str(p), y, h))
df = pd.DataFrame(records, columns=["path", "family", "hash"])
dedup = df.drop_duplicates(["hash", "family"]).copy()
counts = dedup.family.value_counts()
dropped = counts[counts < 3].index.tolist()
dedup = dedup[~dedup.family.isin(dropped)].reset_index(drop=True)

dup_table = pd.DataFrame({"original": df.family.value_counts(), "unique": df.drop_duplicates(["hash","family"]).family.value_counts()})
dup_table["duplicates_%"] = (100 * (1 - dup_table.unique / dup_table.original)).round(1)
dup_table.sort_values("original", ascending=False).to_csv(MET / "duplicate_audit.csv")
print(f"Original: {len(df)} images | unique: {len(df.drop_duplicates(['hash','family']))} "
      f"({100*(1-len(df.drop_duplicates(['hash','family']))/len(df)):.1f}% exact duplicates)")
print("Families removed (<3 unique images):", dropped, "| families kept:", dedup.family.nunique(), "| images kept:", len(dedup))
display(dup_table[dup_table["duplicates_%"] > 0].sort_values("duplicates_%", ascending=False))

fig, ax = plt.subplots(figsize=(11, 4))
o = dup_table.sort_values("original", ascending=False)
ax.bar(o.index, o.unique, color="#2E75B6", label="unique images")
ax.bar(o.index, o.original - o.unique, bottom=o.unique, color="#F4B183", label="exact duplicates (removed)")
ax.set_yscale("log"); ax.set_ylabel("images (log scale)"); ax.set_title("Malimg class distribution and duplicates")
plt.xticks(rotation=75, fontsize=8); ax.legend(); savefig("01_class_distribution_duplicates")
""")

md("## 5. Train / validation / test split (stratified 70 / 15 / 15)")
code(r"""
CLASSES = sorted(dedup.family.unique()); C2I = {c: i for i, c in enumerate(CLASSES)}; N_CLASSES = len(CLASSES)
dedup["y"] = dedup.family.map(C2I)
train_df, tmp_df = train_test_split(dedup, test_size=0.30, stratify=dedup.y, random_state=SEED)
val_df, test_df = train_test_split(tmp_df, test_size=0.50, stratify=tmp_df.y, random_state=SEED)
for n, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    print(f"{n:5s}: {len(d):5d} images, {d.y.nunique()} classes")
assert not (set(train_df.hash) & set(test_df.hash)), "duplicate leakage!"
json.dump(CLASSES, open(MOD / "classes.json", "w"), indent=1)
""")

md(r"""
## 6. Image resizing and normalisation
Byteplots have different sizes, so every image is resized to a square **R × R** grid with area averaging
(box filter), scaled to [0, 1] and standardised with the training-set mean and standard deviation.
We cache the resized images for R = 32, 64 and 128 px.
""")
code(r"""
RESOLUTIONS = [32, 64, 128]
def load_resized(path_list, r):
    out = np.empty((len(path_list), r, r), dtype=np.uint8)
    for i, p in enumerate(path_list):
        with Image.open(p) as im:
            out[i] = np.asarray(im.convert("L").resize((r, r), Image.BOX))
    return out

t0 = time.time()
CACHE = {r: {s: load_resized(d.path.tolist(), r) for s, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
         for r in RESOLUTIONS}
Y = {s: d.y.values for s, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
NORM = {r: (CACHE[r]["train"].mean() / 255.0, CACHE[r]["train"].std() / 255.0) for r in RESOLUTIONS}
json.dump({str(k): v for k, v in NORM.items()}, open(MOD / "normalisation.json", "w"), indent=1)
print(f"resized in {time.time()-t0:.1f}s; normalisation (mean, std):", {k: tuple(round(x, 3) for x in v) for k, v in NORM.items()})

fam_show = ["Allaple.A", "Lolyda.AA1", "C2LOP.P", "Swizzor.gen!E", "Autorun.K"]
fig, axes = plt.subplots(len(fam_show), 3, figsize=(5, 8))
for i, f in enumerate(fam_show):
    j = int(np.where(train_df.family.values == f)[0][0])
    for k, r in enumerate(RESOLUTIONS):
        axes[i, k].imshow(CACHE[r]["train"][j], cmap="gray", vmin=0, vmax=255); axes[i, k].axis("off")
        axes[i, k].set_title(f"{f} – {r}×{r}" if k == 0 else f"{r}×{r}", fontsize=7)
plt.suptitle("Byteplots of five families at three resolutions"); savefig("02_byteplot_examples")
""")

md(r"""
## 7. Data augmentation and data loaders
Byteplots are not natural photos: flipping or rotating them would move bytes to positions that never occur in real
files. We therefore use only **light, structure-preserving augmentation** on the training set:
small random translations (±4 % of the image) and small brightness/contrast jitter, plus Gaussian noise.
Validation and test images are never augmented.
""")
code(r"""
class ByteplotDataset(Dataset):
    def __init__(self, imgs, ys, mean, std, augment=False, rgb=False, out_size=None):
        self.x, self.y, self.mean, self.std = imgs, ys, mean, std
        self.augment, self.rgb, self.out_size = augment, rgb, out_size
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = torch.from_numpy(self.x[i]).float().div(255).unsqueeze(0)          # 1 x R x R in [0,1]
        if self.augment:
            r = x.shape[-1]; s = max(1, int(0.04 * r))
            dx, dy = np.random.randint(-s, s + 1, 2)
            x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(1, 2))
            x = (x - 0.5) * np.random.uniform(0.9, 1.1) + 0.5 + np.random.uniform(-0.05, 0.05)
            x = (x + 0.01 * torch.randn_like(x)).clamp(0, 1)
        if self.out_size and self.out_size != x.shape[-1]:
            x = F.interpolate(x.unsqueeze(0), size=self.out_size, mode="bilinear", align_corners=False).squeeze(0)
        if self.rgb:   # ImageNet normalisation for the pre-trained model
            x = x.repeat(3, 1, 1)
            m = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); sd = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            return (x - m) / sd, int(self.y[i])
        return (x - self.mean) / self.std, int(self.y[i])

def loaders(r, bs=64, rgb=False, out_size=None):
    m, s = NORM[r]
    mk = lambda split, aug, sh: DataLoader(ByteplotDataset(CACHE[r][split], Y[split], m, s, aug, rgb, out_size),
                                           batch_size=bs, shuffle=sh, num_workers=0)
    return mk("train", True, True), mk("val", False, False), mk("test", False, False)

# show augmented samples
tl, _, _ = loaders(64)
xb, yb = next(iter(tl))
fig, axes = plt.subplots(2, 6, figsize=(10, 3.6))
for a, x, y in zip(axes.ravel(), xb[:12], yb[:12]):
    a.imshow(x[0], cmap="gray"); a.set_title(CLASSES[y], fontsize=7); a.axis("off")
plt.suptitle("Augmented training batch (64×64)"); savefig("03_augmented_batch")

CLASS_W = torch.tensor(compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=Y["train"]), dtype=torch.float32)
""")

md(r"""
## 8. CNN model development
A compact CNN designed for small greyscale byteplots: three convolution blocks
(Conv 3×3 → BatchNorm → ReLU → Conv 3×3 → BatchNorm → ReLU → MaxPool → Dropout) with 32, 64 and 128 filters,
global average pooling (works for any input size) and a dropout + fully connected classifier.
""")
code(r"""
class ByteplotCNN(nn.Module):
    def __init__(self, n_classes, in_ch=1, widths=(32, 64, 128), p_drop=0.3):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2), nn.Dropout2d(0.1)]
            c = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(p_drop), nn.Linear(c, 128), nn.ReLU(inplace=True),
                                        nn.Dropout(p_drop), nn.Linear(128, n_classes))
    def forward(self, x): return self.classifier(self.pool(self.features(x)))

def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
print(ByteplotCNN(N_CLASSES)); print("trainable parameters:", f"{n_params(ByteplotCNN(N_CLASSES)):,}")
""")

md(r"""
## 9. Model training
AdamW optimiser, weighted cross-entropy (class weights against imbalance), learning-rate reduction on plateau and
**early stopping on validation macro-F1**; the best checkpoint is restored at the end.
""")
code(r"""
@torch.no_grad()
def predict(model, loader):
    model.eval(); P, T = [], []
    for x, y in loader:
        P.append(F.softmax(model(x.to(DEVICE)), 1).cpu()); T.append(y)
    return torch.cat(P).numpy(), torch.cat(T).numpy()

def train_model(model, tl, vl, epochs=30, lr=1e-3, wd=1e-4, patience=6, name="model"):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    crit = nn.CrossEntropyLoss(weight=CLASS_W.to(DEVICE))
    hist, best, best_state, wait, t0 = [], -1, None, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train(); tl_loss, correct, n = 0.0, 0, 0
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); out = model(x); loss = crit(out, y); loss.backward(); opt.step()
            tl_loss += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        model.eval(); vloss, vn = 0.0, 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(DEVICE), y.to(DEVICE); vloss += crit(model(x), y).item() * len(y); vn += len(y)
        pv, tv = predict(model, vl)
        vacc, vf1 = accuracy_score(tv, pv.argmax(1)), f1_score(tv, pv.argmax(1), average="macro")
        hist.append(dict(epoch=ep, train_loss=tl_loss/n, train_acc=correct/n, val_loss=vloss/vn, val_acc=vacc, val_f1=vf1))
        sched.step(vf1)
        print(f"[{name}] epoch {ep:2d} | loss {tl_loss/n:.3f} acc {correct/n:.3f} | val loss {vloss/vn:.3f} acc {vacc:.3f} macro-F1 {vf1:.3f}")
        if vf1 > best + 1e-4: best, wait, best_state = vf1, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: print(f"[{name}] early stopping at epoch {ep}"); break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), time.time() - t0

RESULTS, HISTORIES, MODELS = {}, {}, {}
for r in RESOLUTIONS:                           # custom CNN at 32, 64 and 128 px
    set_seed(); tl, vl, te = loaders(r)
    m, h, secs = train_model(ByteplotCNN(N_CLASSES), tl, vl, epochs=30, lr=1e-3, name=f"CNN-{r}")
    MODELS[f"CNN-{r}"], HISTORIES[f"CNN-{r}"] = m, h
    RESULTS[f"CNN-{r}"] = dict(res=r, train_time_s=secs, loaders=(tl, vl, te))
    torch.save(m.state_dict(), MOD / f"cnn_{r}.pt")
""")

md(r"""
## 10. Transfer learning: ResNet-18 (ImageNet pre-trained)
The greyscale byteplot (128 px, upsampled to 224 px) is copied to three channels and normalised with ImageNet
statistics. All layers are fine-tuned with a smaller learning rate; the last layer is replaced by a 24-class head.
""")
code(r"""
set_seed()
try:
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
except Exception as e:                           # offline fallback (Kaggle without internet)
    print("Could not download ImageNet weights, training from scratch:", e); resnet = models.resnet18(weights=None)
resnet.fc = nn.Linear(resnet.fc.in_features, N_CLASSES)
tl, vl, te = loaders(128, bs=48, rgb=True, out_size=224)
resnet, h, secs = train_model(resnet, tl, vl, epochs=12, lr=3e-4, patience=4, name="ResNet18")
MODELS["ResNet18-TL"], HISTORIES["ResNet18-TL"] = resnet, h
RESULTS["ResNet18-TL"] = dict(res=224, train_time_s=secs, loaders=(tl, vl, te))
torch.save(resnet.state_dict(), MOD / "resnet18_tl.pt")
""")

md("## 11. Accuracy and loss curves")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, h in HISTORIES.items():
    axes[0].plot(h.epoch, h.train_acc, "--", label=f"{name} train"); axes[0].plot(h.epoch, h.val_acc, label=f"{name} val")
    axes[1].plot(h.epoch, h.train_loss, "--", label=f"{name} train"); axes[1].plot(h.epoch, h.val_loss, label=f"{name} val")
axes[0].set(title="Accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0.5, 1.0)); axes[1].set(title="Loss", xlabel="epoch", ylabel="cross-entropy")
for a in axes: a.grid(alpha=.3)
axes[1].legend(fontsize=7, ncol=2); savefig("04_accuracy_loss_curves")
pd.concat({k: v for k, v in HISTORIES.items()}).to_csv(MET / "training_history.csv")
""")

md("## 12. Model evaluation on the held-out test set and model comparison table")
code(r"""
rows, PRED = [], {}
for name, m in MODELS.items():
    te = RESULTS[name]["loaders"][2]
    t0 = time.time(); P, T = predict(m, te); ms = 1000 * (time.time() - t0) / len(T)
    PRED[name] = (P, T)
    yb = label_binarize(T, classes=np.arange(N_CLASSES))
    rows.append(dict(model=name, input=f"{RESULTS[name]['res']}x{RESULTS[name]['res']}", params=n_params(m),
                     accuracy=accuracy_score(T, P.argmax(1)), macro_f1=f1_score(T, P.argmax(1), average="macro"),
                     weighted_f1=f1_score(T, P.argmax(1), average="weighted"),
                     macro_auc=roc_auc_score(yb, P, average="macro"),
                     train_time_s=RESULTS[name]["train_time_s"], infer_ms_per_img=ms))
COMP = pd.DataFrame(rows).set_index("model")
COMP.to_csv(MET / "model_comparison.csv")
display(COMP.style.format({"params": "{:,}", "accuracy": "{:.4f}", "macro_f1": "{:.4f}", "weighted_f1": "{:.4f}",
                           "macro_auc": "{:.4f}", "train_time_s": "{:.0f}", "infer_ms_per_img": "{:.2f}"}))

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(COMP)); ax.bar(x - 0.2, COMP.accuracy, 0.4, label="accuracy", color="#2E75B6")
ax.bar(x + 0.2, COMP.macro_f1, 0.4, label="macro-F1", color="#ED7D31")
ax.set_xticks(x, COMP.index); ax.set_ylim(0.8, 1.0); ax.set_title("Test performance by model"); ax.legend(); ax.grid(axis="y", alpha=.3)
for i, (a, f) in enumerate(zip(COMP.accuracy, COMP.macro_f1)):
    ax.text(i - 0.2, a + 0.003, f"{a:.3f}", ha="center", fontsize=7); ax.text(i + 0.2, f + 0.003, f"{f:.3f}", ha="center", fontsize=7)
savefig("05_model_comparison")
BEST = COMP.macro_f1.idxmax(); print("Best model by macro-F1:", BEST)
""")

md("## 13. Classification report (best model)")
code(r"""
P, T = PRED[BEST]
rep = classification_report(T, P.argmax(1), target_names=CLASSES, digits=3, zero_division=0)
print(f"Classification report – {BEST}\n", rep)
pd.DataFrame(classification_report(T, P.argmax(1), target_names=CLASSES, output_dict=True, zero_division=0)).T.to_csv(MET / f"classification_report_{BEST}.csv")
for name in MODELS:
    if name != BEST:
        pd.DataFrame(classification_report(PRED[name][1], PRED[name][0].argmax(1), target_names=CLASSES, output_dict=True, zero_division=0)).T.to_csv(MET / f"classification_report_{name}.csv")
""")

md("## 14. Confusion matrix")
code(r"""
def plot_cm(name):
    P, T = PRED[name]; cm = confusion_matrix(T, P.argmax(1), labels=np.arange(N_CLASSES))
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8.5)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES), CLASSES, rotation=90, fontsize=7); ax.set_yticks(range(N_CLASSES), CLASSES, fontsize=7)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if cmn[i, j] > .5 else "black")
    ax.set(xlabel="predicted family", ylabel="true family", title=f"Confusion matrix – {name} (test set; colour = row-normalised)")
    plt.colorbar(im, fraction=0.046); savefig(f"06_confusion_matrix_{name}")
    return cm
CM = plot_cm(BEST)
plot_cm("ResNet18-TL") if BEST != "ResNet18-TL" else None
""")

md("## 15. ROC curves (one-vs-rest)")
code(r"""
fig, ax = plt.subplots(figsize=(6, 5))
for name, (P, T) in PRED.items():
    yb = label_binarize(T, classes=np.arange(N_CLASSES)); fpr, tpr, _ = roc_curve(yb.ravel(), P.ravel())
    ax.plot(fpr, tpr, label=f"{name} (micro-AUC = {auc(fpr, tpr):.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set(xlabel="false positive rate", ylabel="true positive rate", title="Micro-averaged ROC curves")
ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.legend(fontsize=8); ax.grid(alpha=.3); savefig("07_roc_curves")
""")

md(r"""
## 16. Grad-CAM: where does the CNN look?
Grad-CAM weights the last convolutional feature maps by the gradient of the predicted class score.
Bright regions are the byte regions (e.g. code or resource sections) that drove the decision.
""")
code(r"""
def grad_cam(model, layer, x, cls=None):
    for mod in model.modules():          # in-place ReLUs break backward hooks
        if isinstance(mod, nn.ReLU): mod.inplace = False
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval(); x = x.to(DEVICE).requires_grad_(True); out = model(x)
    cls = out.argmax(1).item() if cls is None else cls
    model.zero_grad(); out[0, cls].backward(); h1.remove(); h2.remove()
    w = grads["g"].mean((2, 3), keepdim=True); cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), cls

cnn_name = max([k for k in MODELS if k.startswith("CNN")], key=lambda k: COMP.loc[k, "macro_f1"])
cnn = MODELS[cnn_name]; r = RESULTS[cnn_name]["res"]; target_layer = cnn.features[-4]   # last BatchNorm of block 3 (ReLU is applied inside Grad-CAM)
te_ds = RESULTS[cnn_name]["loaders"][2].dataset
picks = [int(np.where(Y["test"] == C2I[f])[0][0]) for f in ["Allaple.A", "Lolyda.AA1", "C2LOP.P", "Swizzor.gen!E", "Fakerean", "Autorun.K"] if f in C2I]
fig, axes = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 4.6))
for k, i in enumerate(picks):
    x, y = te_ds[i]; cam, c = grad_cam(cnn, target_layer, x.unsqueeze(0))
    axes[0, k].imshow(CACHE[r]["test"][i], cmap="gray"); axes[0, k].set_title(CLASSES[y], fontsize=8)
    axes[1, k].imshow(CACHE[r]["test"][i], cmap="gray"); axes[1, k].imshow(cam, cmap="jet", alpha=.45)
    axes[1, k].set_title(("✓ " if c == y else "✗ ") + CLASSES[c], fontsize=8)
    for a in axes[:, k]: a.axis("off")
plt.suptitle(f"Grad-CAM – {cnn_name} (top: input, bottom: heat-map with prediction)"); savefig("08_gradcam")
""")

md("## 17. Error analysis")
code(r"""
P, T = PRED[BEST]; pred = P.argmax(1)
pairs = Counter((CLASSES[t], CLASSES[p]) for t, p in zip(T, pred) if t != p)
err = pd.DataFrame([(a, b, n) for (a, b), n in pairs.most_common(10)], columns=["true", "predicted", "count"])
err.to_csv(MET / "top_confusions.csv", index=False); print(f"{BEST}: {(pred != T).sum()} errors out of {len(T)} test images"); display(err)

f1s = pd.Series(f1_score(T, pred, average=None, labels=np.arange(N_CLASSES)), index=CLASSES).sort_values()
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.bar(f1s.index, f1s.values, color=["#C00000" if v < .9 else "#2E75B6" for v in f1s])
ax.set_ylim(0, 1.02); ax.set_ylabel("F1"); ax.set_title(f"Per-family F1 – {BEST} (red: F1 < 0.90)"); plt.xticks(rotation=75, fontsize=8)
savefig("09_per_family_f1")

wrong = np.where(pred != T)[0][:12]
if len(wrong):
    res_b = RESULTS[BEST]["res"] if BEST.startswith("CNN") else 128
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.4))
    for a in axes.ravel(): a.axis("off")
    for a, i in zip(axes.ravel(), wrong):
        a.imshow(CACHE[res_b]["test"][i], cmap="gray"); a.set_title(f"true {CLASSES[T[i]]}\npred {CLASSES[pred[i]]}", fontsize=7)
    plt.suptitle(f"Misclassified test images – {BEST}"); savefig("10_misclassified_examples")
""")

md("## 18. Summary and export for the web front end")
code(r"""
summary = dict(dataset="Malimg (de-duplicated)", images_original=len(df), images_used=len(dedup), classes=N_CLASSES,
               split=dict(train=len(train_df), val=len(val_df), test=len(test_df)), best_model=BEST,
               results=COMP[["accuracy", "macro_f1", "macro_auc", "params", "infer_ms_per_img"]].round(4).to_dict(orient="index"))
json.dump(summary, open(MET / "summary.json", "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
print("\nSaved figures:", sorted(p.name for p in FIG.glob("*.png")))
print("Saved models:", sorted(p.name for p in MOD.glob("*")))
""")

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "Malimg_CNN_Classification.ipynb"
out.parent.mkdir(parents=True, exist_ok=True); nbf.write(nb, out); print("wrote", out)
