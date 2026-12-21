# Data

The **Malimg** dataset is not stored in this repository (about 1 GB).

* Original paper: Nataraj, L., Karthikeyan, S., Jacob, G., & Manjunath, B. S. (2011). *Malware images: Visualization and automatic classification.* VizSec '11. https://doi.org/10.1145/2016904.2016908
* Mirror used in this project: https://huggingface.co/datasets/yanjunxi/Malimg (`train.zip`, `val.zip`, `test.zip`; the three parts are merged and re-split by the notebook)
* On Kaggle: add any Malimg dataset to the notebook (search "Malimg" in Kaggle Datasets); the notebook finds the family folders under `/kaggle/input` automatically.

The notebook downloads the three zip files into `data/malimg_zip/` and extracts them to `data/malimg_raw/` if no local copy is found.
You can also point it to an existing copy: `export MALIMG_DIR=/path/to/malimg`.

| Property | Value |
|---|---|
| Images | 9,339 greyscale PNG byteplots |
| Classes | 25 malware families (24 after de-duplication, Yuner.A has one unique image) |
| Image type | 8-bit greyscale, width 64–1,024 px (depends on file size), variable height |
| Exact duplicates | 1,320 images (14.1 %) |
