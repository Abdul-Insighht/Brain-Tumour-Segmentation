# Brain Tumor Segmentation (Attention U-Net + Interactive 3D MRI Viewer)

End-to-end **MRI Brain Tumor Segmentation** pipeline featuring CLAHE preprocessing, an **Attention U-Net** segmentation model (`DoubleAttention1024.py`, `Attention_Model_Clahe1024.py`), CLI orchestration (`main.py`), and an interactive **3D NIfTI Brain & Tumor Mesh Visualizer** built with **Streamlit, VTK, and PyVista** (`app.py`).

## Overview
Manual delineation of brain tumors from multi-modal MRI scans (BraTS 2020) is time-consuming and prone to inter-observer variability. This project automates 4-class tumor segmentation and renders interactive 3D volumetric brain/tumor meshes directly in a Streamlit web UI.

## Key Features
- **Attention-Gated U-Net (`DoubleAttention1024.py`)**: Incorporates spatial attention gates on every decoder skip connection to suppress irrelevant background brain tissue and emphasize tumor boundaries.
- **CLAHE Contrast Enhancement (`DataPreprocessing.py`, `PreprocessingOverall.py`)**: Normalizes MRI slice intensity distributions prior to training and inference.
- **Composite Segmentation Loss (`Attention_Model_Clahe1024.py`, `TestingAttention.py`)**: Supports custom `dice_bce_loss` (`DiceLoss` + `BinaryCrossentropy`) as well as `segmentation_models_3D` `DiceLoss` + `CategoricalFocalLoss`.
- **Interactive 3D Clinical Viewer (`app.py`)**: Loads `.nii` MRI volumes via `nibabel`, constructs smoothed 3D isosurface meshes via `VTK` & `PyVista`, and embeds them in Streamlit (`stpyvista`).

## Pipeline Architecture
```mermaid
flowchart LR
  A["BraTS 2020 NIfTI Volumes"] --> B["DataPreprocessing.py (CLAHE + Slice Extraction)"]
  B --> C["image_loader.py (Batch Generator, batch=5)"]
  C --> D["DoubleAttention1024.py (Attention U-Net, 192x192x3 -> 4 classes)"]
  D --> E["best_model1.h5 / my_model.keras"]
  E --> F["app.py (Streamlit + VTK + PyVista 3D Mesh Viewer)"]
```

## Model & Training Configuration (`Attention_Model_Clahe1024.py` / `main.py`)
- **Input Shape**: `(192, 192, 3)` · **Output Classes**: `4` (`softmax`) · **Base Filters**: `64` (up to `1024` at bottleneck)
- **Optimizer**: `Adam(learning_rate=1e-4)`
- **Loss**: `dice_bce_loss` (Dice + Binary Cross-Entropy)
- **Metrics Tracked**: `accuracy`, `IOUScore(threshold=0.5)`, `FScore`
- **Training**: `batch_size=5`, `epochs=40` (`Attention_Model_Clahe1024.py`) / configurable via `main.py --epochs 80`, `EarlyStopping(patience=20)`

## Results & Visual Outputs
Sample segmentation output and UI screenshots are included in [`./outputs/segmentation_result.png`](./outputs/segmentation_result.png) and [`./Screenshot.png`](./Screenshot.png). Quantitative training logs (`training_log1.csv`) are not committed in this repository.

![Segmentation Output](./outputs/segmentation_result.png)

## Project Structure
```
Brain-Tumour-Segmentation/
├── app.py                        # Streamlit + VTK/PyVista 3D NIfTI brain & tumor viewer
├── main.py                       # CLI pipeline runner (preprocessing -> training -> GUI)
├── DoubleAttention1024.py        # Attention U-Net model definition (attention_gate + attention_unet)
├── Attention_Model_Clahe1024.py  # CLAHE training script with Dice+BCE loss & CSVLogger
├── DataPreprocessing.py          # BraTS 2020 preprocessing & CLAHE generation
├── PreprocessingOverall.py       # Additional preprocessing utilities
├── image_loader.py               # Keras batch generator for .npy image/mask pairs
├── TestingAttention.py           # Model evaluation & slice visualization
├── requirements.txt              # Python dependencies
├── ProjectProposal.pdf           # Project proposal document
└── outputs/segmentation_result.png
```

## Tech Stack
Python · TensorFlow / Keras · `segmentation-models-3D` · `nibabel` · `VTK` · `PyVista` · `stpyvista` · OpenCV · Streamlit · Scikit-learn

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/Brain-Tumour-Segmentation.git
cd Brain-Tumour-Segmentation
pip install -r requirements.txt

# Launch the 3D MRI Segmentation & Visualization App
streamlit run app.py

# Or run the full CLI pipeline
python main.py --data-dir /path/to/BraTS2020 --epochs 80 --batch-size 5
```

## Limitations & Security Note
- **Security Warning**: A `kaggle.json` file is currently committed in the repository history; rotate your Kaggle API token and remove `kaggle.json` from tracking if unused.
- Evaluation metrics (`training_log1.csv`) and trained `.h5`/`.keras` weights are not stored in the repository; run `main.py` on BraTS 2020 to reproduce training logs.

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).
