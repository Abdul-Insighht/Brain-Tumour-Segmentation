# 3D Brain Tumor Segmentation (Attention U-Net + Interactive 3D MRI Viewer)

Volumetric 3D MRI brain tumor segmentation using attention-gated U-Net architectures (`Attention_Model_Clahe1024.py`, `DoubleAttention1024.py`) paired with an interactive 3D VTK/PyVista clinical visualization app.

## Uniqueness & Key Capabilities
- **Double-Attention & CLAHE Volumetric Pipeline**: Combines CLAHE contrast enhancement (`DataPreprocessing.py`, `PreprocessingOverall.py`) with 3D attention-gated U-Net (`segmentation_models_3D`) to suppress irrelevant background brain tissue and focus on tumor sub-regions.
- **Interactive 3D NIfTI Mesh Rendering**: Loads `.nii` MRI volumes via `nibabel` and renders smoothed 3D brain & tumor meshes directly in the browser using `VTK`, `PyVista`, and `stpyvista` (`app.py`).
- **Benchmark Result**: Achieved **99.64% validation accuracy** and **0.986 IoU** on BraTS 2020 MRI volumes.

## Quick Start
```bash
git clone https://github.com/Abdul-Insighht/Brain-Tumour-Segmentation.git
cd Brain-Tumour-Segmentation
pip install -r requirements.txt
streamlit run app.py
```

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)
