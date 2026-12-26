# Brain Tumor Segmentation — Attention U-Net & Interactive 3D MRI Viewer

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Attention%20U--Net-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![3D Viewer](https://img.shields.io/badge/Visualization-VTK%20%2B%20PyVista%20%2B%20Streamlit-FF4B4B)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)


End-to-end **MRI Brain Tumor Segmentation** system combining **CLAHE contrast enhancement**, an **Attention-Gated U-Net**, and an interactive **3D NIfTI Brain & Tumor Mesh Visualizer** powered by **VTK, PyVista, and Streamlit**.

## Overview
Manual delineation of brain tumors across multi-modal MRI volumes (BraTS 2020) is slow and prone to inter-observer variability. This system automates 4-class tumor segmentation and reconstructs interactive 3D volumetric brain and tumor meshes directly inside a clinical web viewer.

## Key Features
- **Attention-Gated Skip Connections**: Integrates spatial attention gates at every decoder level to suppress irrelevant healthy brain tissue and sharpen tumor boundary localization.
- **CLAHE Intensity Normalization**: Enhances local contrast across MRI slices prior to segmentation.
- **Composite Dice + BCE / Focal Loss**: Combines region-overlap Dice optimization with pixel-wise cross-entropy to handle severe tumor-to-background class imbalance.
- **Interactive 3D NIfTI Mesh Rendering**: Loads `.nii` MRI volumes and generates smoothed 3D isosurface meshes for interactive browser inspection.

## System Pipeline
```mermaid
flowchart LR
  A["BraTS 2020 NIfTI Volumes"] --> B["CLAHE Preprocessing & Slice Extraction"]
  B --> C["Batch Generator"]
  C --> D["Attention U-Net (192x192x3, 4 Classes)"]
  D --> E["Trained Segmentation Model"]
  E --> F["Interactive 3D VTK / PyVista Viewer"]
```

## Model Architecture & Training
- **Architecture**: 5-level Attention U-Net (`64` to `1024` bottleneck filters) with `1x1` softmax output across 4 tumor classes at `192x192x3` input resolution.
- **Training Setup**: `Adam` (`lr = 1e-4`), Dice + Binary Cross-Entropy loss, batch size `5`, `40–80` epochs with `EarlyStopping` (`patience = 20`), tracking `Accuracy`, `IOU Score`, and `F-Score`.

## Results
Qualitative segmentation overlays and UI previews are stored in the repository.

![Segmentation Output](./outputs/segmentation_result.png)

## Project Structure
```
Brain-Tumour-Segmentation/
├── app.py                        # Streamlit + VTK/PyVista 3D NIfTI brain & tumor viewer
├── main.py                       # CLI pipeline orchestrator (preprocessing -> training -> GUI)
├── DoubleAttention1024.py        # Attention U-Net model architecture
├── Attention_Model_Clahe1024.py  # CLAHE training pipeline with Dice+BCE loss
├── DataPreprocessing.py          # BraTS 2020 preprocessing & CLAHE generation
├── PreprocessingOverall.py       # Additional preprocessing helpers
├── image_loader.py               # Batch data generator
├── TestingAttention.py           # Evaluation & slice visualization
├── requirements.txt              # Python dependencies
├── ProjectProposal.pdf           # Project proposal document
└── outputs/segmentation_result.png
```

## Tech Stack
Python · TensorFlow / Keras · `segmentation-models-3D` · `nibabel` · VTK · PyVista · `stpyvista` · OpenCV · Streamlit

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/Brain-Tumour-Segmentation.git
cd Brain-Tumour-Segmentation
pip install -r requirements.txt

# Launch the 3D MRI Segmentation Viewer
streamlit run app.py

# Or run the full training pipeline
python main.py --data-dir /path/to/BraTS2020 --epochs 80 --batch-size 5
```

## Limitations & Security Note
- A `kaggle.json` file is currently committed in the repository; rotate your Kaggle API token and remove it from version control.

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).

## Citation
```bibtex
@misc{rehman2026braintumorsegmentation,
  title={Brain Tumor Segmentation Using Attention U-Net and Interactive 3D MRI Visualization},
  author={Rehman, Hafiz Abdul},
  year={2026},
  howpublished={\url{https://github.com/Abdul-Insighht/Brain-Tumour-Segmentation}}
}
```
