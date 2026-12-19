# NeuroXAI

**Explainable brain MRI classification** · B.Tech Project I · NSUT · Group 155

NeuroXAI is a Streamlit research app that uses a fine-tuned ResNet50 to classify a single brain MRI slice as **glioma, meningioma, no tumor, or pituitary tumor**. It shows class scores and lets you compare Grad-CAM, LIME and SHAP on the same image and target class.

[Results](#results) · [Run locally](#run-locally) · [Reproduce the evaluation](#reproduce-the-evaluation) · [Project files](#project-files)

## Results

| V6 held-out test metric | Result |
| --- | ---: |
| Accuracy | **89.99%** |
| Macro F1 | **89.77%** |
| Correct predictions | **1,421 / 1,579** |

The classification benchmark uses the Brain Tumor MRI Dataset. After exact deduplication, the project retained 6,878 images: 4,504 training, 795 validation and 1,579 test. A checkpoint replay checked the hashes of all 1,579 test images and reproduced every archived predicted class. See the [per-class results](research/classification_report.csv), [saved predictions](research/test_predictions.csv) and [replay record](research/checkpoint_verification.json). The [provenance notes](research/PROVENANCE.md) distinguish V6 from a separate run in the notebook.

![V6 confusion matrix for glioma, meningioma, no tumor and pituitary tumor](research/confusion_matrix.png)

### Explanation comparison

The experiment used 100 test images, with 25 per class, and compared region rankings with random ordering. Lower deletion AUC and higher insertion AUC indicate that the ranking better tracks the model's score under the chosen replacement baseline.

| Method | Black deletion ↓ | Black insertion ↑ | Blur deletion ↓ | Blur insertion ↑ |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.4689 | 0.4720 | 0.5773 | 0.5730 |
| Grad-CAM | 0.3894 | 0.6598 | 0.4425 | 0.7262 |
| LIME | 0.3435 | 0.7147 | 0.4359 | 0.7399 |
| SHAP | 0.3563 | 0.6362 | 0.4578 | 0.7195 |

All three methods outperformed random ordering under both baselines in this experiment. Under blur, adjusted pairwise comparisons among the explainers were inconclusive. See the [black baseline data](research/all_xai_results.csv), [blur baseline data](research/blurred_faithfulness.csv) and [adjusted blur comparisons](research/blurred_statistical_comparison.csv).

## Run locally

From the repository folder, use Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open **http://localhost:8501**. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

- **Performance dashboard** works with the included historical results, even without the trained model.
- **Analyze MRI** requires the verified `phase2_best.keras` checkpoint. Obtain it from Group 155 and place it at `models/phase2_best.keras`. The checkpoint is about 208 MiB and is stored separately from Git. You can also set `NEUROXAI_MODEL` to an absolute path. Compare its SHA-256 with the [recorded fingerprint](research/checkpoint_verification.json).
- Upload a de-identified PNG or JPEG, review the four softmax scores, then select a target and generate explanations. LIME and SHAP can take several minutes on a CPU. Download an HTML report or a ZIP containing the prediction, overlays and attribution data.

The app shows **Missing trained model** when the checkpoint is absent and disables live predictions.

## How the model works

The app decodes an RGB image, resizes it to **224 × 224** with TensorFlow bilinear interpolation, and applies Keras ResNet50 preprocessing to float32 pixels in the 0–255 range. ResNet50 features feed a global average pooling layer, a 128-unit ReLU layer, dropout and a four-unit softmax classifier. The output order is `glioma`, `meningioma`, `notumor`, `pituitary`.

| Method | What the app computes |
| --- | --- |
| Grad-CAM | Positive attribution from gradients of the selected class logit at `conv5_block3_out` |
| LIME | A local surrogate over a fixed 7 × 7 image grid, with 1,000 perturbations and a reported surrogate R² |
| SHAP | Permutation attribution on the same grid, with 990 evaluations and a black-image reference |

The loader expects a complete functional Keras model with input shape `(None, 224, 224, 3)`, the four-class softmax output above, and a connected Grad-CAM layer. See the [loader and preprocessing](neuroxai/core.py) and [explainers](neuroxai/explain.py).

## Reproduce the evaluation

```bash
python -m pytest -q
python scripts/verify_checkpoint.py --dataset /path/to/dataset
```

The tests check preprocessing, predictions, explainers, report generation and UI behavior. Set `NEUROXAI_TEST_IMAGE` to an approved sample path to enable the optional real-image integration test. The replay command needs the checkpoint and the original test images, with the dataset root containing the `Testing/` directory. It checks image hashes before comparing predictions with the V6 archive. The [dataset is available on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

## Project files

| File or folder | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit upload, analysis and metrics dashboard |
| [neuroxai/](neuroxai/) | Model integration, explanation methods, metrics and reports |
| [research/](research/) | Evaluation data, figures, extracted notebook code and provenance |
| [scripts/](scripts/) | Checkpoint replay and real-image smoke test |
| [tests/](tests/) | Automated checks |
| [requirements-lock.txt](requirements-lock.txt) | Package versions from the recorded development environment |

## Limitations

This is an academic prototype for 2D slices. Its scores are uncalibrated, and its attribution maps show sensitivity of the model's scores. The study did not establish anatomical localization, patient-level independence of the split, or performance on external clinical data. Use it for research and education only.

## Contributors

Amit Singh, Sachin and Priyanshu · Department of Computer Science and Engineering, NSUT
