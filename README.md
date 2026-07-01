# LDL-NNA: Label Distribution Learning with Label-Sample Nearest Neighbor Alignment


This repository provides a Python implementation of **LDL-NNA**, a label distribution learning method based on **label-sample nearest neighbor alignment**.

Different from conventional single-label classification, label distribution learning assumes that each sample is associated with a complete label distribution. LDL-NNA learns a projection matrix to align the neighborhood structure of samples and label distributions, so that samples with similar label distributions become close in the learned subspace. The label distribution of an unknown sample is predicted using its nearest neighbors in the projection subspace.


---


## Repository Structure

```text
LDL-NNA/
├── LDLNNA.py              # Core LDL-NNA model implementation
├── ldl_metrics.py         # Label distribution evaluation metrics
├── run_test.py            # Experiment runner
├── M2B/
│   ├── feature.npy        # Example feature matrix
│   └── label.npy          # Example label distribution matrix
└── README.md              # Project documentation
```

---

## Requirements

The code depends on the following Python packages:

```bash
numpy
scipy
scikit-learn
matplotlib
pandas
openpyxl
```

---

## Dataset Format

The input data should be stored as `.npy` files.

| File | Shape | Description |
|---|---|---|
| `feature.npy` | `(n_samples, n_features)` | Feature matrix |
| `label.npy` | `(n_samples, n_labels)` | Label distribution matrix |

Each row of `label.npy` should be a valid label distribution.

---

## Quick Start

The file `run_test.py` provides an end-to-end experiment pipeline, including:

- data loading,
- feature standardization,
- train/test splitting,
- model training,
- prediction,
- metric evaluation,
- Excel result export.

Before running it, make sure the dataset path points to your local data directory.

Example:

```python
base = "./"
feature_path = os.path.join(base, "M2B", "feature.npy")
label_path = os.path.join(base, "M2B", "label.npy")
```

Then run:

```bash
python run_test.py
```

The output Excel file is named as:

```text
experiment_results_<dataset_name>_<timestamp>.xlsx
```

---


## Evaluation Metrics

The file `ldl_metrics.py` implements six commonly used label distribution learning metrics.

| Metric | Type | Direction |
|---|---|---|
| KL Divergence | Divergence | Lower is better |
| Chebyshev | Distance | Lower is better |
| Clark | Distance | Lower is better |
| Canberra | Distance | Lower is better |
| Cosine | Similarity | Higher is better |
| Intersection | Similarity | Higher is better |

Example:

```python
from ldl_metrics import evaluate_all_metrics

metrics = evaluate_all_metrics(y_test, pred)
print(metrics)
```

---

## Main Hyperparameters

| Hyperparameter | Description  
|---|--- 
| `n_neighbors` | Number of nearest neighbors  
| `C` | Regularization parameter  
| `n_components` | Projection dimension  


---


## Citation

If you use this code in your research, please cite:

```bibtex
@article{LDLNNA,
  title   = {Label Distribution Learning with Label-Sample Nearest Neighbor Alignment},
  author  = {Author Name},
  journal = {Under Review},
  year    = {2026}
}
```


