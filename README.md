# Time Series Analysis & Sequence Mining

Python implementations covering sequential pattern mining, statistical ARIMA forecasting, and temporal data classification (SAX-VSM and shapelet-based models). Raw datasets and local outputs are excluded from version control so code can be reviewed cleanly without external data files.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
└── src/
    ├── __init__.py
    ├── sequential_pattern_mining.py
    ├── Arima_forecasting (1).py
    └── Temportal_data_classifaction.py
```

## Modules Overview

### 1. Sequential Pattern Mining (`src/sequential_pattern_mining.py`)
Implements sequence matching utilities and an SPMF runner for discovering frequent sequential patterns:
* **Element & Sequence Matching:** `_element_matches`, `count_item_occurrences`, and `count_sequence_pattern_occurrences` for single items, itemsets, and ordered non-overlapping sequence patterns.
* **Support Calculations:** `horizontal_support` (per-sequence occurrence counts) and `vertical_support` (sequence-level support counts).
* **SPMF Execution:** `run_spmf_pattern_mining` wraps `spmf.Spmf` (defaulting to `SPADE` and a configurable `min_support`) and returns results as a `pandas.DataFrame`.

### 2. ARIMA Time Series Forecasting (`src/Arima_forecasting (1).py`)
Implements stationarity diagnostics, candidate model selection, and holdout forecasting on univariate series loaded from Excel:
* **Train/Test Split & Stationarity:** `load_series` splits the final `horizon` observations as a holdout set; `adf_summary` runs the Augmented Dickey-Fuller test on training and differenced series.
* **Diagnostics & Model Selection:** Plots ACF and PACF on the first difference and compares candidate `ARIMA(p, d, q)` specifications via AIC and BIC.
* **Forecasting:** Computes both a multi-step static forecast and a rolling one-step-ahead forecast on the holdout window, reporting rolling Mean Absolute Error (MAE).

### 3. Temporal Data Classification (`src/Temportal_data_classifaction.py`)
Combines discretization for sequential mining with two time-series classification pipelines (`SAXVSM` and `ShapeletModel`):
* **Discretization & SPMF Export:** `prepare_discretized_spmf_inputs` and `write_spmf_sequences` discretize `eventA`, `eventB`, and `eventC` into Equal Width (`pd.cut`) and Equal Frequency (`pd.qcut`) bins (3 and 5 bins) and format `(Sid, Eid)` sequences with `-1` and `-2` delimiters.
* **UCR Dataset Loading & Imputation:** `load_and_clean_ucr_split` loads tab-separated train/test splits and imputes any missing values using training column means.
* **SAX-VSM Experiments:** `run_saxvsm_experiments` evaluates `SAXVSM` across `strategy`, `n_bins`, `word_size`, and `window_size`, plots mean accuracy trends and parameter interactions, visualizes top class TF-IDF weights (`plot_top_tfidf_by_class`), and plots test-record cosine similarities against class TF-IDF vectors (`plot_test_cosine_similarity`).
* **Shapelet Classification & Alignment:** `run_shapelet_experiments` compares raw vs. mean-variance normalized series across shapelet lengths and counts using `tslearn.shapelets.ShapeletModel`, plots learned shapelets (`plot_learned_shapelets`), and aligns a test series to its closest shapelet match (`plot_shapelet_alignment`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** `spmf.Spmf` requires a local SPMF JAR directory (`spmf_bin_dir`) when calling `run_spmf_pattern_mining`. Local `.xlsx`, `.csv`, `.tsv`, and `.txt` data/output files are ignored via `.gitignore`.
