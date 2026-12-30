# Time Series Analysis & Sequence Mining

Python implementations covering sequential pattern mining, statistical ARIMA forecasting, and temporal data classification (SAX-VSM and shapelet-based models). Raw datasets and local outputs are excluded from version control so code can be reviewed cleanly without external data files.

## Results

### Forecasting monthly homicides in the US

The model was trained on 1999-2019 and tested on the 12 months of 2020. The series became stationary after one difference (ADF p-value fell from 0.21 to below 0.001), and `ARIMA(2,1,1)` had the lowest AIC of the candidates.

![Actual homicides in 2020 against the static and rolling forecasts](images/arima_forecast.png)

| Forecast | RMSE | MAE |
|---|---|---|
| Static, 12 months ahead | 550.9 | 480.2 |
| Rolling, one month ahead | **317.7** | **275.1** |

Refitting the model every month lowered the RMSE by 42%. Both forecasts stay below the sharp rise of 2020, which the training years did not contain.

### Sequential patterns after discretization

Number of patterns that SPADE found in 100 sequences, by discretization method and minimum support:

| Discretization | 90% | 70% | 40% | 20% |
|---|---|---|---|---|
| Equal width, 3 bins | 16 | 73 | 491 | 2,796 |
| Equal width, 5 bins | 3 | 9 | 75 | 497 |
| Equal frequency, 3 bins | 2 | 9 | 113 | 1,024 |
| Equal frequency, 5 bins | 0 | 6 | 15 | 256 |

Equal width finds more patterns because most values fall in the middle bins, so the same symbols repeat. More bins split the values further and leave fewer frequent patterns.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
└── src/
    ├── __init__.py
    ├── sequential_pattern_mining.py
    ├── arima_forecasting.py
    └── temporal_data_classification.py
```

## Modules Overview

### 1. Sequential Pattern Mining (`src/sequential_pattern_mining.py`)
Implements sequence matching utilities and an SPMF runner for discovering frequent sequential patterns:
* **Element & Sequence Matching:** `_element_matches`, `count_item_occurrences`, and `count_sequence_pattern_occurrences` for single items, itemsets, and ordered non-overlapping sequence patterns.
* **Support Calculations:** `horizontal_support` (per-sequence occurrence counts) and `vertical_support` (sequence-level support counts).
* **SPMF Execution:** `run_spmf_pattern_mining` wraps `spmf.Spmf` (defaulting to `SPADE` and a configurable `min_support`) and returns results as a `pandas.DataFrame`.

### 2. ARIMA Time Series Forecasting (`src/arima_forecasting.py`)
Implements stationarity diagnostics, candidate model selection, and holdout forecasting on univariate series loaded from Excel:
* **Train/Test Split & Stationarity:** `load_series` splits the final `horizon` observations as a holdout set; `adf_summary` runs the Augmented Dickey-Fuller test on training and differenced series.
* **Diagnostics & Model Selection:** Plots ACF and PACF on the first difference and compares candidate `ARIMA(p, d, q)` specifications via AIC and BIC.
* **Forecasting:** Computes both a multi-step static forecast and a rolling one-step-ahead forecast on the holdout window, reporting rolling Mean Absolute Error (MAE).

### 3. Temporal Data Classification (`src/temporal_data_classification.py`)
Combines discretization for sequential mining with two time-series classification pipelines (`SAXVSM` and `LearningShapelets`):
* **Discretization & SPMF Export:** `prepare_discretized_spmf_inputs` and `write_spmf_sequences` discretize `eventA`, `eventB`, and `eventC` into Equal Width (`pd.cut`) and Equal Frequency (`pd.qcut`) bins (3 and 5 bins) and format `(Sid, Eid)` sequences with `-1` and `-2` delimiters.
* **UCR Dataset Loading & Imputation:** `load_and_clean_ucr_split` loads tab-separated train/test splits and imputes any missing values using training column means.
* **SAX-VSM Experiments:** `run_saxvsm_experiments` evaluates `SAXVSM` across `strategy`, `n_bins`, `word_size`, and `window_size`, plots mean accuracy trends and parameter interactions, visualizes top class TF-IDF weights (`plot_top_tfidf_by_class`), and plots test-record cosine similarities against class TF-IDF vectors (`plot_test_cosine_similarity`).
* **Shapelet Classification & Alignment:** `run_shapelet_experiments` compares raw vs. mean-variance normalized series across shapelet lengths and counts using `tslearn.shapelets.LearningShapelets`, plots learned shapelets (`plot_learned_shapelets`), and aligns a test series to its closest shapelet match (`plot_shapelet_alignment`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** `spmf.Spmf` requires a local SPMF JAR directory (`spmf_bin_dir`) when calling `run_spmf_pattern_mining`. Local `.xlsx`, `.csv`, `.tsv`, and `.txt` data/output files are ignored via `.gitignore`.
