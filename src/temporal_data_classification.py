"""
Temporal Data Classification: Frequent Patterns, SAX-VSM, and Shapelets.

Expected local files (ignored via .gitignore):
- data/Q1-data.csv
- data/ECG200_TRAIN.tsv
- data/ECG200_TEST.tsv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp

from pyts.classification import SAXVSM
from sklearn.metrics.pairwise import cosine_similarity
from tslearn.shapelets import ShapeletModel, grabocka_params_to_shapelet_size_dict
from tslearn.preprocessing import TimeSeriesScalerMeanVariance

# Compatibility patch for older pyts versions with newer SciPy sparse matrices
if not hasattr(sp.csr_matrix, "A"):
    sp.csr_matrix.A = property(lambda self: self.toarray())


def accuracy_score_pct(y_true, y_pred) -> float:
    """Return classification accuracy as a percentage (0-100)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred) * 100.0)


# ==============================================================================
# PART A: Discretization & SPMF Sequence Formatting
# ==============================================================================
def prepare_discretized_spmf_inputs(csv_path: Path, output_dir: Path) -> dict:
    """
    Discretize eventA, eventB, eventC using Equal Width (pd.cut) and
    Equal Frequency (pd.qcut) with 3 and 5 bins, and export SPMF sequence files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    event_cols = ["eventA", "eventB", "eventC"]

    configs = [
        ("equalwidth_3bins", "equal_width", 3),
        ("equalwidth_5bins", "equal_width", 5),
        ("equalfrequency_3bins", "equal_frequency", 3),
        ("equalfrequency_5bins", "equal_frequency", 5),
    ]

    discretized_dfs = {}
    label_offset = 1

    for name, method, n_bins in configs:
        disc_df = df.copy()
        for col in event_cols:
            labels = list(range(label_offset, label_offset + n_bins))
            if method == "equal_width":
                disc_df[col] = pd.cut(disc_df[col], bins=n_bins, labels=labels)
            else:
                disc_df[col] = pd.qcut(
                    disc_df[col], q=n_bins, labels=labels, duplicates="drop"
                )
            label_offset += n_bins

        discretized_dfs[name] = disc_df
        spmf_path = output_dir / f"{name}_spmf.txt"
        write_spmf_sequences(spmf_path, disc_df, event_cols)

    return discretized_dfs


def write_spmf_sequences(file_path: Path, data: pd.DataFrame, event_cols: list) -> None:
    """Write grouped (Sid, Eid) event sequences in SPMF sequential format."""
    with file_path.open("w", encoding="utf-8") as f:
        for _, sid_group in data.groupby("Sid", sort=True):
            parts = []
            for _, row in sid_group.sort_values("Eid").iterrows():
                items = " ".join(str(val) for val in row[event_cols].tolist())
                parts.append(f"{items} -1")
            f.write(" ".join(parts) + " -2\n")


# ==============================================================================
# PART B (Steps 1-3): Load Univariate Time Series & Preprocess
# ==============================================================================
def load_and_clean_ucr_split(train_path: Path, test_path: Path):
    """Load tab-separated UCR train/test files and impute any missing values."""
    train_df = pd.read_csv(train_path, sep="\t", header=None)
    test_df = pd.read_csv(test_path, sep="\t", header=None)

    y_train = train_df.iloc[:, 0].to_numpy()
    x_train = train_df.iloc[:, 1:].to_numpy(dtype=float)

    y_test = test_df.iloc[:, 0].to_numpy()
    x_test = test_df.iloc[:, 1:].to_numpy(dtype=float)

    print(f"Missing values -> Train: {np.isnan(x_train).sum()}, Test: {np.isnan(x_test).sum()}")

    if np.isnan(x_train).any() or np.isnan(x_test).any():
        col_means = np.nanmean(x_train, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        train_nan_r, train_nan_c = np.where(np.isnan(x_train))
        test_nan_r, test_nan_c = np.where(np.isnan(x_test))
        x_train[train_nan_r, train_nan_c] = col_means[train_nan_c]
        x_test[test_nan_r, test_nan_c] = col_means[test_nan_c]

    return x_train, y_train, x_test, y_test


# ==============================================================================
# PART B (Step 4): SAX-VSM Parameter Analysis & Visualizations
# ==============================================================================
def plot_mean_accuracy_1d(records_df: pd.DataFrame, param_col: str, title: str) -> None:
    """Plot mean test accuracy across all runs grouped by a single parameter."""
    grouped = records_df.groupby(param_col, as_index=False)["accuracy"].mean()
    plt.figure(figsize=(6.5, 4.2))
    plt.plot(grouped[param_col].astype(str), grouped["accuracy"], marker="o")
    plt.scatter(grouped[param_col].astype(str), grouped["accuracy"], s=80)
    plt.xlabel(param_col)
    plt.ylabel("Mean Test Accuracy (%)")
    plt.title(title)
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


def plot_two_param_interaction(
    records_df: pd.DataFrame, x_col: str, hue_col: str, title: str
) -> None:
    """Plot accuracy across x_col with points colored by hue_col."""
    plt.figure(figsize=(7.5, 4.8))
    for hue_val, sub_df in records_df.groupby(hue_col):
        sub_sorted = sub_df.sort_values(x_col)
        plt.scatter(
            sub_sorted[x_col],
            sub_sorted["accuracy"],
            s=90,
            label=f"{hue_col}={hue_val}",
        )
    plt.xlabel(x_col)
    plt.ylabel("Test Accuracy (%)")
    plt.title(title)
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(title=hue_col)
    plt.tight_layout()
    plt.show()


def run_saxvsm_experiments(x_train, y_train, x_test, y_test):
    """Run SAX-VSM experiments, compute mean accuracies, and plot diagnostics."""
    strategies = ["normal", "uniform", "quantile"]
    bin_counts = [2, 4, 6]
    word_sizes = [2, 4, 6]
    window_sizes = [10, 15, 20]

    rows = []
    for strategy in strategies:
        for n_bins in bin_counts:
            for word_size in word_sizes:
                for window_size in window_sizes:
                    clf = SAXVSM(
                        window_size=window_size,
                        word_size=word_size,
                        n_bins=n_bins,
                        strategy=strategy,
                    )
                    clf.fit(x_train, y_train)
                    preds = clf.predict(x_test)
                    acc = accuracy_score_pct(y_test, preds)
                    rows.append(
                        {
                            "strategy": strategy,
                            "n_bins": n_bins,
                            "word_size": word_size,
                            "window_size": window_size,
                            "accuracy": acc,
                        }
                    )

    results_df = pd.DataFrame(rows)

    # 1D mean accuracy plots across all runs sharing each parameter value
    plot_mean_accuracy_1d(results_df, "strategy", "SAXVSM: Mean Accuracy by Strategy")
    plot_mean_accuracy_1d(results_df, "n_bins", "SAXVSM: Mean Accuracy by Number of Bins")
    plot_mean_accuracy_1d(results_df, "word_size", "SAXVSM: Mean Accuracy by Word Size")
    plot_mean_accuracy_1d(
        results_df, "window_size", "SAXVSM: Mean Accuracy by Window Size"
    )

    # 2D interaction plots (fixing other two parameters at best 1D values for clean comparison)
    best_row = results_df.sort_values("accuracy", ascending=False).iloc[0]
    sub_strat_bins = results_df[
        (results_df["word_size"] == best_row["word_size"])
        & (results_df["window_size"] == best_row["window_size"])
    ]
    plot_two_param_interaction(
        sub_strat_bins,
        x_col="n_bins",
        hue_col="strategy",
        title="SAXVSM: Accuracy by Bins & Strategy",
    )

    sub_win_word = results_df[
        (results_df["strategy"] == best_row["strategy"])
        & (results_df["n_bins"] == best_row["n_bins"])
    ]
    plot_two_param_interaction(
        sub_win_word,
        x_col="word_size",
        hue_col="window_size",
        title="SAXVSM: Accuracy by Word Size & Window Size",
    )

    # Best configuration details: TF-IDF per class & test-set cosine similarity
    best_clf = SAXVSM(
        window_size=int(best_row["window_size"]),
        word_size=int(best_row["word_size"]),
        n_bins=int(best_row["n_bins"]),
        strategy=str(best_row["strategy"]),
    )
    best_clf.fit(x_train, y_train)
    print("Best SAX-VSM config:", best_row.to_dict())

    plot_top_tfidf_by_class(best_clf, top_k=10)
    plot_test_cosine_similarity(best_clf, x_test, y_test, n_samples=10)

    return results_df, best_clf


def plot_top_tfidf_by_class(saxvsm_model: SAXVSM, top_k: int = 10) -> None:
    """Plot TF-IDF weights across classes for the top_k highest-weight words."""
    tfidf = saxvsm_model.tfidf_  # shape: (n_classes, n_vocab)
    vocab = np.array(saxvsm_model.vocabulary_)
    classes = saxvsm_model.classes_

    max_scores = np.max(tfidf, axis=0)
    top_idx = np.argsort(max_scores)[::-1][:top_k]
    selected_words = vocab[top_idx]

    x_pos = np.arange(len(selected_words))
    bar_width = 0.8 / len(classes)

    plt.figure(figsize=(11, 4.5))
    for i, cls_label in enumerate(classes):
        offset = (i - (len(classes) - 1) / 2.0) * bar_width
        plt.bar(x_pos + offset, tfidf[i, top_idx], width=bar_width, label=f"Class {cls_label}")

    plt.xticks(x_pos, selected_words, rotation=30, ha="right")
    plt.xlabel("SAX Words")
    plt.ylabel("TF-IDF Score")
    plt.title(f"Top {top_k} SAX Words TF-IDF by Class")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_test_cosine_similarity(
    saxvsm_model: SAXVSM, x_test, y_test, n_samples: int = 10
) -> None:
    """Plot cosine similarity of n_samples test records to each class TF-IDF vector."""
    sample_x = x_test[:n_samples]
    sample_y = y_test[:n_samples]

    # Build term-frequency representation for each test time series using SAX words
    word_size = saxvsm_model.word_size
    window_size = saxvsm_model.window_size
    n_bins = saxvsm_model.n_bins
    strategy = saxvsm_model.strategy

    # Use pyts SAX transformation to extract word histograms per test series
    from pyts.approximation import SymbolicAggregateApproximation

    sax = SymbolicAggregateApproximation(
        n_bins=n_bins, strategy=strategy, alphabet=None
    )
    vocab_to_idx = {word: idx for idx, word in enumerate(saxvsm_model.vocabulary_)}
    tf_test = np.zeros((len(sample_x), len(vocab_to_idx)), dtype=float)

    n_timestamps = sample_x.shape[1]
    n_windows = max(1, n_timestamps - window_size + 1)

    for r_idx, series in enumerate(sample_x):
        windows = np.array(
            [series[w : w + window_size] for w in range(n_windows)]
        )
        # Re-fit per-window or apply SAX word encoding
        sax_win = SymbolicAggregateApproximation(n_bins=n_bins, strategy=strategy)
        # Note: For consistent word length, map PAA segments directly to letters
        from pyts.approximation import PiecewiseAggregateApproximation

        paa = PiecewiseAggregateApproximation(window_size=None, output_size=word_size)
        paa_series = paa.transform(windows)
        # Standardize each window before binning if strategy == 'normal'
        if strategy == "normal":
            mean = paa_series.mean(axis=1, keepdims=True)
            std = paa_series.std(axis=1, keepdims=True)
            std = np.where(std == 0, 1.0, std)
            norm_paa = (paa_series - mean) / std
            from scipy.stats import norm

            edges = norm.ppf(np.linspace(0, 1, n_bins + 1)[1:-1])
            bins = np.digitize(norm_paa, edges)
        else:
            q_edges = np.quantile(paa_series, np.linspace(0, 1, n_bins + 1)[1:-1])
            bins = np.digitize(paa_series, q_edges)

        alphabet = [chr(ord("a") + b) for b in range(n_bins)]
        for row_bins in bins:
            word = "".join(alphabet[min(b, n_bins - 1)] for b in row_bins)
            if word in vocab_to_idx:
                tf_test[r_idx, vocab_to_idx[word]] += 1.0

    sim_matrix = cosine_similarity(tf_test, saxvsm_model.tfidf_)  # (n_samples, n_classes)
    x_pos = np.arange(n_samples)
    width = 0.35

    plt.figure(figsize=(10, 4.5))
    for c_idx, cls_label in enumerate(saxvsm_model.classes_):
        offset = (c_idx - 0.5) * width
        plt.bar(
            x_pos + offset,
            sim_matrix[:, c_idx],
            width=width,
            label=f"Similarity to Class {cls_label}",
        )

    plt.xticks(x_pos, [f"#{i}(y={sample_y[i]})" for i in range(n_samples)])
    plt.xlabel("Test Record Index (True Class)")
    plt.ylabel("Cosine Similarity")
    plt.title(f"Cosine Similarity of {n_samples} Test Records to Class TF-IDF Vectors")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ==============================================================================
# PART B (Step 5): Shapelets Classification & Shapelet Aligning
# ==============================================================================
def run_shapelet_experiments(x_train, y_train, x_test, y_test):
    """Evaluate normalized vs. unnormalized series, shapelet lengths, and counts."""
    x_train_3d = x_train[..., np.newaxis]
    x_test_3d = x_test[..., np.newaxis]

    scaler = TimeSeriesScalerMeanVariance()
    x_train_norm = scaler.fit_transform(x_train_3d)
    x_test_norm = scaler.transform(x_test_3d)

    series_len = x_train.shape[1]
    shapelet_lengths = [
        max(3, int(series_len * r)) for r in (0.1, 0.2, 0.3, 0.4, 0.5)
    ]
    shapelet_counts = [1, 2, 3, 5, 8]

    norm_variants = {
        "unnormalized": (x_train_3d, x_test_3d),
        "normalized": (x_train_norm, x_test_norm),
    }

    records = []
    for norm_name, (tr_x, te_x) in norm_variants.items():
        for n_shp in shapelet_counts:
            for shp_len in shapelet_lengths:
                shapelet_sizes = {shp_len: n_shp}
                model = ShapeletModel(
                    n_shapelets_per_size=shapelet_sizes,
                    max_iter=50,
                    batch_size=32,
                    verbose=0,
                    random_state=42,
                )
                model.fit(tr_x, y_train)
                preds = model.predict(te_x)
                acc = accuracy_score_pct(y_test, preds)
                records.append(
                    {
                        "normalization": norm_name,
                        "n_shapelets": n_shp,
                        "shapelet_length": shp_len,
                        "accuracy": acc,
                    }
                )

    shp_df = pd.DataFrame(records)

    plot_mean_accuracy_1d(
        shp_df, "normalization", "Shapelets: Mean Accuracy (Normalized vs. Raw)"
    )
    plot_mean_accuracy_1d(
        shp_df, "shapelet_length", "Shapelets: Mean Accuracy by Shapelet Length"
    )
    plot_mean_accuracy_1d(
        shp_df, "n_shapelets", "Shapelets: Mean Accuracy by Number of Shapelets"
    )

    best_cfg = shp_df.sort_values("accuracy", ascending=False).iloc[0]
    print("Best Shapelet config:", best_cfg.to_dict())

    tr_best_x, te_best_x = norm_variants[str(best_cfg["normalization"])]
    best_model = ShapeletModel(
        n_shapelets_per_size={
            int(best_cfg["shapelet_length"]): int(best_cfg["n_shapelets"])
        },
        max_iter=100,
        batch_size=32,
        verbose=0,
        random_state=42,
    )
    best_model.fit(tr_best_x, y_train)

    plot_learned_shapelets(best_model)
    plot_shapelet_alignment(best_model, te_best_x, y_test, test_idx=0)

    return shp_df, best_model


def plot_learned_shapelets(model: ShapeletModel) -> None:
    """Plot all learned shapelets from a fitted ShapeletModel."""
    shapelets = model.shapelets_
    plt.figure(figsize=(8, 4.5))
    for idx, shp in enumerate(shapelets):
        plt.plot(shp[:, 0], label=f"Shapelet {idx}")
    plt.xlabel("Time Step (within Shapelet)")
    plt.ylabel("Amplitude")
    plt.title("Learned Shapelets (Best Configuration)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_shapelet_alignment(
    model: ShapeletModel, x_test_3d: np.ndarray, y_test: np.ndarray, test_idx: int = 0
) -> None:
    """Plot a single test time series aligned at its best-matching shapelet position."""
    series = x_test_3d[test_idx, :, 0]
    shapelets = model.shapelets_

    best_shp = None
    best_pos = 0
    best_dist = np.inf

    for shp in shapelets:
        shp_1d = shp[:, 0]
        shp_len = len(shp_1d)
        for start in range(len(series) - shp_len + 1):
            window = series[start : start + shp_len]
            dist = float(np.linalg.norm(window - shp_1d))
            if dist < best_dist:
                best_dist = dist
                best_shp = shp_1d
                best_pos = start

    plt.figure(figsize=(9, 4.5))
    plt.plot(np.arange(len(series)), series, label=f"Test #{test_idx} (class={y_test[test_idx]})")
    plt.plot(
        np.arange(best_pos, best_pos + len(best_shp)),
        best_shp,
        linewidth=2.5,
        label=f"Closest Shapelet (pos={best_pos}, L2={best_dist:.2f})",
    )
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.title("Shapelet Alignment on Test Sample")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    data_dir = Path("data")
    prepare_discretized_spmf_inputs(data_dir / "Q1-data.csv", Path("outputs/spmf"))

    x_tr, y_tr, x_te, y_te = load_and_clean_ucr_split(
        data_dir / "ECG200_TRAIN.tsv", data_dir / "ECG200_TEST.tsv"
    )
    run_saxvsm_experiments(x_tr, y_tr, x_te, y_te)
    run_shapelet_experiments(x_tr, y_tr, x_te, y_te)
