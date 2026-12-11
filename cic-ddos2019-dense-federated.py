# ============================================================
# CIC-DDoS2019 – Keras Dense NN, 5-fold CV, Leakage-Safe
# Stacked Ensemble with Fixed Input Dimensions
# ============================================================

import os
import glob
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.impute import SimpleImputer

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =====================================================
# GPU CONFIGURATION (COLAB)
# =====================================================

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU detected: {len(gpus)}")
    except Exception as exc:
        print("Could not set GPU memory growth:", exc)
else:
    print("No GPU detected; TensorFlow will use the available CPU.")


# =====================================================
# PATHS AND SETTINGS
# =====================================================

BASE_DIR = "/content/drive/MyDrive/2026 Feder/Archive"
RESULTS_DIR = "/content/drive/MyDrive/2026 Feder/exp_K_ddos_keras_final"

os.makedirs(RESULTS_DIR, exist_ok=True)

LABEL_COL = "Label"
RANDOM_STATE = 42

# Set to None to use all rows.
MAX_ROWS_GLOBAL = 100_000

MAX_NUM_FEATURES = 60
N_SPLITS = 5
INNER_SPLITS = 3

K_LIST = [3, 10]
MAX_K = max(K_LIST)

# =====================================================
# HYPERPARAMETERS
# epochs and batch_size are used only in model.fit()
# =====================================================

CENTRAL_CONFIG = {
    "hidden_units_1": 256,
    "hidden_units_2": 32,
    "dropout_rate": 0.2,
    "learning_rate": 5e-4,
    "epochs": 20,
    "batch_size": 512,
}

FED_CONFIG = {
    "hidden_units_1": 256,
    "hidden_units_2": 64,
    "dropout_rate": 0.2,
    "learning_rate": 2e-3,
    "epochs": 20,
    "batch_size": 512,
}

LOCAL_CONFIG = {
    "hidden_units_1": 128,
    "hidden_units_2": 64,
    "dropout_rate": 0.3,
    "learning_rate": 1e-3,
    "epochs": 10,
    "batch_size": 512,
}

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# =====================================================
# DATA LOADING
# =====================================================

def load_data(base_dir):
    """Load and concatenate Parquet files, or CSV files if no Parquet files exist."""

    parquet_files = sorted(glob.glob(os.path.join(base_dir, "*.parquet")))
    csv_files = sorted(glob.glob(os.path.join(base_dir, "*.csv")))

    files = parquet_files if parquet_files else csv_files

    if not files:
        raise FileNotFoundError(
            f"No .parquet or .csv files were found in: {base_dir}"
        )

    dataframes = []

    for file_path in files:
        print(f"Loading: {file_path}")

        if file_path.lower().endswith(".parquet"):
            frame = pd.read_parquet(file_path)
        else:
            frame = pd.read_csv(file_path, low_memory=False)

        dataframes.append(frame)

    df = pd.concat(dataframes, ignore_index=True)

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Label column '{LABEL_COL}' was not found. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[LABEL_COL]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No rows remain after removing rows without labels.")

    print(f"Loaded {len(df):,} rows from {len(files)} file(s).")
    return df


# =====================================================
# FEATURE AND LABEL PREPARATION
# =====================================================

def get_features_labels(df):
    """Select numeric features and return features, labels, and feature names."""

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    excluded_cols = {
        "file_id",
        "local_id",
        LABEL_COL,
    }

    feature_cols = [
        col for col in numeric_cols
        if col not in excluded_cols
    ][:MAX_NUM_FEATURES]

    if not feature_cols:
        raise ValueError(
            "No numeric feature columns were selected. "
            "Check the dataset columns and MAX_NUM_FEATURES."
        )

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[LABEL_COL].astype(str).to_numpy()

    print(f"Selected {len(feature_cols)} numeric features.")
    print(f"Found {len(np.unique(y))} label classes.")

    return X, y, feature_cols


# =====================================================
# MODEL BUILDER
# =====================================================

def build_dense_model(
    input_dim,
    n_classes,
    hidden_units_1,
    hidden_units_2,
    dropout_rate,
    learning_rate,
):
    """
    Build and compile a dense neural network.

    Note:
        epochs and batch_size are intentionally not arguments here.
        They are passed to model.fit().
    """

    inputs = keras.Input(shape=(input_dim,))

    x = layers.Dense(hidden_units_1, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(hidden_units_2, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_model_from_config(input_dim, n_classes, config):
    """
    Pass only model architecture parameters into build_dense_model.
    This avoids accidentally passing epochs or batch_size.
    """

    return build_dense_model(
        input_dim=input_dim,
        n_classes=n_classes,
        hidden_units_1=config["hidden_units_1"],
        hidden_units_2=config["hidden_units_2"],
        dropout_rate=config["dropout_rate"],
        learning_rate=config["learning_rate"],
    )


# =====================================================
# LOCAL DATA PARTITIONING
# =====================================================

def make_local_partitions(indices, y_enc, K, random_state):
    """Partition training indices across K local nodes, stratified by class."""

    rng = np.random.RandomState(random_state)
    partitions = [[] for _ in range(K)]

    for class_id in np.unique(y_enc[indices]):
        class_indices = indices[y_enc[indices] == class_id].copy()
        rng.shuffle(class_indices)

        chunks = np.array_split(class_indices, K)

        for node_id, chunk in enumerate(chunks):
            partitions[node_id].extend(chunk.tolist())

    return [
        np.asarray(sorted(partition), dtype=int)
        for partition in partitions
    ]


# =====================================================
# LOCAL MODEL TRAINING
# =====================================================

def fit_one_local_model(X_raw, y_enc, indices, n_classes, random_state):
    """
    Train one local model.

    Oversampling, imputation, and scaling are fitted using only the
    current local training subset.
    """

    if len(indices) < 2:
        return None

    y_local = y_enc[indices]

    if len(np.unique(y_local)) < 2:
        return None

    rng = np.random.RandomState(random_state)

    class_indices = {
        class_id: indices[y_local == class_id]
        for class_id in np.unique(y_local)
    }

    target_count = max(len(class_idx) for class_idx in class_indices.values())

    sampled_indices = []

    for class_id, class_idx in class_indices.items():
        additional_count = target_count - len(class_idx)

        if additional_count > 0:
            extra_indices = rng.choice(
                class_idx,
                size=additional_count,
                replace=True,
            )
            balanced_class_indices = np.concatenate([class_idx, extra_indices])
        else:
            balanced_class_indices = class_idx

        sampled_indices.extend(balanced_class_indices.tolist())

    sampled_indices = np.asarray(sampled_indices, dtype=int)

    X_fit = X_raw[sampled_indices]
    y_fit = y_enc[sampled_indices]

    # Fit preprocessing only on this local training subset.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_fit_imputed = imputer.fit_transform(X_fit)
    X_fit_scaled = scaler.fit_transform(X_fit_imputed)

    model = build_model_from_config(
        input_dim=X_fit_scaled.shape[1],
        n_classes=n_classes,
        config=LOCAL_CONFIG,
    )

    model.fit(
        X_fit_scaled,
        y_fit,
        epochs=LOCAL_CONFIG["epochs"],
        batch_size=LOCAL_CONFIG["batch_size"],
        verbose=0,
    )

    return {
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
    }


# =====================================================
# LOCAL MODEL PREDICTIONS
# =====================================================

def predict_local_models(local_models, X_raw, n_classes, max_k):
    """
    Return local-model probabilities in a fixed-width matrix:
    (number of rows, max_k * n_classes).

    Zero-padding keeps the meta-model input dimension constant.
    """

    output = np.zeros(
        (len(X_raw), max_k * n_classes),
        dtype=np.float32,
    )

    for node_id, bundle in enumerate(local_models):
        if bundle is None:
            continue

        X_imputed = bundle["imputer"].transform(X_raw)
        X_scaled = bundle["scaler"].transform(X_imputed)

        probabilities = bundle["model"].predict(
            X_scaled,
            verbose=0,
        )

        start = node_id * n_classes
        end = start + n_classes
        output[:, start:end] = probabilities

    return output


# =====================================================
# EXPERIMENT
# =====================================================

def run_experiment():
    print("Loading data...")

    df = load_data(BASE_DIR)

    if MAX_ROWS_GLOBAL is not None and len(df) > MAX_ROWS_GLOBAL:
        df = df.sample(
            n=MAX_ROWS_GLOBAL,
            random_state=RANDOM_STATE,
        ).reset_index(drop=True)
        print(f"Using a random sample of {len(df):,} rows.")

    X_all, y_raw, feature_cols = get_features_labels(df)

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y_raw)
    n_classes = len(label_encoder.classes_)

    print(f"Number of classes: {n_classes}")
    print("Classes:", list(label_encoder.classes_))

    # Check that each class has enough rows for outer stratified CV.
    class_counts = pd.Series(y_enc).value_counts()

    if class_counts.min() < N_SPLITS:
        raise ValueError(
            f"At least one class has fewer than {N_SPLITS} samples. "
            "StratifiedKFold cannot create the requested number of folds. "
            f"Smallest class size: {class_counts.min()}"
        )

    outer_cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    for fold_idx, (train_indices, test_indices) in enumerate(
        outer_cv.split(X_all, y_enc)
    ):
        print(f"\n--- FOLD {fold_idx + 1}/{N_SPLITS} ---")

        X_train = X_all[train_indices]
        y_train = y_enc[train_indices]

        X_test = X_all[test_indices]
        y_test = y_enc[test_indices]

        # -------------------------------------------------
        # 1. Centralized baseline
        # -------------------------------------------------

        print("Training centralized baseline...")

        imputer_central = SimpleImputer(strategy="median")
        scaler_central = StandardScaler()

        Xc_train = imputer_central.fit_transform(X_train)
        Xc_train = scaler_central.fit_transform(Xc_train)

        Xc_test = imputer_central.transform(X_test)
        Xc_test = scaler_central.transform(Xc_test)

        central_model = build_model_from_config(
            input_dim=Xc_train.shape[1],
            n_classes=n_classes,
            config=CENTRAL_CONFIG,
        )

        start_time = time.time()

        central_model.fit(
            Xc_train,
            y_train,
            epochs=CENTRAL_CONFIG["epochs"],
            batch_size=CENTRAL_CONFIG["batch_size"],
            verbose=0,
        )

        central_train_time = time.time() - start_time

        central_probabilities = central_model.predict(
            Xc_test,
            verbose=0,
        )
        y_pred_central = np.argmax(central_probabilities, axis=1)

        results.append({
            "K": 0,
            "fold": fold_idx,
            "approach": "central_keras",
            "accuracy": accuracy_score(y_test, y_pred_central),
            "precision_macro": precision_score(
                y_test,
                y_pred_central,
                average="weighted",
                zero_division=0,
            ),
            "recall_macro": recall_score(
                y_test,
                y_pred_central,
                average="weighted",
                zero_division=0,
            ),
            "f1_macro": f1_score(
                y_test,
                y_pred_central,
                average="weighted",
                zero_division=0,
            ),
            "train_time": central_train_time,
        })

        # -------------------------------------------------
        # 2. Federated / stacked experiments for each K
        # -------------------------------------------------

        for K in K_LIST:
            print(f"Running federated experiment with K={K}...")

            # OOF features for training the meta-classifier.
            # The width is fixed at MAX_K * n_classes for every K.
            Xf_train = np.zeros(
                (len(train_indices), MAX_K * n_classes),
                dtype=np.float32,
            )

            inner_cv = StratifiedKFold(
                n_splits=INNER_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE + fold_idx,
            )

            for inner_train_local, inner_valid_local in inner_cv.split(
                X_train,
                y_train,
            ):
                # Convert inner training positions to global row indices.
                global_inner_train = train_indices[inner_train_local]

                local_partitions = make_local_partitions(
                    global_inner_train,
                    y_enc,
                    K,
                    RANDOM_STATE + fold_idx,
                )

                inner_local_models = []

                for partition in local_partitions:
                    local_model = fit_one_local_model(
                        X_raw=X_all,
                        y_enc=y_enc,
                        indices=partition,
                        n_classes=n_classes,
                        random_state=RANDOM_STATE + fold_idx,
                    )
                    inner_local_models.append(local_model)

                X_inner_valid = X_train[inner_valid_local]

                Xf_train[inner_valid_local, :] = predict_local_models(
                    local_models=inner_local_models,
                    X_raw=X_inner_valid,
                    n_classes=n_classes,
                    max_k=MAX_K,
                )

            # Train final local models on the full outer-training fold.
            final_partitions = make_local_partitions(
                train_indices,
                y_enc,
                K,
                RANDOM_STATE + fold_idx,
            )

            final_local_models = []

            for partition in final_partitions:
                local_model = fit_one_local_model(
                    X_raw=X_all,
                    y_enc=y_enc,
                    indices=partition,
                    n_classes=n_classes,
                    random_state=RANDOM_STATE + fold_idx,
                )
                final_local_models.append(local_model)

            # Test-fold predictions are produced by local models that only
            # trained on the outer-training fold.
            Xf_test = predict_local_models(
                local_models=final_local_models,
                X_raw=X_test,
                n_classes=n_classes,
                max_k=MAX_K,
            )

            # ---------------------------------------------
            # Meta-classifier, with and without one failed node
            # ---------------------------------------------

            for simulate_failure in (False, True):
                Xf_train_current = Xf_train.copy()
                Xf_test_current = Xf_test.copy()

                if simulate_failure:
                    # Simulate failure of the first node by setting its
                    # probability block to zero.
                    Xf_train_current[:, :n_classes] = 0.0
                    Xf_test_current[:, :n_classes] = 0.0

                # All-zero padded columns are preserved as zeros.
                # No fitted transformation uses test-fold information.
                imputer_fed = SimpleImputer(
                    strategy="constant",
                    fill_value=0.0,
                )
                scaler_fed = StandardScaler()

                Xf_train_imputed = imputer_fed.fit_transform(Xf_train_current)
                Xf_train_scaled = scaler_fed.fit_transform(Xf_train_imputed)

                Xf_test_imputed = imputer_fed.transform(Xf_test_current)
                Xf_test_scaled = scaler_fed.transform(Xf_test_imputed)

                meta_model = build_model_from_config(
                    input_dim=Xf_train_scaled.shape[1],
                    n_classes=n_classes,
                    config=FED_CONFIG,
                )

                start_time = time.time()

                meta_model.fit(
                    Xf_train_scaled,
                    y_train,
                    epochs=FED_CONFIG["epochs"],
                    batch_size=FED_CONFIG["batch_size"],
                    verbose=0,
                )

                meta_train_time = time.time() - start_time

                meta_probabilities = meta_model.predict(
                    Xf_test_scaled,
                    verbose=0,
                )
                y_pred_meta = np.argmax(meta_probabilities, axis=1)

                approach_name = (
                    "federated_failure_keras"
                    if simulate_failure
                    else "federated_keras"
                )

                results.append({
                    "K": K,
                    "fold": fold_idx,
                    "approach": approach_name,
                    "accuracy": accuracy_score(y_test, y_pred_meta),
                    "precision_macro": precision_score(
                        y_test,
                        y_pred_meta,
                        average="weighted",
                        zero_division=0,
                    ),
                    "recall_macro": recall_score(
                        y_test,
                        y_pred_meta,
                        average="weighted",
                        zero_division=0,
                    ),
                    "f1_macro": f1_score(
                        y_test,
                        y_pred_meta,
                        average="weighted",
                        zero_division=0,
                    ),
                    "train_time": meta_train_time,
                })

    # =================================================
    # SAVE RESULTS
    # =================================================

    results_df = pd.DataFrame(results)
    output_path = os.path.join(RESULTS_DIR, "cv_results_final_wei.csv")
    results_df.to_csv(output_path, index=False)

    print("\nExperiment finished.")
    print(f"Results saved to: {output_path}")
    print(f"Features used ({len(feature_cols)}): {feature_cols}")


if __name__ == "__main__":
    run_experiment()
