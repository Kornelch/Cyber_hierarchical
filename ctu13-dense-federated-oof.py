import os
import glob
import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score
from sklearn.impute import SimpleImputer


# =====================================================
# CONFIGURATION - DENSE NN (CTU-13)
# =====================================================

BASE_DIR = "/content/drive/MyDrive/2026 Feder/CTU13_Archive"
RESULTS_DIR = "/content/drive/MyDrive/2026 Feder/exp_ctu13_dense"
os.makedirs(RESULTS_DIR, exist_ok=True)

LABEL_COL = "Label"
NODE_COL = "scenario_id"
RANDOM_STATE = 42
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 3

DENSE_CONFIG = {
    "hidden_units": [512, 256, 128],
    "dropout": 0.3,
    "learning_rate": 0.001,
    "batch_size": 256,
    "epochs": 20,
}

LOCAL_CONFIG = {
    "hidden_units": [128, 64],
    "dropout": 0.2,
    "learning_rate": 0.001,
    "batch_size": 512,
    "epochs": 5,
}


def build_dense_model(input_dim, n_classes, config):
    inputs = keras.Input(shape=(input_dim,))
    x = inputs

    for units in config["hidden_units"]:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(config["dropout"])(x)

    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=config["learning_rate"]
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_data(base_dir):
    files = sorted(glob.glob(os.path.join(base_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No Parquet files found in: {base_dir}")

    df = pd.concat(
        [pd.read_parquet(path) for path in files],
        ignore_index=True,
    )

    required = [LABEL_COL, NODE_COL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df.dropna(subset=[LABEL_COL]).reset_index(drop=True)


def run_ctu13_dense_experiment():
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    df = load_data(BASE_DIR)

    excluded = {NODE_COL, "file_id", "local_id", "index"}
    feature_cols = [
        column
        for column in df.select_dtypes(include=[np.number]).columns
        if column not in excluded
    ]
    if not feature_cols:
        raise ValueError("No numeric feature columns were found.")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = LabelEncoder().fit_transform(df[LABEL_COL].astype(str))
    nodes = df[NODE_COL].to_numpy()
    unique_nodes = np.unique(nodes)
    n_classes = len(np.unique(y))

    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    results = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        print(f"Outer fold {fold_idx}/{N_OUTER_SPLITS}")

        # Centralized baseline: preprocessing is fitted on the training fold only.
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        X_train = scaler.fit_transform(imputer.fit_transform(X[train_idx]))
        X_test = scaler.transform(imputer.transform(X[test_idx]))

        central_model = build_dense_model(
            X_train.shape[1], n_classes, DENSE_CONFIG
        )
        central_model.fit(
            X_train,
            y[train_idx],
            epochs=DENSE_CONFIG["epochs"],
            batch_size=DENSE_CONFIG["batch_size"],
            verbose=0,
        )

        central_pred = np.argmax(
            central_model.predict(X_test, verbose=0), axis=1
        )
        results.append({
            "fold": fold_idx,
            "approach": "central_dense",
            "f1_weighted": f1_score(
                y[test_idx], central_pred, average="weighted", zero_division=0
            ),
        })

        # Generate out-of-fold local-model predictions for the meta-model.
        Z_train = np.zeros(
            (len(train_idx), len(unique_nodes) * n_classes),
            dtype=np.float32,
        )
        inner_cv = StratifiedKFold(
            n_splits=N_INNER_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE + fold_idx,
        )

        for inner_train_pos, inner_val_pos in inner_cv.split(
            X[train_idx], y[train_idx]
        ):
            inner_train_idx = train_idx[inner_train_pos]
            inner_val_idx = train_idx[inner_val_pos]

            for node_idx, node_id in enumerate(unique_nodes):
                node_mask = nodes[inner_train_idx] == node_id
                local_train_idx = inner_train_idx[node_mask]

                if len(local_train_idx) == 0:
                    continue

                local_imputer = SimpleImputer(strategy="median")
                local_scaler = StandardScaler()

                X_local = local_scaler.fit_transform(
                    local_imputer.fit_transform(X[local_train_idx])
                )

                local_model = build_dense_model(
                    X_local.shape[1], n_classes, LOCAL_CONFIG
                )
                local_model.fit(
                    X_local,
                    y[local_train_idx],
                    epochs=LOCAL_CONFIG["epochs"],
                    batch_size=LOCAL_CONFIG["batch_size"],
                    verbose=0,
                )

                X_val = local_scaler.transform(
                    local_imputer.transform(X[inner_val_idx])
                )
                probabilities = local_model.predict(X_val, verbose=0)

                start = node_idx * n_classes
                end = start + n_classes
                Z_train[inner_val_pos, start:end] = probabilities

        # Train the meta-classifier using only OOF features from the outer
        # training fold.
        meta_imputer = SimpleImputer(strategy="constant", fill_value=0)
        meta_scaler = StandardScaler()
        Z_train_scaled = meta_scaler.fit_transform(
            meta_imputer.fit_transform(Z_train)
        )

        meta_model = build_dense_model(
            Z_train_scaled.shape[1], n_classes, DENSE_CONFIG
        )
        meta_model.fit(
            Z_train_scaled,
            y[train_idx],
            epochs=DENSE_CONFIG["epochs"],
            batch_size=DENSE_CONFIG["batch_size"],
            verbose=0,
        )

        # Fit final local models on the outer training fold and predict the
        # untouched outer test fold.
        Z_test = np.zeros(
            (len(test_idx), len(unique_nodes) * n_classes),
            dtype=np.float32,
        )

        for node_idx, node_id in enumerate(unique_nodes):
            node_mask = nodes[train_idx] == node_id
            local_train_idx = train_idx[node_mask]

            if len(local_train_idx) == 0:
                continue

            local_imputer = SimpleImputer(strategy="median")
            local_scaler = StandardScaler()

            X_local = local_scaler.fit_transform(
                local_imputer.fit_transform(X[local_train_idx])
            )

            local_model = build_dense_model(
                X_local.shape[1], n_classes, LOCAL_CONFIG
            )
            local_model.fit(
                X_local,
                y[local_train_idx],
                epochs=LOCAL_CONFIG["epochs"],
                batch_size=LOCAL_CONFIG["batch_size"],
                verbose=0,
            )

            X_outer_test = local_scaler.transform(
                local_imputer.transform(X[test_idx])
            )
            probabilities = local_model.predict(X_outer_test, verbose=0)

            start = node_idx * n_classes
            end = start + n_classes
            Z_test[:, start:end] = probabilities

        Z_test_scaled = meta_scaler.transform(meta_imputer.transform(Z_test))
        federated_pred = np.argmax(
            meta_model.predict(Z_test_scaled, verbose=0), axis=1
        )

        results.append({
            "fold": fold_idx,
            "approach": "federated_dense",
            "f1_weighted": f1_score(
                y[test_idx],
                federated_pred,
                average="weighted",
                zero_division=0,
            ),
        })

    output_path = os.path.join(RESULTS_DIR, "results_dense.csv")
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Experiment finished. Results saved to: {output_path}")


if __name__ == "__main__":
    run_ctu13_dense_experiment()
