# ============================================================
# CIC-DDoS2019 — MLP, leakage-safe 5-fold CV, OOF meta-features
# Centralized baseline vs. federated stacked model
# ============================================================

import os
import glob
import time
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ============================================================
# ŚCIEŻKI I USTAWIENIA
# ============================================================

BASE_DIR = "/content/drive/MyDrive/2026 Feder/Archive"
RESULTS_DIR = "/content/drive/MyDrive/2026 Feder/exp_MLP_ddos"

LABEL_COL = "Label"
RANDOM_STATE = 42

# None oznacza wykorzystanie wszystkich wierszy.
# Do próbnego uruchomienia można ustawić np. 30_000.
MAX_ROWS_GLOBAL = 100_000

MAX_NUM_FEATURES = 60
N_SPLITS = 5
INNER_SPLITS = 3

K_LIST = [3, 10]
MAX_K = max(K_LIST)

os.makedirs(RESULTS_DIR, exist_ok=True)


# Hiperparametry MLP.
# max_iter to maksymalna liczba iteracji optymalizatora, nie liczba epok Keras.
CENTRAL_CONFIG = {
    "hidden_layer_sizes": (256, 128),
    "activation": "tanh",
    "solver": "adam",
    "alpha": 1e-4,
    "learning_rate_init": 1e-3,
    "batch_size": 512,
    "max_iter": 30,
}

LOCAL_CONFIG = {
    "hidden_layer_sizes": (256, 128),
    "activation": "tanh",
    "solver": "adam",
    "alpha": 1e-4,
    "learning_rate_init": 1e-3,
    "batch_size": 512,
    "max_iter": 30,
}

META_CONFIG = {
    "hidden_layer_sizes": (256, 128),
    "activation": "tanh",
    "solver": "adam",
    "alpha": 1e-4,
    "learning_rate_init": 1e-3,
    "batch_size": 512,
    "max_iter": 30,
}


# ============================================================
# WCZYTYWANIE DANYCH
# ============================================================

def load_data(base_dir):
    """Wczytuje i łączy pliki Parquet albo CSV z katalogu."""

    parquet_files = sorted(glob.glob(os.path.join(base_dir, "*.parquet")))
    csv_files = sorted(glob.glob(os.path.join(base_dir, "*.csv")))

    files = parquet_files if parquet_files else csv_files

    if not files:
        raise FileNotFoundError(
            f"Nie znaleziono plików .parquet ani .csv w: {base_dir}"
        )

    frames = []

    for path in files:
        print(f"Wczytywanie: {path}")

        if path.lower().endswith(".parquet"):
            frame = pd.read_parquet(path)
        else:
            frame = pd.read_csv(path, low_memory=False)

        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Brak kolumny etykiety '{LABEL_COL}'. "
            f"Dostępne kolumny: {list(df.columns)}"
        )

    df = df.dropna(subset=[LABEL_COL]).reset_index(drop=True)

    if df.empty:
        raise ValueError("Po usunięciu wierszy bez etykiety zbiór jest pusty.")

    print(f"Wczytano {len(df):,} wierszy z {len(files)} plików.")
    return df


def prepare_features_and_labels(df):
    """Wybiera numeryczne cechy i zwraca X, y oraz nazwy cech."""

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    excluded_cols = {
        LABEL_COL,
        "file_id",
        "local_id",
    }

    feature_cols = [
        col for col in numeric_cols
        if col not in excluded_cols
    ][:MAX_NUM_FEATURES]

    if not feature_cols:
        raise ValueError(
            "Nie wybrano żadnych cech numerycznych. "
            "Sprawdź kolumny danych i MAX_NUM_FEATURES."
        )

    # Inf i -Inf są traktowane jak brakujące wartości.
    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X = X_df.to_numpy(dtype=np.float32)
    y = df[LABEL_COL].astype(str).to_numpy()

    print(f"Liczba cech: {len(feature_cols)}")
    print(f"Liczba klas: {len(np.unique(y))}")

    return X, y, feature_cols


# ============================================================
# MODELE MLP
# ============================================================

def build_mlp(config, random_state):
    """Tworzy klasyfikator MLP ze scikit-learn."""

    return MLPClassifier(
        hidden_layer_sizes=config["hidden_layer_sizes"],
        activation=config["activation"],
        solver=config["solver"],
        alpha=config["alpha"],
        learning_rate_init=config["learning_rate_init"],
        batch_size=config["batch_size"],
        max_iter=config["max_iter"],
        early_stopping=False,
        random_state=random_state,
    )


# ============================================================
# PODZIAŁ NA SYMULOWANE WĘZŁY
# ============================================================

def make_local_partitions(indices, y_encoded, k, random_state):
    """
    Dzieli indeksy treningowe na k lokalnych węzłów,
    rozdzielając próbki każdej klasy między węzły.
    """

    rng = np.random.RandomState(random_state)
    partitions = [[] for _ in range(k)]

    for class_id in np.unique(y_encoded[indices]):
        class_indices = indices[y_encoded[indices] == class_id].copy()
        rng.shuffle(class_indices)

        for node_id, chunk in enumerate(np.array_split(class_indices, k)):
            partitions[node_id].extend(chunk.tolist())

    return [
        np.asarray(sorted(partition), dtype=int)
        for partition in partitions
    ]


# ============================================================
# UCZENIE MODELU LOKALNEGO
# ============================================================

def fit_local_model(X_all, y_encoded, indices, random_state):
    """
    Uczy model lokalny. Imputacja, skalowanie i oversampling
    wykorzystują wyłącznie próbki przypisane do tego węzła.
    """

    if len(indices) < 2:
        return None

    y_local = y_encoded[indices]
    classes, counts = np.unique(y_local, return_counts=True)

    # Model nie nauczy się klasyfikacji, jeśli w węźle jest tylko jedna klasa.
    if len(classes) < 2:
        return None

    rng = np.random.RandomState(random_state)
    target_count = counts.max()

    sampled_indices = []

    for class_id in classes:
        class_indices = indices[y_local == class_id]
        missing = target_count - len(class_indices)

        if missing > 0:
            extra = rng.choice(class_indices, size=missing, replace=True)
            balanced_indices = np.concatenate([class_indices, extra])
        else:
            balanced_indices = class_indices

        sampled_indices.extend(balanced_indices.tolist())

    sampled_indices = np.asarray(sampled_indices, dtype=int)

    X_fit = X_all[sampled_indices]
    y_fit = y_encoded[sampled_indices]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_fit = imputer.fit_transform(X_fit)
    X_fit = scaler.fit_transform(X_fit)

    model = build_mlp(
        LOCAL_CONFIG,
        random_state=random_state,
    )
    model.fit(X_fit, y_fit)

    return {
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
    }


# ============================================================
# PREDYKCJE MODELI LOKALNYCH
# ============================================================

def predict_local_models(local_models, X_raw, n_classes, max_k):
    """
    Łączy prawdopodobieństwa modeli lokalnych w macierz
    o stałej szerokości max_k * n_classes.

    Klasy nieobecne w danym modelu lokalnym otrzymują prawdopodobieństwo 0.
    """

    output = np.zeros(
        (len(X_raw), max_k * n_classes),
        dtype=np.float32,
    )

    for node_id, bundle in enumerate(local_models):
        if bundle is None:
            continue

        X_node = bundle["imputer"].transform(X_raw)
        X_node = bundle["scaler"].transform(X_node)

        probabilities = bundle["model"].predict_proba(X_node)
        model_classes = bundle["model"].classes_

        aligned = np.zeros(
            (len(X_raw), n_classes),
            dtype=np.float32,
        )

        for local_col, class_id in enumerate(model_classes):
            aligned[:, int(class_id)] = probabilities[:, local_col]

        start = node_id * n_classes
        end = start + n_classes
        output[:, start:end] = aligned

    return output


# ============================================================
# METRYKI
# ============================================================

def calculate_metrics(y_true, y_pred):
    """Zwraca metryki makro dla predykcji."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }


# ============================================================
# EKSPERYMENT
# ============================================================

def run_experiment():
    df = load_data(BASE_DIR)

    if MAX_ROWS_GLOBAL is not None and len(df) > MAX_ROWS_GLOBAL:
        df = df.sample(
            n=MAX_ROWS_GLOBAL,
            random_state=RANDOM_STATE,
        ).reset_index(drop=True)
        print(f"Użyto próbki {len(df):,} wierszy.")

    X_all, y_raw, feature_cols = prepare_features_and_labels(df)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    n_classes = len(label_encoder.classes_)

    class_counts = pd.Series(y_encoded).value_counts()

    if class_counts.min() < N_SPLITS:
        raise ValueError(
            f"Co najmniej jedna klasa ma mniej niż {N_SPLITS} próbek; "
            "nie można zastosować StratifiedKFold z podaną liczbą foldów. "
            f"Najmniejsza klasa: {class_counts.min()} próbek."
        )

    outer_cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    for fold_id, (train_idx, test_idx) in enumerate(
        outer_cv.split(X_all, y_encoded)
    ):
        print(f"\n===== Fold {fold_id + 1}/{N_SPLITS} =====")

        X_train = X_all[train_idx]
        y_train = y_encoded[train_idx]
        X_test = X_all[test_idx]
        y_test = y_encoded[test_idx]

        # ----------------------------------------------------
        # 1. Model scentralizowany
        # ----------------------------------------------------

        print("Uczenie modelu scentralizowanego...")

        central_imputer = SimpleImputer(strategy="median")
        central_scaler = StandardScaler()

        Xc_train = central_imputer.fit_transform(X_train)
        Xc_train = central_scaler.fit_transform(Xc_train)

        Xc_test = central_imputer.transform(X_test)
        Xc_test = central_scaler.transform(Xc_test)

        central_model = build_mlp(
            CENTRAL_CONFIG,
            random_state=RANDOM_STATE + fold_id,
        )

        start = time.time()
        central_model.fit(Xc_train, y_train)
        central_train_time = time.time() - start

        y_pred = central_model.predict(Xc_test)

        row = {
            "K": 0,
            "fold": fold_id,
            "approach": "central_mlp",
            "train_time_sec": central_train_time,
        }
        row.update(calculate_metrics(y_test, y_pred))
        results.append(row)

        # ----------------------------------------------------
        # 2. Federacyjny stacked model dla każdej wartości K
        # ----------------------------------------------------

        for k in K_LIST:
            print(f"Eksperyment federacyjny: K={k}")

            # OOF cechy treningowe dla meta-modelu.
            # Stała szerokość umożliwia porównanie różnych wartości K.
            Xf_train = np.zeros(
                (len(train_idx), MAX_K * n_classes),
                dtype=np.float32,
            )

            inner_cv = StratifiedKFold(
                n_splits=INNER_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE + fold_id,
            )

            for inner_train_pos, inner_valid_pos in inner_cv.split(
                X_train,
                y_train,
            ):
                global_inner_train = train_idx[inner_train_pos]

                partitions = make_local_partitions(
                    global_inner_train,
                    y_encoded,
                    k,
                    RANDOM_STATE + fold_id,
                )

                inner_models = [
                    fit_local_model(
                        X_all=X_all,
                        y_encoded=y_encoded,
                        indices=partition,
                        random_state=RANDOM_STATE + fold_id,
                    )
                    for partition in partitions
                ]

                Xf_train[inner_valid_pos, :] = predict_local_models(
                    local_models=inner_models,
                    X_raw=X_train[inner_valid_pos],
                    n_classes=n_classes,
                    max_k=MAX_K,
                )

            # Modele końcowe uczone wyłącznie na zewnętrznym foldzie treningowym.
            final_partitions = make_local_partitions(
                train_idx,
                y_encoded,
                k,
                RANDOM_STATE + fold_id,
            )

            final_models = [
                fit_local_model(
                    X_all=X_all,
                    y_encoded=y_encoded,
                    indices=partition,
                    random_state=RANDOM_STATE + fold_id,
                )
                for partition in final_partitions
            ]

            Xf_test = predict_local_models(
                local_models=final_models,
                X_raw=X_test,
                n_classes=n_classes,
                max_k=MAX_K,
            )

            # ------------------------------------------------
            # Meta-model normalny i wariant z awarią węzła
            # ------------------------------------------------

            for simulate_failure in (False, True):
                X_meta_train = Xf_train.copy()
                X_meta_test = Xf_test.copy()

                if simulate_failure:
                    # Symulacja niedostępności pierwszego węzła.
                    # Ten sam blok zerujemy w treningu meta-modelu i teście.
                    X_meta_train[:, :n_classes] = 0.0
                    X_meta_test[:, :n_classes] = 0.0

                meta_imputer = SimpleImputer(
                    strategy="constant",
                    fill_value=0.0,
                )
                meta_scaler = StandardScaler()

                X_meta_train = meta_imputer.fit_transform(X_meta_train)
                X_meta_train = meta_scaler.fit_transform(X_meta_train)

                X_meta_test
