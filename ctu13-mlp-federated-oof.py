import os
import glob
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier

# =====================================================
# CONFIGURATION - MLP MODEL (CTU-13)
# =====================================================

BASE_DIR = "/content/drive/MyDrive/2026 Feder/CTU13_Archive"
RESULTS_DIR = "/content/drive/MyDrive/2026 Feder/exp_ctu13_mlp"
os.makedirs(RESULTS_DIR, exist_ok=True)

LABEL_COL = "Label"
NODE_COL = "scenario_id"  # Local expert identifier
RANDOM_STATE = 42
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 3

# Hyperparameters from Table 12 of the paper
CENTRAL_CONFIG = {
    "hidden_layer_sizes": (512, 256),
    "activation": "tanh",
    "alpha": 0.001,
    "learning_rate_init": 0.001,
    "batch_size": 256,
    "random_state": RANDOM_STATE
}

FED_GLOBAL_CONFIG = {
    "hidden_layer_sizes": (256, 256),
    "activation": "relu",
    "alpha": 1e-6,
    "learning_rate_init": 0.0005,
    "batch_size": 64,
    "random_state": RANDOM_STATE
}

# =====================================================
# UTILITIES
# =====================================================

def load_data(path):
    files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.dropna(subset=[LABEL_COL])

def build_mlp(config):
    return MLPClassifier(
        hidden_layer_sizes=config["hidden_layer_sizes"],
        activation=config["activation"],
        alpha=config["alpha"],
        learning_rate_init=config["learning_rate_init"],
        batch_size=config["batch_size"],
        random_state=config["random_state"],
        max_iter=200,
        early_stopping=True
    )

# =====================================================
# CORE HML-DID LOGIC (OOF LEAKAGE-SAFE)
# =====================================================

def run_ctu13_mlp_experiment():
    df = load_data(BASE_DIR)
    
    # Feature selection (excluding scenario identifiers)
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                    if c not in [NODE_COL, "file_id", "index"]]
    
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = LabelEncoder().fit_transform(df[LABEL_COL].astype(str))
    nodes = df[NODE_COL].to_numpy()
    unique_nodes = np.unique(nodes)
    n_classes = len(np.unique(y))
    
    outer_cv = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        print(f"--- Processing Outer Fold {fold_idx + 1}/{N_OUTER_SPLITS} ---")
        
        # 1. CENTRALIZED BASELINE
        clf_central = build_mlp(CENTRAL_CONFIG)
        imp, scl = SimpleImputer(strategy="median"), StandardScaler()
        X_train_c = scl.fit_transform(imp.fit_transform(X[train_idx]))
        X_test_c = scl.transform(imp.transform(X[test_idx]))
        
        clf_central.fit(X_train_c, y[train_idx])
        y_pred_c = clf_central.predict(X_test_c)
        results.append({
            "fold": fold_idx, "approach": "central_mlp",
            "f1_weighted": f1_score(y[test_idx], y_pred_c, average="weighted")
        })

        # 2. FEDERATED OOF FEATURE GENERATION (Inner CV)
        # Matrix to store OOF predictions for the meta-learner
        Z_train = np.zeros((len(train_idx), len(unique_nodes) * n_classes))
        inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        
        for i_train, i_val in inner_cv.split(X[train_idx], y[train_idx]):
            actual_i_train = train_idx[i_train]
            actual_i_val = train_idx[i_val]
            
            # Train local experts on i_train portion
            for node_idx, node_id in enumerate(unique_nodes):
                node_mask = (nodes[actual_i_train] == node_id)
                if not np.any(node_mask): continue
                
                # Local Preprocessing
                l_imp, l_scl = SimpleImputer(strategy="median"), StandardScaler()
                X_loc = l_scl.fit_transform(l_imp.fit_transform(X[actual_i_train][node_mask]))
                
                # Local Expert (MLP)
                l_mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=50, random_state=RANDOM_STATE)
                l_mlp.fit(X_loc, y[actual_i_train][node_mask])
                
                # Predict on i_val for OOF matrix
                X_val_loc = l_scl.transform(l_imp.transform(X[actual_i_val]))
                probs = l_mlp.predict_proba(X_val_loc)
                Z_train[i_val, node_idx*n_classes : (node_idx+1)*n_classes] = probs

        # 3. TRAIN META-LEARNER
        meta_imp, meta_scl = SimpleImputer(strategy="constant", fill_value=0), StandardScaler()
        Z_train_s = meta_scl.fit_transform(meta_imp.fit_transform(Z_train))
        
        meta_clf = build_mlp(FED_GLOBAL_CONFIG)
        meta_clf.fit(Z_train_s, y[train_idx])
        
        # 4. FINAL LOCAL EXPERTS (for evaluation on outer test set)
        Z_test = np.zeros((len(test_idx), len(unique_nodes) * n_classes))
        for node_idx, node_id in enumerate(unique_nodes):
            node_mask = (nodes[train_idx] == node_id)
            if not np.any(node_mask): continue
            
            l_imp, l_scl = SimpleImputer(strategy="median"), StandardScaler()
            X_loc = l_scl.fit_transform(l_imp.fit_transform(X[train_idx][node_mask]))
            
            l_mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=50, random_state=RANDOM_STATE)
            l_mlp.fit(X_loc, y[train_idx][node_mask])
            
            X_test_loc = l_scl.transform(l_imp.transform(X[test_idx]))
            Z_test[:, node_idx*n_classes : (node_idx+1)*n_classes] = l_mlp.predict_proba(X_test_loc)
            
        # 5. FEDERATED INFERENCE
        Z_test_s = meta_scl.transform(meta_imp.transform(Z_test))
        y_pred_f = meta_clf.predict(Z_test_s)
        results.append({
            "fold": fold_idx, "approach": "federated_mlp",
            "f1_weighted": f1_score(y[test_idx], y_pred_f, average="weighted")
        })

    pd.DataFrame(results).to_csv(os.path.join(RESULTS_DIR, "results_mlp.csv"), index=False)
    print("Experiment Finished.")

if __name__ == "__main__":
    run_ctu13_mlp_experiment()
