# A hierarchical ensemble of classifiers for detecting network attacks

The repository contains the code and experiments accompanying an article on the application of a **hierarchical (federated) classifier ensemble** for detecting anomalies in network traffic. Two datasets and two model families (MLPs and dense neural networks in Keras) are analyzed, in a configuration with **10 local nodes**.

## Datasets

Two public datasets were used in the experiments:

- **CIC‑DDoS2019** – network flows containing normal traffic and various types of DDoS attacks.

The data in the repository is loaded from `.parquet` files (the path is set in the code, e.g., `/Archive`).

- **CTU‑13** – 13 network traffic scenarios in `.binetflow` format, including, amongst others, botnets and normal traffic.

Each scenario is treated as a **separate local node**.

The paths to the data should be adapted to your own directory structure (the code uses paths from Google Colab/Google Drive by default).

## Code structure (experiment logic)

Two main experimental paths are provided for each dataset:

1. **MLP (scikit‑learn)**
- Hyperparameter tuning:
- separately for the **central** model,

- separately for the **federated** model (global model based on the prediction vectors of local MLP models),
- results saved to `*.csv` and best configurations to `*.json`.
- Final experiments:
- reading the best hyperparameters from `*.json`,

- 5-fold cross-validation:
- centralized model,
- federated model,
- federated model with simulated failure of a single node (part of the input vector set to zero),

- saving metrics (`csv`), training times, error matrices, and graphs (`png`).

2. **Dense neural network (Keras)**

- Hyperparameter tuning (reduced random search):
- deeper architecture with Dense + BatchNorm + Dropout layers,
- separately for the centralized and federated models,
- best configurations saved to `*.json`.
- Final experiments (similar to those for MLP):

- reading hyperparameters from `*.json`,
- 5-fold CV for the centralized, federated, and federated-with-node-failure variants,
- saving metrics, times, and error matrices.

**Federated** variants always operate on **10 local nodes**:
- in CIC‑DDoS2019, nodes correspond to synthetic ‘locations’ (e.g., file-based partitioning),
- in CTU‑13 – to specific scenarios (subdirectories 1–13, after clipping the number of samples per scenario).

## Class balancing

The code employs **local class balancing** using:

- **soft oversampling** – each minority class is partially ‘pulled’ towards the majority class (without full equalization),
- (for some experiments) additionally **class weights** in the loss function/evaluation metrics.

Balancing is performed:

- **globally** (on the input dataset for tuning / final models),
- **locally** (in each node separately – for local models).

## How to run (high-level)

1. **Prepare the data**
Copy the CIC‑DDoS2019 and CTU‑13 datasets to the paths specified in the code (or update the `BASE_DIR` variables).

2. **Run hyperparameter tuning (MLP / Keras, CIC‑DDoS2019 / CTU‑13)**
- Tuning generates:
- `*_tuning_*_full.csv` files,
- `*_best_config_*.json` files.

3. **Run the final experiments**
- Experimental scripts:
- load the best configurations from `*.json`,
- run 5-fold cross-validation,
- save aggregated results for metrics, times, and confusion matrices.

4. **Analysis of results**

- Metrics: `*_cv_all_folds.csv`, `*_cv_aggregated.csv`,
- Confusion matrices: `*_confusion_sum_*.csv`,
- Training time: `*_time_summary.json`, local model statistics,
- Charts: the `plots/` directory.

## Privacy note

In the federated approach, **raw network traffic data is not transferred** to the global layer:
global models are trained **exclusively** on the prediction vectors of local models (class probabilities). This facilitates experimentation with scenarios where full data sharing between nodes is not possible (due to legal requirements or security policies), whilst maintaining high classification accuracy.
