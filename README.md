HML-DID: Hierarchical Meta-Learning for Decentralized Intrusion Detection
This repository contains the official implementation of the HML-DID framework, as described in the research paper. The framework introduces a privacy-preserving, decentralized approach to network intrusion detection using Hierarchical Meta-Learning and Out-of-Fold (OOF) validation to ensure methodological rigor and eliminate data leakage.

Overview
Traditional centralized intrusion detection systems (IDS) face challenges related to privacy, scalability, and single points of failure. HML-DID addresses these by:

Decentralized Learning: Local models (Base-Learners) are trained on local datasets without sharing raw data.
Hierarchical Meta-Learning: A global meta-model learns to aggregate "opinions" (class probabilities) from local models.
Leakage-Safe Methodology: Utilizing Out-of-Fold (OOF) feature generation to ensure that testing data remains strictly isolated throughout the training process.
Fault Tolerance: Evaluating the framework's resilience against node failures.
Repository Structure
The repository provides implementation scripts for two major network security benchmarks:

1. CTU-13 Dataset Experiments
ctu13-mlp-federated-oof.py: Implementation using Multi-Layer Perceptron (MLP) via scikit-learn. Optimized for scenarios where local nodes have diverse class distributions.
ctu13-dense-federated-oof.py: Implementation using Dense Neural Networks via Keras/TensorFlow, featuring BatchNormalization and Dropout for enhanced stability.
2. CIC-DDoS2019 Dataset Experiments
cic-ddos2019-keras-dense-federated.py: A high-performance deep learning script for DDoS detection.
cic-ddos2019-mlp-federated-oof.py: A robust MLP implementation for cross-validation and benchmarking.
Key Features
Out-of-Fold (OOF) Validation: Prevents the "Data Leakage" flaw commonly found in stacked ensemble models by generating meta-features using internal cross-validation.
Stratified K-Fold: Ensures balanced representation of attack classes across folds.
Local Oversampling: Addresses class imbalance at the node level without affecting the global testing set.
Support for GPU Acceleration: Keras scripts are configured for Google Colab and local environments with NVIDIA GPUs.
Getting Started
Prerequisites
Python 3.8+
TensorFlow 2.x
Scikit-learn
Pandas, NumPy
PyArrow (for .parquet files)
Installation
pip install tensorflow scikit-learn pandas numpy pyarrow
Usage
Prepare your dataset in .parquet or .csv format.
Update the BASE_DIR and RESULTS_DIR paths in the scripts.
Run the experiment:
python ctu13-dense-federated-oof.py
Data Availability
This framework is evaluated on publicly available datasets:

CTU-13: Available under CC-BY 4.0.
CIC-DDoS2019: Available from the Canadian Institute for Cybersecurity.
Citation
If you use this code or framework in your research, please cite the original paper:

...............................................................................
License
This project is licensed under the MIT License - see the LICENSE file for details.
