# Intelligent VPN & Non-VPN Network Traffic Classifier
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white) ![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)

## Overview
A machine learning traffic classifier distinguishing between encrypted VPN and unencrypted network flows across 14 application classes. Achieved 91.28% test accuracy and 94.25% F1-score on the CIC-VPN2016 dataset using SMOTE class balancing and XGBoost/Random Forest models.

## System Architecture
```\n[Relational Database / Core API Architecture]\n```

## Features
- Classification of 14 granular application types.
- Timing-based statistical feature engineering (11 flow parameters like entropy and Active/Idle ratios) to bypass packet inspection.
- SMOTE class imbalance resolution on 59,706 flow records.
- Machine learning models including XGBoost and Random Forest, achieving 91.28% test accuracy.

## Tech Stack
- Scikit-learn, XGBoost, and Random Forest classifier engines
- SMOTE (imbalanced-learn) for dataset balancing
- Pandas and NumPy for packet flow feature extraction

## Getting Started
To configure and run the project locally, clone the repository and execute the setup instructions:

```bash
git clone https://github.com/Raghuram-sekar/VPN-Traffic-Classifier.git
cd VPN-Traffic-Classifier

# Execute local setup commands:
pip install -r requirements.txt
# Run the classification notebooks
```
