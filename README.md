# Intelligent VPN & Non-VPN Network Traffic Classifier

A machine learning traffic classifier distinguishing between encrypted VPN and unencrypted network flows across 14 application classes. Achieved 91.28% test accuracy and 94.25% F1-score on the CIC-VPN2016 dataset using SMOTE class balancing and XGBoost/Random Forest models.

## Features
- Classification of 14 granular application types.
- Timing-based statistical feature engineering (11 flow parameters like entropy and Active/Idle ratios) to bypass packet inspection.
- SMOTE class imbalance resolution on 59,706 flow records.
- Machine learning models including XGBoost and Random Forest, achieving 91.28% test accuracy.

## Tech Stack
- Python
- Scikit-learn
- XGBoost
- Random Forest
- SMOTE
- Pandas
- NumPy
- Jupyter Notebook

## Getting Started
To configure and run the project locally, clone the repository and execute the setup instructions:

```bash
git clone https://github.com/Raghuram-sekar/VPN-Traffic-Classifier.git
cd VPN-Traffic-Classifier

# Execute local setup commands:
pip install -r requirements.txt
# Run the classification notebooks
```
