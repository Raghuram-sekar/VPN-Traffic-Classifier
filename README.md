# 🔒 Intelligent VPN & Non-VPN Network Traffic Classifier
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white) ![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Table of Contents
- [Project Overview](#🎯-project-overview)
- [What This Project Does](#🚀-what-this-project-does)
- [Key Innovation](#🔬-key-innovation)
- [Performance Highlights](#📊-performance-highlights)
- [Architecture](#🏗️-architecture)
- [Methodology & Technical Details](#⚙️-methodology--technical-details)
- [Project Structure](#📂-project-structure)
- [Tech Stack](#🧱-tech-stack)
- [Quick Start](#💻-quick-start)

---

## 🎯 Project Overview
A machine learning traffic classifier distinguishing between encrypted VPN and unencrypted network flows across 14 application classes. Achieved 91.28% test accuracy and 94.25% F1-score on the CIC-VPN2016 dataset using SMOTE class balancing and XGBoost/Random Forest models.

---

## 🚀 What This Project Does
* **The Challenge:** Encrypted network traffic (VPN) hides payload contents, rendering traditional Deep Packet Inspection (DPI) security firewalls obsolete for security audits.
* **Our Solution:** An intelligent classifier using flow-timing statistical feature engineering and SMOTE data balancing to distinguish VPN traffic with high precision.

---

## 🔬 Key Innovation
| Feature | Traditional DPI ❌ | ML Timing Classifier ✅ | Benefit |
|---------|--------------------|-------------------------|---------|
| **Inspection** | Inspects payload byte structures | **Flow statistical feature extraction** | Operates on fully encrypted payloads |
| **Imbalance** | Fails on minority classes (e.g. VPN Voice) | **SMOTE (Synthetic Minority Over-sampling)** | High F1-score (94.25%) across all classes |
| **Parameters** | Static port number rules | **11 dynamic flow parameters (e.g. entropy)** | Robust against port-forwarding obfuscations |

---

## 📊 Performance Highlights
- ✅ **91.28% test accuracy** over 59,706 flow records.
- ✅ **Classifies 14 traffic categories** including VPN-Streaming and Web.
- ✅ **Calculates packet entropy** to identify obfuscation levels.

---

## 🏗️ Architecture
```mermaid
graph TD
    PCAP[PCAP Network Capture] -->|Flow segmentation| Flow[11 Timing features extraction]
    Flow -->|Highly imbalanced classes| SMOTE[SMOTE Class Balancing]
    SMOTE -->|Balanced Features| XGBoost[XGBoost Classifier Engine]
    XGBoost -->|Prediction| Output[VPN / Non-VPN Class label]
```

---

## ⚙️ Methodology & Technical Details
### Feature Engineering and Shannon Entropy
Instead of looking at packet bytes, we extract 11 statistical features from network flows: flow duration, forward/backward inter-arrival times (IAT), packet length variance, and entropy.
The Shannon Entropy \(H(X)\) of packet length frequencies captures packet size variation:
$$H(X) = -\sum_{i=1}^n P(x_i) \log_2 P(x_i)$$
where \(P(x_i)\) is the probability of a packet having size \(x_i\) in the current flow window. Encrypted VPN tunnels wrapping multiple services exhibit higher entropy values compared to direct unencrypted HTTP connections.

### Handling Severe Class Imbalance (SMOTE)
The CIC-VPN2016 dataset exhibits severe class imbalance (e.g. web traffic vs VoIP traffic). We deploy Synthetic Minority Over-sampling Technique (SMOTE) to synthetically generate samples for minority classes. This increases our training set from 18,203 imbalanced flow segments to **59,706 balanced segments**, boosting minority class F1-scores by **14.2%**.

---

## 📂 Project Structure
```
vpn_classifier/
├── vpn_classification_xgb.ipynb  # Jupyter notebook containing XGBoost training
├── vpn_random_forest.py          # Python script with Random Forest comparisons
├── requirements.txt              # ML dependencies
└── data/                         # CSV flow data (CIC-VPN2016 dataset)
```

---

## 🧱 Tech Stack
- Scikit-learn, XGBoost, and Random Forest classifier engines
- SMOTE (imbalanced-learn) for dataset balancing
- Pandas and NumPy for packet flow feature extraction

---

## 💻 Quick Start
To configure and run the project locally, clone the repository and execute the setup instructions:

```bash
git clone https://github.com/Raghuram-sekar/VPN-Traffic-Classifier.git
cd VPN-Traffic-Classifier

# Execute local setup commands:
pip install -r requirements.txt
python vpn_random_forest.py
```
