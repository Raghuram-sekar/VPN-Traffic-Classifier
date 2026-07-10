# AMRITA VISHWA VIDYAPEETHAM

## Sem-4 Project

# Intelligent Network Traffic Classification Using Machine Learning Algorithms

**Submitted by**  
**Team Group 4**

**CB.SC.U4AIE24247 - Raghuram Sekar**  
**CB.SC.U4AIE24201 - Aadi Halder**  
**CB.SC.U4AIE24202 - Aaditya Paul**  
**CB.SC.U4AIE24262 - Rupanshi Sangwan**

**Amrita Vishwa Vidyapeetham**  
**December 2024**

---

## Table of Contents

| S. No. | Contents |
|--------|----------|
| 1 | Introduction |
| 2 | Problem Statement |
| 3 | Literature Review |
| 4 | Objectives |
| 5 | Proposed Methodology |
| 6 | Novelty and Expected Outcomes |
| 7 | References |

---

## 1. Introduction

Network traffic classification is the process of categorizing network data flows based on their application types, protocols, and behavioral patterns. In modern computer networks, accurate traffic classification is essential for Quality of Service (QoS) management, network security, bandwidth allocation, and performance optimization. However, traditional port-based and Deep Packet Inspection (DPI) methods fail when dealing with encrypted traffic and VPN tunneling, which obscure both port information and packet payloads. With the increasing adoption of VPNs for privacy and security, there is a critical need for intelligent machine learning systems that can classify traffic even when encrypted or tunneled through VPNs. This project proposes a comprehensive ML-based traffic classification system that distinguishes between 14 different traffic categories including both regular and VPN-encrypted variants (Browsing, VPN-Browsing, Chat, VPN-Chat, Streaming, VPN-Streaming, VoIP, VPN-VoIP, File Transfer, VPN-File Transfer, P2P, VPN-P2P, Email, VPN-Email). Using time-related flow features as proposed by Draper-Gil et al., this system can accurately classify encrypted and VPN traffic without requiring payload inspection, making it scientifically accurate, privacy-preserving, and practically deployable for real-world network management.

---

## 2. Problem Statement

*Existing network traffic classification systems fail to accurately distinguish between VPN-encrypted and regular traffic across multiple application types. Traditional DPI and port-based methods are ineffective for encrypted and tunneled traffic. Current ML approaches lack comprehensive time-related feature engineering, fail to systematically evaluate performance across all 14 VPN/non-VPN traffic categories, are vulnerable to class imbalance in VPN datasets, and lack robustness validation for real-world deployment where encrypted traffic dominates modern networks.*

---

## 3. Literature Review

### Table 1: Research Gaps vs Proposed Model

| Factor | Research Gaps | Proposed Model |
|--------|---------------|----------------|
| **Interpretability** | Most traffic classifiers (e.g., DPI-based, deep learning) act as black-box models with no feature-level explanation | Integration of feature importance analysis to provide interpretable flow-level explanations |
| **Feature-Level Engineering** | Limited exploration of statistical flow features; timing and ratio features not systematically engineered | Comprehensive feature engineering with 35+ features including flow IAT variability, duration-bytes ratio, and bidirectional statistics |
| **Algorithm Comparison** | Existing studies focus on single algorithms; no systematic comparison across classical ML and gradient boosting | Systematic evaluation of 5+ algorithms (Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost) with performance benchmarking |
| **Class Imbalance** | Models rarely address imbalanced traffic distributions across application types | SMOTE and stratified sampling to handle class imbalance and ensure balanced training |
| **Robustness** | Models are rarely tested with cross-validation or overfitting analysis | Stratified K-Fold cross-validation and train-test gap analysis to ensure generalization |
| **Practical Deployment** | Focus on accuracy alone, limiting real-world applicability for ISPs and enterprises | Comprehensive evaluation using multiple metrics (precision, recall, F1-score, ROC-AUC) for deployment readiness |

### Table 2: Summary of Related Work on Network Traffic Classification

| Paper | Year | Method | Observation | Limitation |
|-------|------|--------|-------------|------------|
| Characterization of Encrypted and VPN Traffic using Time-related Features (Draper-Gil et al.) | 2016 | Time-related flow features + ML classifiers | Achieves high accuracy for VPN/non-VPN traffic using only timing features; creates CIC-VPN2016 dataset | Limited to specific ML algorithms; can be extended with ensemble methods and comprehensive evaluation |
| Deep Packet Inspection (DPI) Methods | 2015 | Port and payload inspection | Accurate for unencrypted traffic | Completely fails with encrypted/VPN traffic; privacy concerns; high computational cost |
| Traditional ML for Traffic Classification | 2017 | Decision Trees, SVM with basic flow features | Captures traffic patterns effectively | Does not handle VPN traffic; limited feature engineering |
| Deep Learning Traffic Analysis | 2018 | CNN/RNN models | Captures complex temporal patterns | Black-box nature; requires large datasets; difficult to interpret; computationally expensive |
| Flow-Based Statistical Classifiers | 2019 | Random Forest with flow statistics | Privacy-preserving; works with encrypted traffic | Does not distinguish VPN vs non-VPN variants; limited to 4-6 classes |
| Real-Time Encrypted Traffic Monitoring | 2021 | Streaming ML algorithms | Enables real-time classification | Limited to binary encrypted/unencrypted; no granular application classification |

---

## 4. Objectives

1. Build a machine learning classifier to distinguish between 14 distinct traffic categories including both regular and VPN-encrypted variants: Browsing, VPN-Browsing, Chat, VPN-Chat, Streaming, VPN-Streaming, VoIP, VPN-VoIP, File Transfer, VPN-File Transfer, P2P, VPN-P2P, Email, and VPN-Email using the CIC-VPN2016 dataset.

2. Engineer comprehensive time-related flow features as proposed by Draper-Gil et al., including flow duration, inter-arrival times (forward, backward, mean, std, min, max), packet timing distributions, active/idle time statistics, and bidirectional flow characteristics.

3. Implement and systematically compare multiple ML algorithms: Logistic Regression, Decision Tree, Random Forest, SVM, and XGBoost to identify the optimal model for 14-class VPN/non-VPN traffic classification.

4. Apply feature importance analysis to identify which time-related features are most discriminative for distinguishing VPN-encrypted traffic from regular traffic across all application types.

5. Address class imbalance across 14 categories using SMOTE (Synthetic Minority Oversampling Technique) and stratified sampling, particularly for minority VPN classes.

6. Evaluate model robustness using Stratified K-Fold Cross-Validation, 14-class confusion matrix analysis, and overfitting detection through train-test performance gap analysis.

7. Perform comprehensive per-class evaluation using multiple metrics (accuracy, precision, recall, F1-score) across all 14 categories to assess both VPN detection and application classification capabilities.

8. Analyze classification performance separately for VPN vs non-VPN traffic to understand the impact of encryption and tunneling on feature discriminability.

---

## 5. Proposed Methodology

### 5.1 Dataset Collection

Using the well-established CIC-VPN2016 network traffic dataset as described in **Draper-Gil et al. (2016)**:

**Dataset:** https://www.unb.ca/cic/datasets/vpn.html

**Primary Reference:** Draper-Gil, G., Lashkari, A. H., Mamun, M. S. I., & Ghorbani, A. A. (2016). "Characterization of Encrypted and VPN Traffic using Time-related Features." *Proceedings of the 2nd International Conference on Information Systems Security and Privacy (ICISSP)*, pp. 407-414.

1. **CIC-VPN2016 Dataset:** 59,706 network flow records with 24 time-related flow features
2. **Traffic Categories:** All 14 distinct VPN and non-VPN categories:
   - **Browsing** (regular web browsing)
   - **VPN-Browsing** (web browsing over VPN)
   - **Chat** (instant messaging applications)
   - **VPN-Chat** (chat over VPN)
   - **Streaming** (video streaming - YouTube, Netflix)
   - **VPN-Streaming** (streaming over VPN)
   - **VoIP** (voice calls - Skype, Hangouts)
   - **VPN-VoIP** (VoIP over VPN)
   - **File Transfer** (FTP, SFTP, SCP)
   - **VPN-File Transfer** (file transfer over VPN)
   - **P2P** (peer-to-peer file sharing)
   - **VPN-P2P** (P2P over VPN)
   - **Email** (SMTP, POP3, IMAP)
   - **VPN-Email** (email over VPN)
3. **Features:** Time-related flow metadata including flow duration, inter-arrival times (forward, backward), packet timing statistics, active/idle times, and flow rate measurements

### 5.2 Data Pre-processing

1. Remove duplicates and inconsistent flow records
2. Handle missing values using median imputation for numerical timing features
3. Replace infinite values with NaN and apply median substitution
4. **Retain all 14 original traffic categories** (no consolidation):
   - Regular traffic: Browsing, Chat, Streaming, VoIP, File Transfer, P2P, Email
   - VPN traffic: VPN-Browsing, VPN-Chat, VPN-Streaming, VPN-VoIP, VPN-File Transfer, VPN-P2P, VPN-Email
5. Encode categorical labels using LabelEncoder for 14-class classification
6. Balance classes using SMOTE or class-weighted sampling (critical due to varying VPN class sizes)
7. Perform 80-20 train-test split with stratification to maintain class distribution across all 14 categories

### 5.3 Feature Engineering

Extract comprehensive **time-related flow features** as proposed by **Draper-Gil et al. (2016)**:

**A. Primary Time-Related Features (Core of CIC-VPN2016 Paper)**
1. **Flow Duration:** Total time duration of the flow
2. **Flow IAT (Inter-Arrival Time):** Mean, std, min, max inter-arrival time between packets
3. **Forward IAT:** Mean, std, min, max forward direction inter-arrival times
4. **Backward IAT:** Mean, std, min, max backward direction inter-arrival times
5. **Active Time:** Mean, std, min, max active time before idle
6. **Idle Time:** Mean, std, min, max idle time between active periods

**B. Packet Timing Statistics**
1. Flow packets per second
2. Flow bytes per second
3. Packet length statistics (mean, std, min, max, variance)
4. Forward/backward packet length statistics

**C. Engineered Timing Features**
1. Flow IAT variability (range, coefficient of variation)
2. Duration-bytes ratio
3. Active-idle time ratio
4. Forward-backward IAT ratio
5. Timing pattern regularity metrics

**D. Bidirectional Flow Analysis**
1. Forward vs backward packet counts
2. Forward vs backward byte counts
3. Bidirectional timing patterns to distinguish VPN encapsulation overhead

**Note:** These time-related features are specifically effective for VPN traffic classification as VPN encryption/tunneling affects timing patterns but preserves flow-level temporal characteristics.

### 5.4 Model Development (Classical ML + Ensemble)

Train and systematically compare the following models:

1. **Logistic Regression** (baseline linear model)
2. **Naive Bayes** (probabilistic classifier)
3. **Decision Tree** (rule-based classifier)
4. **Random Forest** (ensemble of decision trees)
5. **Support Vector Machine (SVM)** with RBF kernel
6. **XGBoost** (gradient boosting framework)
7. **LightGBM** (efficient gradient boosting)
8. **CatBoost** (categorical boosting)

**Feature Scaling:** Apply StandardScaler for normalization

**Model Selection Criteria:**
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

### 5.5 Feature Importance Analysis

Use feature importance methods to identify key discriminative features:

1. Tree-based feature importance (Random Forest, XGBoost)
2. Permutation importance
3. Correlation analysis with target classes
4. Rank top features driving classification

**Visualizations:**
1. Feature importance bar charts
2. Correlation heatmaps
3. Feature distribution plots per traffic class

### 5.6 Model Evaluation and Robustness Testing

**Evaluation Framework:**

1. **Performance Metrics:**
   - Accuracy, Precision, Recall, F1-Score for each class
   - Confusion matrix analysis
   - Classification report

2. **Cross-Validation:**
   - Stratified K-Fold Cross-Validation (k=5 or k=10)
   - Report mean and standard deviation of scores

3. **Overfitting Analysis:**
   - Compare training vs test accuracy
   - Identify train-test performance gap
   - Ensure generalization capability

4. **ROC and Precision-Recall Curves:**
   - Plot ROC curves for multiclass classification
   - Calculate AUC scores per class

### 5.7 Comparative Analysis

Compare all models across:
- Overall accuracy
- Per-class performance (precision, recall, F1 for each traffic type)
- Training time and prediction speed
- Robustness to class imbalance
- Feature importance rankings

Identify best-performing model for deployment.

---

## 6. Novelty and Expected Outcomes

### 6.1 Novelty

1. **14-Class VPN/Non-VPN Classification:** Unlike existing studies that consolidate categories or focus on binary VPN detection, this project classifies all 14 distinct traffic types including paired VPN/non-VPN variants, enabling granular application-level classification even under VPN encryption.

2. **Time-Related Feature Engineering:** Builds upon Draper-Gil et al.'s foundational work by engineering 35+ time-related features from flow IAT, active/idle times, and bidirectional timing patterns specifically designed to detect VPN encapsulation overhead and application-specific timing signatures.

3. **VPN-Aware Algorithm Comparison:** Systematically evaluates how different ML algorithms (linear, tree-based, ensemble, SVM) handle the increased complexity of 14-class classification with VPN encryption, providing insights into algorithm robustness for encrypted traffic.

4. **Cross-Category Pattern Analysis:** Analyzes how VPN encryption affects timing patterns differently across application types, identifying which applications maintain similar behavior under VPN and which show significant timing alterations.

5. **Encrypted Traffic Interpretability:** Provides feature importance rankings specifically for VPN traffic, explaining which timing characteristics enable classification without payload inspection, making it valuable for privacy-preserving network monitoring.

6. **Minority VPN Class Handling:** Addresses the unique challenge of class imbalance where VPN variants typically have fewer samples than regular traffic, implementing targeted SMOTE and stratified sampling strategies.

### 6.2 Expected Outcomes

1. A trained, validated ML model achieving >85% accuracy for 14-class VPN/non-VPN traffic classification, with higher accuracy (>90%) when distinguishing VPN vs non-VPN traffic binary classification.

2. Identification of top 10-15 most discriminative time-related features that distinguish:
   - VPN-encrypted vs regular traffic
   - Different application types (browsing, streaming, VoIP, etc.)
   - Cross-category patterns (e.g., VPN-VoIP vs regular VoIP timing differences)

3. Comprehensive performance comparison showing:
   - Which algorithms best handle 14-class multiclass classification
   - Performance difference between VPN and non-VPN class recognition
   - Impact of ensemble methods on minority VPN class accuracy

4. Per-class performance analysis revealing:
   - Which traffic types maintain similar timing patterns under VPN (easier to pair)
   - Which applications show significant timing changes when VPN-encrypted
   - Confusion patterns between similar applications (e.g., Chat vs Email)

5. 14×14 confusion matrix analysis identifying:
   - Common misclassification patterns between VPN variants
   - Whether VPN detection is more challenging than application classification
   - Cross-application confusion rates

6. Feature importance rankings showing which time-related features are most critical for:
   - Detecting VPN encapsulation
   - Distinguishing between application types
   - Handling encrypted traffic classification

7. Deployment-ready framework with clear feature extraction pipeline validated on real-world encrypted and VPN traffic scenarios.

---

## 7. Conclusion

This project proposes a comprehensive machine learning framework for intelligent VPN and encrypted network traffic classification across 14 distinct categories. Building upon the foundational work of Draper-Gil et al. (2016), it leverages time-related flow features to classify both regular and VPN-encrypted traffic without requiring payload inspection. By systematically comparing multiple ML algorithms, engineering discriminative timing features, and handling the complexity of 14-class multiclass classification with class imbalance, this framework addresses critical limitations in existing encrypted traffic classification systems. The resulting model will enable network administrators to accurately identify application types even under VPN encryption, supporting security monitoring, bandwidth management, and policy enforcement in modern networks where encrypted and VPN traffic increasingly dominates.

---

## 8. References

[1] **G. Draper-Gil, A. H. Lashkari, M. S. I. Mamun, and A. A. Ghorbani, "Characterization of Encrypted and VPN Traffic using Time-related Features," *Proceedings of the 2nd International Conference on Information Systems Security and Privacy (ICISSP)*, pp. 407-414, 2016. [PRIMARY REFERENCE]**

[2] G. Aceto, D. Ciuonzo, A. Montieri, and A. Pescapé, "DISTILLER: encrypted traffic classification via multimodal multitask deep learning," *IEEE Transactions on Network and Service Management*, vol. 16, no. 2, pp. 2091-2104, 2019.

[3] W. Wang, M. Zhu, J. Wang, X. Zeng, and Z. Yang, "End-to-end encrypted traffic classification with one-dimensional convolution neural networks," *2017 IEEE International Conference on Intelligence and Security Informatics (ISI)*, pp. 43-48, 2017.

[4] S. Rezaei and X. Liu, "Deep learning for encrypted traffic classification: An overview," *IEEE Communications Magazine*, vol. 58, no. 12, pp. 76-81, 2020.

[5] J. Zhang, X. Chen, Y. Xiang, W. Zhou, and J. Wu, "Robust network traffic classification," *IEEE/ACM Transactions on Networking*, vol. 26, no. 1, pp. 1057-1070, 2018.

[6] M. Lotfollahi, M. J. Siavoshani, R. S. H. Zade, and M. Saberian, "Deep packet: A novel approach for encrypted traffic classification using deep learning," *Soft Computing*, vol. 24, no. 3, pp. 1999-2012, 2020.

[7] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785-794, 2016.

[8] A. Moore and K. Papagiannaki, "Toward the accurate identification of network applications," *Passive and Active Network Measurement Workshop*, 2005.

[9] N. Williams, S. Zander, and G. Armitage, "A preliminary performance comparison of five machine learning algorithms for practical IP traffic flow classification," *ACM SIGCOMM Computer Communication Review*, vol. 36, no. 5, pp. 5-16, 2006.

[10] P. Velan, M. Čermák, P. Čeleda, and M. Drašar, "A survey of methods for encrypted traffic classification and analysis," *International Journal of Network Management*, vol. 25, no. 5, pp. 355-374, 2015.

---

