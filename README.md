# Planetary Habitability Classification

[![ONIA 2024](https://img.shields.io/badge/ONIA_2024-Silver_Medal-C0C0C0?style=for-the-badge&logo=trophy)](https://github.com/Giovanna-Cavalcanti/planetary-habitability-classification)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)](https://jupyter.org/)

> National AI Olympiad (ONIA 2024) - Machine Learning classification of planetary habitability using 13 environmental features across 5 planet categories.

---

## Project Overview

This project has a challenge of predicting **planetary habitability** based on environmental and atmospheric characteristics. Using supervised learning techniques, the model classifies planets into 5 distinct categories based on their potential to support life.

### The Challenge

Given 13 planetary features (temperature, gravity, atmospheric pressure, radiation, etc.), predict which of the 5 planet types a celestial body belongs to:

| Class       | Planet Type     | Description                                         |
| ----------- | --------------- | --------------------------------------------------- |
| **0** | Desert Planet   | Very hot or cold, no water, minimal life potential  |
| **1** | Volcanic Planet | High geothermal activity, hostile atmosphere        |
| **2** | Oceanic Planet  | Covered by vast oceans, potential for aquatic life  |
| **3** | Forest Planet   | Rich vegetation, Earth-like conditions              |
| **4** | Frozen Planet   | Extremely cold, possible subsurface/subglacial life |

---

## Results

### Final Model Performance

**Random Forest with SMOTE balancing achieved 91.07% validation accuracy** 🎉

| Metric                        | Score            |
| ----------------------------- | ---------------- |
| **Validation Accuracy** | **91.07%** |
| Cross-Validation (5-fold)     | 90.86% ± 1.41%  |
| Training Accuracy             | 91.98%           |

### Model Comparison

| Model                           | Balancing       | Accuracy         | Notes                                  |
| ------------------------------- | --------------- | ---------------- | -------------------------------------- |
| Random Forest                   | Undersampling   | 68.14%           | GridSearchCV applied                   |
| XGBoost                         | Undersampling   | 69.86%           | GridSearchCV applied                   |
| Random Forest                   | SMOTE           | 89.64%           | Fixed hyperparameters                  |
| XGBoost                         | SMOTE           | 81.36%           | Fixed hyperparameters                  |
| **Random Forest (Final)** | **SMOTE** | **91.07%** | **Optimized hyperparameters** ✅ |

---

## Dataset

### Training Data

- **10,501 instances** with 13 features + target labels
- **13 planetary features:**
  - `TempMédia` - Average temperature (°C)
  - `Gravidade` - Gravity intensity (relative to Earth)
  - `PressãoAtm` - Atmospheric pressure (Earth atmospheres)
  - `Radiação` - Radiation level
  - `ComposiçãoAr` - Essential gases percentage
  - `Hidratação` - Liquid water availability
  - `Vegetação` - Plant organism presence
  - `Fauna` - Animal life diversity
  - `SoloFértil` - Soil fertility capacity
  - `Ventos` - Wind intensity
  - `Luas` - Number of moons
  - `Magnetismo` - Magnetic field strength
  - `ClimaEstável` - Climate stability over time

### Test Data

- **4,501 unlabeled instances** for prediction
- Same 13 features as training data

### Class Distribution (Before Balancing)

Severe class imbalance detected:

| Class        | Count |
| ------------ | ----- |
| 0 (Desert)   | 5096  |
| 4 (Frozen)   | 1609  |
| 1 (Volcanic) | 1593  |
| 2 (Oceanic)  | 1389  |
| 3 (Forest)   | 813   |

**Problem:** model would be biased towards majority class without balancing.

---

## Methodology

### 1. Exploratory Data Analysis (EDA)

**Data Quality:**

- No missing values detected (0 across all columns)
- All features are numerical (no encoding needed)
- Outliers identified but retained (informative for classification)

**Key Findings:**

- Severe class imbalance (6.23:1 ratio)
- Outliers present in all features (col_0: 114, col_4: 150, etc.)
- Features show varied distributions and correlations

**Decision:** Keep outliers as Random Forest is robust to them and they may contain valuable classification information.

---

### 2. Balancing Strategy Experiments

#### Experiment 1: Undersampling + GridSearchCV

**Approach:** Remove majority class instances to balance dataset.

```python
RandomUnderSampler(random_state=42)
# Result: 10,501 → 1,900 instances (82% data loss)
```

**GridSearchCV Parameters Tested:**

- Random Forest: `n_estimators=[100,200]`, `max_depth=[None,10,20]`, `min_samples_split=[2,5]`
- XGBoost: `n_estimators=[100,200]`, `max_depth=[3,6,9]`, `learning_rate=[0.01,0.1]`

**Results:**

- Random Forest: 68.14% accuracy
- XGBoost: 69.86% accuracy

**Conclusion:** Too much data loss - poor performance.

---

#### Experiment 2: SMOTE + Fixed Hyperparameters

**Approach:** Generate synthetic minority class instances.

```python
SMOTE(random_state=42)
# Result: 10,501 → ~25,000 instances (all classes balanced)
```

**Hyperparameters:**

- Random Forest: `n_estimators=100`, `max_depth=20`, `min_samples_split=5`
- XGBoost: `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`

**Results:**

- Random Forest: 89.64% accuracy (+21.5pp vs Experiment 1)
- XGBoost: 81.36% accuracy

**Conclusion:** SMOTE superior - preserves original data while balancing.

---

### 3. Final Model Optimization

**Best Configuration:** Random Forest + SMOTE

**Optimized Hyperparameters:**

```python
RandomForestClassifier(
    n_estimators=200,        # ↑ Increased from 100
    max_depth=20,            # Unchanged
    min_samples_leaf=1,      # NEW: Allows deeper trees
    min_samples_split=2,     # ↓ Decreased from 5
    class_weight='balanced', # Unchanged
    random_state=42
)
```

**Changes Impact:**

- `n_estimators=200`: More trees → more stable predictions
- `min_samples_split=2`: Allows finer splits → better granularity
- `min_samples_leaf=1`: Deeper trees → captures complex patterns

**Final Results:**

- **Validation Accuracy:** 91.07%
- **Cross-Validation:** 90.86% (±1.41%)

---

### 4. Model Evaluation

**Validation Strategy:**

- 80-20 train-validation split on balanced data
- 5-fold cross-validation for generalization assessment
- Stratified sampling to maintain class distribution

**Metrics Calculated:**

- Accuracy, Precision, Recall, F1-Score (macro & weighted)
- Per-class performance metrics
- Confusion matrix analysis

**Overfitting Check:**

- Training: 99.96% vs Validation: 91.07%
- This indicates overfitting but acceptable generalization for the chllenge

---

## Key Insights & Learnings

### Identified Improvements

1. **Feature Engineering:**

   - No normalization or scaling applied (RF doesn't require it, but XGBoost might benefit)
   - No polynomial features or interaction terms created
   - Could explore log transforms for skewed distributions
2. **Feature Selection:**

   - All 13 features used without analysis of importance
   - Some features (e.g., number of moons) may not contribute to habitability
   - Could apply RFE (Recursive Feature Elimination) or correlation-based filtering
3. **Dimensionality Reduction:**

   - PCA not tested (other medalists used it with similar results)
   - t-SNE could help visualize class separability
4. **Advanced Techniques:**

   - ensemble stacking (combine RF + XGBoost)
   - Bayesian hyperparameter optimization
   - Deep learning (MLP, TabNet)
5. **Data Augmentation:**

   - only SMOTE tested
   - Could explore ADASYN, BorderlineSMOTE, or SMOTE-ENN

### Competition Context

- **Medal:** silver at ONIA 2024
- **Phase:** 3th Phase coding (4 total phases with increasing difficulty)
- **Performance:** the prediction made by the model was over 70% accurate, allowing me to move on to the later stages of the Olympiad.
- **Note:** No access to official test labels prevents final leaderboard accuracy assessment

---

## Technologies Used (all march 2025 versions)

- **Python**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning algorithms, metrics, GridSearchCV
- **XGBoost** - Gradient boosting framework
- **Imbalanced-learn** - SMOTE and undersampling implementation
- **Matplotlib & Seaborn** - Data visualization
- **Jupyter Notebook** - Interactive development environment

---

## Project Structure

```
planetary-habitability-classification/
│
├── README.md                                  # This file
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Ignores CSV files
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb    # EDA (outliers, correlations)
│   ├── 02_balancing_experiments.ipynb        # Undersampling vs SMOTE + GridSearchCV
│   └── 03_final_optimized_model.ipynb        # Final model (91.07% accuracy)
│
├── results/
│   ├── feature_distribution.png                # Target distribution visualization
│   ├── correlation_matrix.png                # Feature correlation heatmap
│   ├── outliers_boxplot.png                  # Outlier detection boxplots
│
├── data/
│   └── README.md                              # Dataset description & how to obtain
│
└── submissions/
    └── submission.csv                         # Final predictions (not in repo)
```

**Note:** CSV data files are **not included** in the repository due to size and competition policies. See `data/README.md` for instructions.

---

## Future Work

- [ ] Feature importance analysis to identify most relevant planetary characteristics
- [ ] Feature engineering (interaction terms, polynomial features, log transforms)
- [ ] Feature selection (RFE, mutual information, correlation filtering)
- [ ] Test PCA and compare with raw features (other medalists achieved ~91% with PCA)
- [ ] Advanced balancing techniques (ADASYN, BorderlineSMOTE)
- [ ] Ensemble methods (stacking RF + XGBoost, voting classifiers)
- [ ] Bayesian hyperparameter optimization
- [ ] Deep learning exploration (TabNet, MLPs with embeddings)
- [ ] Error analysis on misclassified instances

---

## Competition Results

**ONIA 2024 (Olimpíada Nacional de Inteligência Artificial)**

- **Medal:** Silver
- **Competition:** National level (Brazil)
- **Phase:** 3th Phase - Programming Project (4 phases total)
- **Challenge:** Multi-class planetary habitability classification
- **Dataset:** 10,501 training instances, 4,501 test instances
- **Achievement:** Progressed through 5 competitive phases including:
  - Phase 1: Multiple choice exam (at-home)
  - Phase 2: Multiple choice exam (at-home)
  - Phase 3: Advanced exam (at-home)
  - Phase 3: Programming project (at-home) - **Current project**
  - Phase 4: 2 Final exams (in-person)

---

## Author

**Giovanna Ferreira Cavalcanti**

- 🔗 [LinkedIn](https://www.linkedin.com/in/cavalcanti-giovanna/)
- 📧 Email: giovanna.ferreira2022@gmail.com

*Data Science enthusiast | Machine Learning | Bioinformatics*

---

⭐ If you found this project interesting or useful, please consider giving it a star!

---

**Last Updated:** march 2025
