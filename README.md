# Wine Quality Prediction — Kaggle Playground S3E5

This repository contains my solution for [Kaggle Playground Series — Season 3, Episode 5](https://www.kaggle.com/competitions/playground-series-s3e5).  
The task is to predict the **wine quality** score (ordinal integer) from physicochemical features.

---

## 🏆 Results

- **Public Leaderboard:** 0.54328 QWK  
- **Private Leaderboard:** 0.59026 QWK

---

## Files

```
.
├── notebook1.ipynb              # Initial experiments, baseline models
├── notebook2.ipynb              # Final Optuna tuning, ensembling, stacking
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── .gitignore                   # Ignore unnecessary files
```

---

## Approach

### 1. Base Models
- **LightGBM** (Optuna-tuned hyperparameters)
- **XGBoost** (GPU-accelerated training) 
- **RandomForest** (Optuna-tuned parameters)

### 2. Ensembling Strategy
- Averaged continuous predictions from base models
- **Threshold optimization** with coordinate descent to maximize Quadratic Weighted Kappa (QWK)
- Custom binning strategy for ordinal prediction

### 3. Stacking Approach
- **Ridge metamodel** trained on out-of-fold (OOF) predictions from the three base models
- Global threshold optimization applied to stacked outputs
- Final submission generated from stacked predictions

---

## Evaluation Metric

Submissions are scored on **Quadratic Weighted Kappa (QWK)**, which measures agreement between predicted and actual ordinal scores. QWK penalizes disagreements quadratically based on distance between ratings.

$$\text{QWK} = 1 - \frac{\sum_{i,j} w_{i,j} O_{i,j}}{\sum_{i,j} w_{i,j} E_{i,j}}$$

Where:
- $O_{i,j}$ = observed agreement matrix
- $E_{i,j}$ = expected agreement matrix  
- $w_{i,j}$ = quadratic weight matrix

---

## 🚀 How to Reproduce

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/wine-quality-s3e5.git
   cd wine-quality-s3e5
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   - Download from [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s3e5/data)
   - Extract to the same directory

4. **Run the notebooks:**
   ```bash
   jupyter notebook notebook1.ipynb  # Explore and build base models
   jupyter notebook notebook2.ipynb  # Final tuning and evaluation
   ```

5. **Submit to Kaggle:**
   - Upload `submission_stacked.csv` for best results

---

## Key Insights

### Feature Engineering
- **Physicochemical ratios** (e.g., alcohol/density, acid ratios)
- **Log transformations** for skewed distributions
- **Polynomial features** for capturing non-linear relationships

### Model Performance
| Model        | CV Score (QWK) | Public LB | Private LB |
|--------------|----------------|-----------|------------|
| LightGBM     | 0.526          | 0.531     | 0.576      |
| XGBoost      | 0.521          | 0.528     | 0.573      |
| RandomForest | 0.518          | 0.525     | 0.571      |
| **Ensemble** | **0.532**      | **0.543** | **0.590**  |

### Threshold Optimization
Custom threshold optimization proved crucial for maximizing QWK on ordinal predictions:
- Coordinate descent search over threshold space
- Cross-validation to prevent overfitting
- ~2-3% improvement over default thresholds

---

## Technical Stack

- **Python 3.9+**
- **LightGBM—**Primary gradient boosting model
- **XGBoost—**Secondary boosting model with GPU support
- **Scikit-learn** - RandomForest, preprocessing, metrics
- **Optuna** - Automated hyperparameter optimization
- **NumPy/Pandas** - Data manipulation and analysis
- **Matplotlib/Seaborn** - Visualization

---

## 📈 Next Steps

### Model Improvements
- Try **ordinal regression models** (mord, OrderedModel) designed for ordinal targets
- Experiment with **CatBoost** or **TabNet** for additional diversity
- Implement **pseudo-labeling** using test set predictions

### Feature Engineering
- **Clustering-based features** to capture wine style groups
- **Target encoding** for categorical features (if any)
- **Interaction features** between key physicochemical properties

### Ensemble Enhancements
- **Multi-level stacking** with diverse meta-models
- **Bayesian optimization** for ensemble weights
- **Cross-validation** strategies tailored for time series (if applicable)

---

## Dataset Overview

The dataset contains **physicochemical properties** of wines:
- **Fixed acidity, volatile acidity, citric acid**
- **Residual sugar, chlorides, sulfur dioxide levels**  
- **Density, pH, sulphates, alcohol content**
- **Target:** Wine quality score (3-9, ordinal)

**Training:** ~4,000 samples  
**Test:** ~1,000 samples

---

## Contributing

Feel free to fork this repository and submit pull requests with improvements:
- Better feature engineering techniques
- Alternative modeling approaches
- Code optimization and refactoring

---

## 📜 License

MIT License. See `LICENSE` for details.

---

## 🙏 Acknowledgments

- **Kaggle** for hosting the competition
- **LightGBM/XGBoost teams** for excellent gradient-boosting libraries
- **Optuna** for making hyperparameter optimization accessible