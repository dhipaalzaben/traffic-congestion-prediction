# Traffic Volume Prediction Based on Weather

## Project Overview
This project uses the Metro Interstate Traffic Volume dataset to estimate traffic volume using weather conditions and time-related features. It also classifies traffic congestion into three categories: Low, Medium, and High.

The project includes two machine-learning tasks:
- **Regression:** estimates the numerical traffic volume.
- **Classification:** predicts the congestion category.

> Note: The model uses weather and time information recorded at the same timestamp as the traffic volume. Therefore, this project estimates traffic volume from the available conditions; it is not a future-time forecasting system.

## Dataset
- **Dataset:** Metro Interstate Traffic Volume
- **File:** `data/Metro_Interstate_Traffic_Volume.csv.gz`
- **Rows:** 48,204
- **Original columns:** 9

The `holiday` column's missing values are filled with the text value `None` during preprocessing. The date-time column is converted to datetime format, and two features are extracted:
- `hour`: hour of the day
- `day_of_week`: day of the week

## Features
The models use the following input features:
- `temp`
- `rain_1h`
- `snow_1h`
- `clouds_all`
- `hour`
- `day_of_week`
- `holiday`
- `weather_main`

Categorical features are converted to numerical indicator columns using one-hot encoding with `drop_first=True`.

## Congestion Classes
Traffic volume is converted into three classes using these thresholds:
- **Low:** traffic volume below 2,500
- **Medium:** traffic volume from 2,500 up to (but not including) 5,000
- **High:** traffic volume of 5,000 or more

These thresholds are project-defined categories.

## Machine-Learning Models
Both tasks use Random Forest models with 100 trees and `random_state=42`.

### Regression
- Model: `RandomForestRegressor`
- Evaluation metrics: MSE, RMSE, and R-squared (R²)

### Classification
- Model: `RandomForestClassifier`
- Evaluation metrics: confusion matrix, accuracy, weighted precision, weighted recall, weighted F1-score, and weighted multiclass ROC-AUC using one-vs-rest (OvR).

## Train-Test Split
The data is sorted by `date_time` before splitting. The first 80% is used for training and the last 20% for testing. This chronological split is intended to evaluate the models on a later period rather than randomly mixing earlier and later observations.

## Results
The following results were obtained with the current code and chronological 80/20 split.

### Regression
| Metric | Result |
|---|---:|
| MSE | 305,867.38 |
| RMSE | 553.05 |
| R² | 0.9210 |

### Classification
| Metric | Result |
|---|---:|
| Accuracy | 0.8678 |
| Weighted Precision | 0.8691 |
| Weighted Recall | 0.8678 |
| Weighted F1-score | 0.8682 |
| Weighted ROC-AUC (OvR) | 0.9585 |

## Project Structure
```text
traffic_congestion_prediction/
├── data/
│   └── Metro_Interstate_Traffic_Volume.csv.gz
├── main.py
├── README.md
└── requirements.txt
```

## Installation and Running
1. Install Python (Python 3.10 or newer is recommended).
2. Open a terminal in the project folder.
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the project:

   ```bash
   python main.py
   ```

The script prints dataset information, congestion distribution, regression and classification evaluation metrics, and feature importances.

## Notes
- Run `main.py` from the project root folder so the relative dataset path works.
- The `hour` feature has the highest feature importance in the current models. Feature importance describes how the model uses features; it does not prove that a feature causes changes in traffic volume.
