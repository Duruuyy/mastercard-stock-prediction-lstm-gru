# mastercard-stock-prediction-lstm-gru
Next-day Mastercard stock price forecasting using LSTM, GRU and a naive baseline with PyTorch.
# Mastercard Stock Price Prediction with LSTM and GRU

## Project Overview

This project focuses on predicting the next-day closing price of Mastercard stock using historical closing-price data.

The main goal is to build and compare **LSTM** and **GRU** models using PyTorch.

## Dataset

The project uses the Mastercard Stock History dataset from Kaggle.

For the forecasting task, only:

* `Date`
* `Close`

columns were used.

The final analysis focuses on the **2015–2025** period.

## Workflow

The final time-series pipeline is:

**Dataset → Chronological Train/Test Split → Train-only Scaling → Sliding Window → PyTorch Tensors → LSTM / GRU → Evaluation**

A 30-day sliding window is used:

**Previous 30 Close Prices → Next-Day Close Price**

## Methodological Improvements

Several issues were identified and corrected during development.

### 1. Data Leakage

Initially, `MinMaxScaler` was fitted on the entire dataset.

This caused information from the test period to influence preprocessing.

The pipeline was corrected by:

1. Splitting the data chronologically
2. Fitting the scaler only on training data
3. Applying only `transform()` to test data

### 2. Distribution Shift

The initial 2006–2025 dataset contained a very large change in stock-price levels.

The model was trained mostly on lower historical prices but had to predict much higher prices during the test period.

Because this caused strong underprediction, the final analysis was focused on the more recent **2015–2025** period.

### 3. Validation-Based Hyperparameter Tuning

Initially, hyperparameters were adjusted by observing test results.

This was corrected by creating a chronological validation set.

The final methodology became:

**Train → Validation → Test**

* Train: model training
* Validation: hyperparameter selection
* Test: final evaluation

## LSTM Model

The first baseline LSTM model was able to partially follow the stock-price trend but showed significant underprediction during high-price periods.

Hyperparameter tuning was then performed using the validation set.

The final LSTM configuration included:

* Lookback: 30
* Hidden size: 64
* Number of layers: 2
* Dropout: 0.1
* Learning rate: 0.0005
* Epochs: 150
* Optimizer: Adam
* Loss: MSELoss

The tuned model improved compared with the baseline model, although underprediction remained during high-price periods.

## GRU Model

A GRU model was then developed using the same:

* Dataset
* Preprocessing pipeline
* Sliding-window structure
* Main hyperparameters

This allowed the recurrent architectures to be compared under similar experimental conditions.

## Final Comparison

| Model | Real-Price MSE | Real-Price RMSE |
| ----- | -------------: | --------------: |
| LSTM  |        3342.05 |           57.81 |
| GRU   |         997.07 |           31.58 |

Under the same experimental conditions, **GRU produced a lower prediction error than LSTM**.

## Key Findings

* Correct preprocessing is critical in time-series forecasting.
* Scaling must be fitted only on training data to prevent data leakage.
* Time-series data should preserve chronological order.
* Validation data should be used for hyperparameter tuning instead of the test set.
* Distribution shift strongly affected predictions during high-price periods.
* GRU performed better than LSTM under the experimental conditions used in this project.

## Technologies

* Python
* PyTorch
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Google Colab

## Repository Structure

```text
mastercard-stock-prediction-lstm-gru/
├── README.md
├── Mastercard_LSTM_Prediction.ipynb
├── Mastercard_GRU_Prediction.ipynb
└── data/
    └── Mastercard_stock_history.csv
```

## Conclusion

This project was not only an implementation of LSTM and GRU models, but also an exercise in building a correct machine-learning workflow.

During development, problems involving data leakage, temporal splitting, validation strategy and distribution shift were identified and corrected.

The final comparison showed that GRU achieved lower test error than LSTM for this Mastercard closing-price forecasting task.
