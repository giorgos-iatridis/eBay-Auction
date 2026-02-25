# eBay Sports Auction Predictive Modeling

A comprehensive machine learning project focusing on predicting outcomes for eBay sports auctions. The project applies both Regression and Classification algorithms to forecast final sale prices, auction success rates, and comparative market performance.

## 📊 Project Objectives
The analysis is divided into three main predictive tasks:
1. **Price Forecasting (Regression):** Predicting the final sale price (`price`) for auctions that successfully resulted in a sale.
2. **Conversion Prediction (Classification):** Predicting whether an active auction will result in a sale (`hasSold`).
3. **Market Performance (Classification):** Predicting if a sold item's final price was strictly greater than the average historical sale price of that specific product category.

## ⚙️ Data Preprocessing & Feature Engineering
Before model training, the raw dataset underwent extensive preprocessing:
* **Currency Conversion:** Standardized multiple currencies into USD based on specific exchange rates.
* **Missing Value Handling:** Handled missing values in structural features (e.g., `Subtitle`, `soldDate`).
* **Encoding:** Applied Label Encoding for binary/ordinal categorical variables and One-Hot Encoding for nominal variables.
* **Feature Scaling:** Applied `StandardScaler` to continuous variables for distance-based algorithms (SVMs).

## 🧠 Models & Tech Stack
* **Language:** Python
* **Libraries:** Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
* **Regression Algorithms:** Linear Regression, Decision Tree Regressor, Random Forest Regressor, Support Vector Regressor (SVR).
* **Classification Algorithms:** Logistic Regression, Decision Tree Classifier, Random Forest Classifier, Support Vector Classifier (SVC).
* **Optimization:** Extensive hyperparameter tuning using `GridSearchCV` across all models.

## 📂 Repository Structure
* `notebooks/1_regression_price.ipynb`: Code for the sale price prediction pipeline.
* `notebooks/2_classification_hasSold.ipynb`: Code for predicting auction conversions.
* `notebooks/3_classification_above_average.ipynb`: Code for market performance classification.
* `report/ebay_predictions_report.pdf`: Detailed documentation, mathematical background, and metric evaluation (RMSE, R², Accuracy, F1-Score).
