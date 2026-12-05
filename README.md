# Used Car Price Prediction

An end-to-end Machine Learning application that predicts the estimated resale price of used cars in Indian Rupees (INR).

Built using Python, Pandas, Scikit-learn, and Streamlit.

## Project Overview

This project uses historical used-car data to train regression models and estimate vehicle selling prices based on characteristics such as:

- Manufacturing year
- Kilometres driven
- Fuel type
- Transmission
- Engine capacity
- Maximum power
- Mileage
- Number of seats
- Seller type
- Previous ownership
- Brand

## Machine Learning Workflow

1. Data loading and exploration
2. Data cleaning and duplicate removal
3. Missing-value handling
4. Feature extraction and preprocessing
5. Train/test split
6. Baseline model development
7. Linear Regression
8. Random Forest Regression
9. Model evaluation
10. Model serialization using Joblib
11. Interactive prediction application using Streamlit

## Models Evaluated

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline | ₹275,313 | ₹468,791 | -0.002 |
| Linear Regression | ₹167,843 | ₹298,181 | 0.595 |
| Random Forest | ₹73,415 | ₹130,036 | 0.923 |

Random Forest achieved the best performance on the held-out test set.

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
used-car-price-prediction/
├── data/
│   └── raw/
├── notebooks/
│   └── model_development.ipynb
├── models/
│   └── best_model.joblib
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd used-car-price-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the Vehicle Dataset from CarDekho:

https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Place `Car details v3.csv` inside:

```text
data/raw/
```

Check the dataset licence before redistributing the original data.

### 4. Train the model

```bash
python train.py
```

### 5. Run the application

```bash
streamlit run app.py
```

## Model Evaluation

The Random Forest model achieved:

- MAE: ₹73,414.96
- RMSE: ₹130,036.22
- R²: 0.9229

These results represent performance on the held-out test split. Predictions are estimates, not guaranteed market prices.

## Limitations

- Predictions depend on the historical dataset.
- Some vehicle brands are simplified during feature extraction.
- Vehicle condition, location, insurance, and market demand are not included.
- Model performance may vary for unusual or premium vehicles.

## Future Improvements

- Hyperparameter tuning
- Cross-validation
- Improved brand and vehicle-name extraction
- Additional feature engineering
- More robust input validation
- Model monitoring and periodic retraining

## Author

Bhanu

B.Tech — Data Science

Interested in Machine Learning and Applied AI Engineering.
