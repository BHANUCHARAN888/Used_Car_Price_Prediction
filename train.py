
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
DATA_PATH = "data/raw/Car details v3.csv"
MODEL_PATH = "models/best_model.joblib"

df = pd.read_csv(DATA_PATH)

# 2. Remove duplicates
df = df.drop_duplicates().reset_index(drop=True)

# 3. Extract mileage unit
df["mileage_unit"] = df["mileage"].str.extract(r"(kmpl|km/kg)")

# 4. Convert numerical columns
for col in ["mileage", "engine", "max_power"]:
    df[col] = pd.to_numeric(
        df[col].str.extract(r"(\d+\.?\d*)")[0],
        errors="coerce"
    )

df["seats"] = pd.to_numeric(df["seats"], errors="coerce")

# 5. Extract brand and remove unused columns
df["brand"] = df["name"].str.split().str[0]

df = df.drop(columns=["name", "torque"])

# 6. Separate features and target
X = df.drop(columns=["selling_price"])
y = df["selling_price"]

# 7. Identify feature types
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

# 8. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 9. Build preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# 10. Build Random Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# 11. Train model
model.fit(X_train, y_train)

# 12. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("Model Evaluation")
print("----------------")
print(f"MAE:  ₹{mae:,.2f}")
print(f"RMSE: ₹{rmse:,.2f}")
print(f"R2:   {r2:.4f}")

# 13. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, MODEL_PATH)

print(f"\nModel saved successfully: {MODEL_PATH}")
