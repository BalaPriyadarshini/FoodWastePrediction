import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv(r"Cleaned_Global_food_wastage_dataset.csv")

# ---- Model 1: Total Waste (Random Forest) ----
X_waste = pd.get_dummies(df.drop(columns=["Total Waste (Tons)"]))  # keep 'Economic Loss' as feature
y_waste = df["Total Waste (Tons)"]

Xw_train, Xw_test, yw_train, yw_test = train_test_split(X_waste, y_waste, test_size=0.2, random_state=42)

scaler_waste = StandardScaler()
Xw_train_scaled = scaler_waste.fit_transform(Xw_train)
Xw_test_scaled = scaler_waste.transform(Xw_test)

rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(Xw_train_scaled, yw_train)

# ---- Model 2: Economic Loss (Linear Regression) ----
X_loss = pd.get_dummies(df.drop(columns=["Economic Loss (Million $)"]))  # keep 'Total Waste' as feature
y_loss = df["Economic Loss (Million $)"]

Xl_train, Xl_test, yl_train, yl_test = train_test_split(X_loss, y_loss, test_size=0.2, random_state=42)

scaler_loss = StandardScaler()
Xl_train_scaled = scaler_loss.fit_transform(Xl_train)
Xl_test_scaled = scaler_loss.transform(Xl_test)

lr_model = LinearRegression()
lr_model.fit(Xl_train_scaled, yl_train)

os.makedirs("models", exist_ok=True)

with open("models/total_waste_model.pkl", "wb") as f:
    pickle.dump(rf_model, f)
with open("models/total_waste_scaler.pkl", "wb") as f:
    pickle.dump(scaler_waste, f)
with open("models/total_waste_features.pkl", "wb") as f:
    pickle.dump(X_waste.columns.tolist(), f)

with open("models/economic_loss_model.pkl", "wb") as f:
    pickle.dump(lr_model, f)
with open("models/economic_loss_scaler.pkl", "wb") as f:
    pickle.dump(scaler_loss, f)
with open("models/economic_loss_features.pkl", "wb") as f:
    pickle.dump(X_loss.columns.tolist(), f)

print("Total Waste (Random Forest)")
print("  RMSE:", np.sqrt(mean_squared_error(yw_test, rf_model.predict(Xw_test_scaled))))
print("  R²:", r2_score(yw_test, rf_model.predict(Xw_test_scaled)))

print("Economic Loss (Linear Regression)")
print("  RMSE:", np.sqrt(mean_squared_error(yl_test, lr_model.predict(Xl_test_scaled))))
print("  R²:", r2_score(yl_test, lr_model.predict(Xl_test_scaled)))
