import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score
import joblib
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("combined_air_quality_data.csv")

df.dropna(axis=1, how='all', inplace=True)
df.drop(columns=[col for col in ['Date', 'date', 'Timestamp', 'timestamp', 'City', 'StationId', 'StationID', 'CityId','AQI_Bucket'] if col in df.columns], inplace=True)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"🧹 Cleaned data shape: {df.shape}")

print("🔎 Head:\n", df.head())
print("\nℹ️ Info:")
df.info()
print("\n❓ Nulls:\n", df.isna().sum())
print("\n🧩 Duplicates:\n", df.duplicated().sum())
print("\n📊 Describe:\n", df.describe())

if 'AQI' in df.columns:
    plt.figure(figsize=(10,5))
    plt.hist(df['AQI'], bins=30, color='#800000')
    plt.title("Distribution of AQI")
    plt.xlabel("AQI")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()
else:
    raise ValueError("⚠️ 'AQI' column not found!")

target_col = 'AQI'
X = df.drop(columns=[target_col])
y = df[target_col]

# Label encode any categorical feature columns
for col in X.select_dtypes(include='object').columns:
   X[col] = LabelEncoder().fit_transform(X[col])
xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"🧠 Features: {X.columns.tolist()}")
print(f"📊 Train shape: {xtrain.shape}, Test shape: {xtest.shape}")

models = {
    'LinearRegression': LinearRegression(),
    'DecisionTree': DecisionTreeRegressor(random_state=42),
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
    'AdaBoost': AdaBoostRegressor(n_estimators=50, random_state=42),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=50, random_state=42),
    'KNeighbors': KNeighborsRegressor(n_neighbors=5)
}

results = {'Model':[], 'Train_R2':[], 'Test_R2':[]}

for name, model in models.items():
    model.fit(xtrain, ytrain)
    train_r2 = r2_score(ytrain, model.predict(xtrain)) * 100
    test_r2 = r2_score(ytest, model.predict(xtest)) * 100
    results['Model'].append(name)
    results['Train_R2'].append(train_r2)
    results['Test_R2'].append(test_r2)
    print(f"{name} - Train R2: {train_r2:.2f}%, Test R2: {test_r2:.2f}%")

score_df = pd.DataFrame(results)

plt.figure(figsize=(12,6))
plt.bar(score_df['Model'], score_df['Train_R2'], color='maroon', alpha=0.7, label='Train R2')
plt.bar(score_df['Model'], score_df['Test_R2'], color='orange', alpha=0.7, label='Test R2', bottom=score_df['Train_R2'])
plt.ylabel('R2 Score (%)')
plt.title('Model Training and Testing R2 Scores')
plt.legend()
plt.grid(True)
plt.show()

best_model_name = score_df.loc[score_df['Test_R2'].idxmax(), 'Model']
print(f"🏆 Best model based on Test R2: {best_model_name}")

best_model = models[best_model_name]
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(X.columns.tolist(), 'feature_columns.pkl')

plt.figure(figsize=(12,6))
plt.bar(score_df['Model'], score_df['Train_R2'], color='maroon', alpha=0.7, label='Train R2')
plt.bar(score_df['Model'], score_df['Test_R2'], color='orange', alpha=0.7, label='Test R2', bottom=score_df['Train_R2'])
plt.ylabel('R2 Score (%)')
plt.title('Model Training and Testing R2 Scores')
plt.legend()
plt.grid(True)
plt.show()

best_model_name = score_df.loc[score_df['Test_R2'].idxmax(), 'Model']
print(f"🏆 Best model based on Test R2: {best_model_name}")

best_model = models[best_model_name]
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(X.columns.tolist(), 'feature_columns.pkl')

import streamlit as st
import pandas as pd
import joblib

model = joblib.load('best_model.pkl')
feature_cols = joblib.load('feature_columns.pkl')

st.set_page_config(page_title="🌿 AQI Predictor", page_icon="🌤️", layout="centered")
st.markdown("<h1 style='text-align: center; color: #2E8B57;'>🌿 AQI Predictor 🌤️</h1>", unsafe_allow_html=True)

st.markdown("""
<style>
    .stButton>button {
        background-color: #2E8B57;
        color: white;
        font-weight: bold;
        border-radius: 12px;
    }
    .stNumberInput > div > input {
        font-size: 18px;
        color: #2E8B57;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("### 💡 Enter pollutant levels (µg/m³)")

user_input = {}
for col in feature_cols:
    label = f"🔸 {col.replace('_', ' ').title()}"
    val = st.number_input(label, format="%.2f", min_value=0.0, value=5.0, step=0.1)
    user_input[col] = val

input_df = pd.DataFrame([user_input])

if st.button("🔍 Predict AQI"):
    prediction = model.predict(input_df)[0]
    st.markdown(f"<h2 style='color: #d35400;'>✅ Predicted AQI: {prediction:.2f}</h2>", unsafe_allow_html=True)

    def classify_aqi(aqi):
        if aqi <= 50:
            return "🟢 Good"
        elif aqi <= 100:
            return "🟡 Moderate"
        elif aqi <= 150:
            return "🟠 Unhealthy for Sensitive Groups"
        elif aqi <= 200:
            return "🔴 Unhealthy"
        elif aqi <= 300:
            return "🟣 Very Unhealthy"
        else:
            return "⚫ Hazardous"

    classification = classify_aqi(prediction)

    color_map = {
        "🟢 Good": "#27ae60",
        "🟡 Moderate": "#f1c40f",
        "🟠 Unhealthy for Sensitive Groups": "#e67e22",
        "🔴 Unhealthy": "#e74c3c",
        "🟣 Very Unhealthy": "#8e44ad",
        "⚫ Hazardous": "#2c3e50"
    }

    box_color = color_map.get(classification, "#7f8c8d")
    st.markdown(f"""
    <div style="background-color: {box_color}; padding: 20px; border-radius: 10px; color: white; font-size: 24px; text-align:center;">
        Air Quality Classification: <b>{classification}</b>
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("Fill all fields and click the button to predict AQI. 🌬️")