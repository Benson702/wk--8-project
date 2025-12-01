import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("fitness_tracker_dataset.csv")

# Convert date to datetime
df["date"] = pd.to_datetime(df["date"])

# Sort by date
df = df.sort_values("date")

# Select numerical features
num_cols = ["steps", "calories_burned", "distance_km", "active_minutes",
            "sleep_hours", "heart_rate_avg"]

# Fill missing values
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Feature scaling
scaler = StandardScaler()
scaled = scaler.fit_transform(df[num_cols])

# Train Isolation Forest
model = IsolationForest(
    contamination=0.05,
    random_state=42,
    n_estimators=300,
    max_samples="auto"
)

df["anomaly"] = model.fit_predict(scaled)
df["anomaly_score"] = model.decision_function(scaled)

# Convert anomalies to binary (1 = anomaly)
df["anomaly_flag"] = df["anomaly"].apply(lambda x: 1 if x == -1 else 0)

print("Anomaly samples:")
print(df[df["anomaly_flag"] == 1].head())

# Plot heart rate with anomalies
plt.figure(figsize=(12,6))
plt.plot(df["date"], df["heart_rate_avg"], label="Heart Rate")
plt.scatter(df[df["anomaly_flag"] == 1]["date"],
            df[df["anomaly_flag"] == 1]["heart_rate_avg"],
            color="red", label="Anomaly")
plt.title("Heart Rate with Detected Anomalies")
plt.xlabel("Date")
plt.ylabel("Heart Rate (bpm)")
plt.legend()
plt.show()

# -----------------------------
# Personalized Recommendations
# -----------------------------
def generate_recommendation(row):
    recs = []

    # Heart rate issues
    if row["heart_rate_avg"] > 110:
        recs.append("High heart rate detected. Reduce physical exertion and rest.")
    elif row["heart_rate_avg"] < 50:
        recs.append("Unusually low heart rate. Monitor for dizziness or fatigue.")

    # Sleep
    if row["sleep_hours"] < 6:
        recs.append("Low sleep recorded. Aim for 7–8 hours tonight.")

    # Steps / Activity
    if row["steps"] < 3000:
        recs.append("Low activity level. Try taking a 20–30 minute walk.")
    
    # Mood-based advice
    if row["mood"] in ["Stressed", "Tired"]:
        recs.append("Mental fatigue detected. Consider relaxation or meditation.")

    if len(recs) == 0:
        return "Everything looks normal. Keep up the good habits!"
    else:
        return " | ".join(recs)

df["recommendation"] = df.apply(generate_recommendation, axis=1)

print("\nSample Recommendations:")
print(df[["date", "heart_rate_avg", "sleep_hours", "steps", "mood", "recommendation"]].head())
