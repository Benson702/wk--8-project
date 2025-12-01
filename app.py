import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import io

st.set_page_config(page_title="Health Monitor — Real-Time Demo", layout="wide")
st.title("Health Monitor — Wearable Data Anomaly Detection & Recommendations")

st.markdown("""
This app analyzes a wearable fitness dataset (steps, sleep, mood, heart rate, workouts) and detects anomalies using IsolationForest.
Upload your CSV (format: contains columns like `user_id,date,steps,calories_b,distance_km,active_minutes,sleep_hours,heart_rate,workout_type,weather,location,mood`)
or click **Use example** to test with synthetic data.
""")

# Sidebar options
st.sidebar.header("Data / Settings")
uploaded_file = st.sidebar.file_uploader("Upload fitness CSV", type=["csv"])
use_example = st.sidebar.checkbox("Use example synthetic data", value=False)
contamination = st.sidebar.slider("Anomaly contamination (est.)", min_value=0.001, max_value=0.2, value=0.05, step=0.001)
run_detection = st.sidebar.button("Run Anomaly Detection")

# Helper: generate synthetic example if requested
def generate_example_df(n_days=30, users=3):
    rng = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")
    rows = []
    for u in range(1, users+1):
        base_hr = 60 + np.random.randint(-5,6)
        for d in rng:
            steps = int(np.clip(np.random.normal(8000, 3000), 0, 40000))
            calories_b = int(1800 + steps*0.03 + np.random.normal(0,50))
            distance_km = round(steps/1300,2)
            active_minutes = int(np.clip(steps/100,0,400))
            sleep_hours = round(np.clip(np.random.normal(7,1.2), 3, 10),2)
            heart_rate = int(np.clip(base_hr + (active_minutes/30) + np.random.normal(0,4), 40, 160))
            mood = np.random.choice(["Happy","Neutral","Tired","Stressed"])
            workout_type = np.random.choice(["Walking","Running","Cycling","None","Gym"])
            weather = np.random.choice(["Clear","Rain","Snow","Fog"])
            location = np.random.choice(["Home","Park","Office"])
            rows.append({
                "user_id": f"user_{u}",
                "date": d.strftime("%Y-%m-%d"),
                "steps": steps,
                "calories_b": calories_b,
                "distance_km": distance_km,
                "active_minutes": active_minutes,
                "sleep_hours": sleep_hours,
                "heart_rate": heart_rate,
                "workout_type": workout_type,
                "weather": weather,
                "location": location,
                "mood": mood
            })
    return pd.DataFrame(rows)

# Load data
df = None
if uploaded_file is not None:
    try:
        df = pd.read_csv(fitness_tracker_dataset:=uploaded_file)
        st.success("Uploaded dataset loaded.")
    except Exception as e:
        st.error(f"Failed to read uploaded CSV: {e}")

if use_example and df is None:
    df = generate_example_df(n_days=60, users=4)
    st.info("Using generated example dataset.")

if df is None:
    st.warning("No data loaded yet — upload a CSV or enable 'Use example' in the sidebar.")
    st.stop()

# Basic cleaning & previews
st.subheader("Data preview")
# convert date
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
else:
    st.error("CSV must contain a 'date' column. Please upload correct file.")
    st.stop()

st.dataframe(df.head(50))

# Ask user to pick a user_id to analyze
user_list = df["user_id"].unique().tolist() if "user_id" in df.columns else ["all"]
selected_user = st.selectbox("Select user to analyze", options=user_list)

if selected_user != "all":
    df_user = df[df["user_id"] == selected_user].copy()
else:
    df_user = df.copy()

# Ensure numeric columns exist and fillna
numeric_cols = ["steps","calories_b","distance_km","active_minutes","sleep_hours","heart_rate"]
present_num_cols = [c for c in numeric_cols if c in df_user.columns]
if not present_num_cols:
    st.error(f"No numeric health columns found. Expected one of: {numeric_cols}")
    st.stop()

df_user[present_num_cols] = df_user[present_num_cols].apply(pd.to_numeric, errors="coerce")
df_user[present_num_cols] = df_user[present_num_cols].fillna(df_user[present_num_cols].median())

st.subheader("Time series overview")
# Simple line charts
cols_to_plot = present_num_cols
fig, axes = plt.subplots(len(cols_to_plot), 1, figsize=(10, 2.5*len(cols_to_plot)), sharex=True)
for ax, col in zip(axes, cols_to_plot):
    ax.plot(df_user["date"], df_user[col], marker='o', linewidth=1)
    ax.set_ylabel(col)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("date")
st.pyplot(fig)

# Run anomaly detection when button clicked
if run_detection:
    st.subheader("Anomaly detection — IsolationForest (unsupervised)")

    # Feature engineering: use rolling means and deltas to capture dynamics
    feat_df = df_user.sort_values("date").copy()
    feat_df = feat_df.reset_index(drop=True)
    # Add rolling features if enough rows
    for col in present_num_cols:
        feat_df[f"{col}_ma3"] = feat_df[col].rolling(3, min_periods=1).mean()
        feat_df[f"{col}_ma7"] = feat_df[col].rolling(7, min_periods=1).mean()
        feat_df[f"{col}_delta1"] = feat_df[col].diff().fillna(0)

    feature_cols = [c for c in feat_df.columns if any(s in c for s in present_num_cols) and ("ma" in c or "delta" in c)]
    if not feature_cols:
        st.error("No feature columns available for anomaly detection.")
    else:
        X = feat_df[feature_cols].fillna(0).values
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        clf = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
        preds = clf.fit_predict(Xs)  # -1 anomaly, 1 normal
        scores = clf.decision_function(Xs)
        feat_df["anomaly_flag"] = (preds == -1).astype(int)
        feat_df["anomaly_score"] = scores

        n_anom = int(feat_df["anomaly_flag"].sum())
        st.write(f"Detected {n_anom} anomalous records out of {len(feat_df)}")

        # Show anomalies table
        anom_tbl = feat_df[feat_df["anomaly_flag"]==1][["date"] + present_num_cols + ["anomaly_score"]]
        st.subheader("Anomalous records")
        st.dataframe(anom_tbl.sort_values("date", ascending=False))

        # Plot with anomalies highlighted for heart_rate and sleep_hours (if present)
        for col in ["heart_rate","sleep_hours"]:
            if col in feat_df.columns:
                fig, ax = plt.subplots(figsize=(10,3))
                ax.plot(feat_df["date"], feat_df[col], label=col)
                ax.scatter(feat_df.loc[feat_df["anomaly_flag"]==1,"date"],
                           feat_df.loc[feat_df["anomaly_flag"]==1,col],
                           color="red", label="anomaly")
                ax.set_title(f"{col} with anomalies highlighted")
                ax.set_xlabel("date")
                ax.set_ylabel(col)
                ax.legend()
                st.pyplot(fig)

        # Simple rule-based urgent alerts
        st.subheader("Urgent Alerts (rule-based)")
        alerts = []
        for _, row in feat_df.iterrows():
            if row.get("heart_rate", 0) > 130 and row.get("active_minutes",0) < 10:
                alerts.append((row["date"], "High resting heart rate >130 bpm — seek medical attention if symptomatic."))
            if row.get("sleep_hours",0) < 4 and row.get("mood","") in ["Stressed","Tired"]:
                alerts.append((row["date"], "Severe sleep deprivation and high stress — suggest rest and consult if persistent."))
            if row.get("spo2", 100) < 90:  # if spo2 present
                alerts.append((row["date"], "Low SpO2 detected (<90%). Consider urgent care."))

        if alerts:
            for dt, msg in alerts:
                st.error(f"{dt.date() if hasattr(dt,'date') else dt} — {msg}")
        else:
            st.success("No urgent rule-based alerts found.")

        # Generate personalized recommendations for anomalous days
        st.subheader("Personalized Recommendations (for anomalous days)")
        recs = []
        for _, row in feat_df[feat_df["anomaly_flag"]==1].iterrows():
            rec = []
            if row.get("heart_rate",0) > 110:
                rec.append("High heart rate — rest and retake measurement in 5 minutes.")
            if row.get("sleep_hours",0) < 6:
                rec.append("Sleep low — prioritize 7-8 hours next nights; reduce caffeine.")
            if row.get("steps",0) < 3000:
                rec.append("Low activity — aim for a 20-30 min walk.")
            if len(rec)>0:
                recs.append({"date": row["date"], "recommendations":" | ".join(rec)})

        if recs:
            st.table(pd.DataFrame(recs))
        else:
            st.info("No personalized recommendations generated (no anomalies).")

        # Offer download of results
        out_df = feat_df.copy()
        csv = out_df.to_csv(index=False)
        st.download_button("Download results (CSV)", data=csv, file_name="health_anomaly_results.csv", mime="text/csv")

st.markdown("---")
st.caption("This demo is for educational purposes. Not a medical device. Always consult a healthcare professional for medical advice.")
