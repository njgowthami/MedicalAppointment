import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="Medical Appointment Dashboard",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Medical Appointment No-Show Prediction")

# ----------------------------
# Load Dataset
# ----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/Medical_appointment_data.csv")

df = load_data()

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/no_show_model.pkl")

model = load_model()

# ----------------------------
# KPIs
# ----------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Appointments", len(df))

with col2:
    st.metric("Cities", df["place"].nunique())

with col3:
    st.metric("Specialties", df["specialty"].nunique())

with col4:
    rate = (df["no_show"] == "yes").mean() * 100
    st.metric("No Show Rate", f"{rate:.2f}%")

st.divider()

# ----------------------------
# Charts
# ----------------------------

col1, col2 = st.columns(2)

with col1:
    st.subheader("Appointments by Gender")
    st.bar_chart(df["gender"].value_counts())

with col2:
    st.subheader("Appointments by Shift")
    st.bar_chart(df["appointment_shift"].value_counts())

col1, col2 = st.columns(2)

with col1:
    st.subheader("Top 10 Specialties")
    st.bar_chart(df["specialty"].value_counts().head(10))

with col2:
    st.subheader("Age Distribution")

    fig, ax = plt.subplots(figsize=(6,3))
    ax.hist(df["age"], bins=30)
    st.pyplot(fig)

st.divider()

# ----------------------------
# Demand Forecasting
# ----------------------------

st.divider()
st.subheader("📈 Demand Forecasting")

# Convert date once
df["appointment_date_continuous"] = pd.to_datetime(
    df["appointment_date_continuous"]
)

# Slider
forecast_days = st.slider(
    "Forecast Next Days",
    min_value=1,
    max_value=30,
    value=7
)

if st.button("Forecast Demand"):

    from sklearn.linear_model import LinearRegression
    import numpy as np

    # Daily appointments
    # Daily appointments
daily = (
    df.groupby("appointment_date_continuous")
      .size()
      .reset_index(name="Appointments")
)

daily["appointment_date_continuous"] = pd.to_datetime(
    daily["appointment_date_continuous"]
)

# Get weekday
daily["Weekday"] = daily["appointment_date_continuous"].dt.day_name()

# Average appointments by weekday
weekday_avg = (
    daily.groupby("Weekday")["Appointments"]
         .mean()
         .to_dict()
)

# Create future dates
future_dates = pd.date_range(
    start=daily["appointment_date_continuous"].max() + pd.Timedelta(days=1),
    periods=forecast_days
)

forecast = []

for date in future_dates:
    weekday = date.day_name()
    forecast.append(round(weekday_avg.get(weekday, daily["Appointments"].mean())))

forecast_df = pd.DataFrame({
    "Date": future_dates.strftime("%Y-%m-%d"),
    "Predicted Appointments": forecast
})

st.table(forecast_df)