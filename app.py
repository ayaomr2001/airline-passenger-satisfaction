import streamlit as st
import pandas as pd
st.set_page_config(page_title="Airline Passenger Satisfaction",page_icon="✈️",layout="wide")
st.title("✈️ Airline Passenger Satisfaction")
st.write("Data Preparation & Engineering Dashboard")
df = pd.read_csv("airline_features.csv")
st.success("Dataset loaded successfully!")
st.subheader("Dataset Overview")
col1, col2 = st.columns(2)
with col1:
  st.metric("Total Passengers", df.shape[0])
with col2:
    st.metric("Total Columns", df.shape[1])
st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)
