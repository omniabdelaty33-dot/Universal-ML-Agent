import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Universal ML Agent",
    page_icon="🤖",
    layout="wide"
)

# Project title
st.title("🤖 Universal ML Agent")

st.write(
    "An intelligent machine learning agent "
    "that automatically analyzes datasets and builds ML models."
)

st.divider()

# File uploader
st.subheader("1. Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    # Read dataset
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("Dataset uploaded successfully!")

    # Display dataset
    st.subheader("2. Dataset Preview")
    st.dataframe(df.head())

    # Dataset information
    st.subheader("3. Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Number of Rows", df.shape[0])

    with col2:
        st.metric("Number of Columns", df.shape[1])

    # Target selection
    st.subheader("4. Select Target Column")

    target_column = st.selectbox(
        "Choose the column you want to predict:",
        df.columns
    )

    st.write("Selected Target:", target_column)
