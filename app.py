
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    mean_absolute_error,
    r2_score
)

st.set_page_config(
    page_title="Universal ML Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Universal ML Agent")
st.write("Upload your dataset and let AI build machine learning models automatically.")

st.divider()

# 1. Upload dataset
st.subheader("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("2. Dataset Preview")
        st.dataframe(df.head())

        col1, col2 = st.columns(2)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])

        # 2. Target selection
        st.subheader("3. Select Target Column")

        target = st.selectbox(
            "Choose the column you want to predict:",
            df.columns
        )

        # 3. Problem type selection
        problem_type = st.selectbox(
            "Choose the problem type:",
            ["Automatic Detection", "Classification", "Regression"]
        )

        if problem_type == "Automatic Detection":
            if (
                df[target].dtype == "object"
                or df[target].dtype.name == "category"
                or df[target].dtype == "bool"
                or df[target].nunique() <= 10
            ):
                detected_type = "Classification"
            else:
                detected_type = "Regression"
        else:
            detected_type = problem_type

        st.info(f"Detected Problem Type: {detected_type}")

        # 4. Train models
        if st.button("🚀 Train Models"):

            if df.shape[0] < 5:
                st.error("Please upload a dataset containing at least 5 rows.")

            elif df[target].nunique() < 2:
                st.error("The target column must contain at least 2 different values.")

            else:
                try:
                    # Remove rows with missing target
                    clean_df = df.dropna(subset=[target]).copy()

                    X = clean_df.drop(columns=[target])
                    y = clean_df[target]

                    if X.shape[1] == 0:
                        st.error("Please provide at least one feature column.")

                    else:
                        # Detect feature types
                        numerical_columns = X.select_dtypes(
                            include=np.number
                        ).columns.tolist()

                        categorical_columns = X.select_dtypes(
                            include=["object", "category", "bool"]
                        ).columns.tolist()

                        # Remove unsupported column types
                        supported_columns = (
                            numerical_columns + categorical_columns
                        )
                        X = X[supported_columns]

                        if X.shape[1] == 0:
                            st.error("No supported feature columns found.")

                        else:
                            # Split data
                            X_train, X_test, y_train, y_test = train_test_split(
                                X,
                                y,
                                test_size=0.2,
                                random_state=42
                            )

                            # Preprocessing
                            numerical_pipeline = Pipeline([
                                ("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())
                            ])

                            categorical_pipeline = Pipeline([
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                ("encoder", OneHotEncoder(handle_unknown="ignore"))
                            ])

                            transformers = []

                            if numerical_columns:
                                transformers.append(
                                    ("num", numerical_pipeline, numerical_columns)
                                )

                            if categorical_columns:
                                transformers.append(
                                    ("cat", categorical_pipeline, categorical_columns)
                                )

                            preprocessor = ColumnTransformer(
                                transformers=transformers
                            )

                            # Choose models
                            if detected_type == "Classification":
                                models = {
                                    "Logistic Regression": LogisticRegression(max_iter=1000),
                                    "Decision Tree": DecisionTreeClassifier(random_state=42),
                                    "Random Forest": RandomForestClassifier(random_state=42)
                                }
                            else:
                                models = {
                                    "Linear Regression": LinearRegression(),
                                    "Decision Tree": DecisionTreeRegressor(random_state=42),
                                    "Random Forest": RandomForestRegressor(random_state=42)
                                }

                            results = []
                            trained_models = {}

                            progress = st.progress(0)

                            for i, (name, model) in enumerate(models.items()):

                                pipeline = Pipeline([
                                    ("preprocessor", preprocessor),
                                    ("model", model)
                                ])

                                pipeline.fit(X_train, y_train)
                                predictions = pipeline.predict(X_test)

                                if detected_type == "Classification":
                                    results.append({
                                        "Model": name,
                                        "Accuracy": accuracy_score(y_test, predictions),
                                        "Precision": precision_score(
                                            y_test,
                                            predictions,
                                            average="weighted",
                                            zero_division=0
                                        ),
                                        "Recall": recall_score(
                                            y_test,
                                            predictions,
                                            average="weighted",
                                            zero_division=0
                                        )
                                    })
                                else:
                                    results.append({
                                        "Model": name,
                                        "MAE": mean_absolute_error(y_test, predictions),
                                        "R2 Score": r2_score(y_test, predictions)
                                        if len(y_test) > 1 else np.nan
                                    })

                                trained_models[name] = pipeline
                                progress.progress((i + 1) / len(models))

                            # Display results
                            results_df = pd.DataFrame(results)

                            st.success("Model training completed!")

                            st.subheader("4. Model Comparison")
                            st.dataframe(results_df)

                            # Select best model
                            if detected_type == "Classification":
                                best_index = results_df["Accuracy"].idxmax()
                            else:
                                best_index = results_df["MAE"].idxmin()

                            best_name = results_df.loc[best_index, "Model"]
                            best_model = trained_models[best_name]

                            st.subheader("5. Best Model")
                            st.success(f"Best Model: {best_name}")

                            st.session_state["best_model"] = best_model
                            st.session_state["feature_columns"] = X.columns.tolist()
                            st.session_state["best_model_name"] = best_name

                            st.info(
                                "You can now use the best model to predict new records."
                            )

                except Exception as e:
                    st.error(f"An error occurred: {e}")

    except Exception as e:
        st.error(f"Could not read the uploaded file: {e}")
