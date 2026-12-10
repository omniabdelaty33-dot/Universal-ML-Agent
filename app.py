
import pandas as pd
import numpy as np
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    mean_squared_error,
    r2_score
)


# =====================================================
# 1. DATA ANALYSIS
# =====================================================

def analyze_dataset(df):

    st.subheader("Dataset Overview")

    st.write("Number of rows:", df.shape[0])
    st.write("Number of columns:", df.shape[1])

    st.write("Column Names:")
    st.write(df.columns.tolist())

    st.write("Data Types:")
    st.write(df.dtypes)

    st.write("Missing Values:")
    st.write(df.isnull().sum())

    st.write("Duplicate Rows:")
    st.write(df.duplicated().sum())

    st.write("Statistical Summary:")
    st.write(df.describe(include="all"))


# =====================================================
# 2. DATA CLEANING
# =====================================================

def clean_data(df, target):

    df = df.copy()

    st.subheader("Data Cleaning")

    # Remove completely duplicated rows
    duplicates = df.duplicated().sum()
    df = df.drop_duplicates()

    st.write("Duplicate rows removed:", duplicates)

    # Replace infinite numerical values with missing values
    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    df[numeric_columns] = df[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    st.write("Infinite values replaced with missing values.")

    # Remove rows where the target value is missing
    missing_targets = df[target].isnull().sum()

    if missing_targets > 0:
        df = df.dropna(subset=[target])

    st.write(
        "Rows removed because target was missing:",
        missing_targets
    )

    st.write("Missing values after cleaning:")
    st.write(df.isnull().sum())

    st.write("Dataset shape after cleaning:", df.shape)

    return df


# =====================================================
# 3. EXPLORE DATASET
# =====================================================

def explore_dataset(df):

    st.subheader("Data Exploration")

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    st.write("Numerical Columns:")
    st.write(numerical_columns)

    st.write("Categorical Columns:")
    st.write(categorical_columns)

    for column in categorical_columns:

        st.write(f"Unique values in {column}:")
        st.write(df[column].nunique())


# =====================================================
# 4. DETECT PROBLEM TYPE
# =====================================================

def detect_problem_type(y):

    if (
        y.dtype == "object"
        or y.dtype.name == "category"
        or y.nunique() <= 20
    ):
        return "classification"

    return "regression"


# =====================================================
# 5. PREPROCESSING
# =====================================================

def create_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


# =====================================================
# 6. MODEL TRAINING AND EVALUATION
# =====================================================

def train_models(df, target):

    X = df.drop(columns=[target])
    y = df[target]

    problem_type = detect_problem_type(y)

    st.subheader("Machine Learning")

    st.write("Detected Problem Type:", problem_type)

    # Split data before fitting preprocessing steps
    stratify = None

    if problem_type == "classification":

        if y.value_counts().min() >= 2:
            stratify = y

    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify
        )

    except ValueError as error:

        st.error(f"Unable to split the dataset: {error}")
        return None

    preprocessor = create_preprocessor(X)

    # Select suitable models
    if problem_type == "classification":

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                random_state=42
            )
        }

    else:

        models = {
            "Linear Regression": LinearRegression(),

            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),

            "Random Forest": RandomForestRegressor(
                random_state=42
            )
        }

    results = []
    trained_models = {}

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        try:

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            trained_models[model_name] = pipeline

            if problem_type == "classification":

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                precision = precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                results.append({
                    "Model": model_name,
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall
                })

            else:

                mse = mean_squared_error(
                    y_test,
                    predictions
                )

                rmse = np.sqrt(mse)

                r2 = r2_score(
                    y_test,
                    predictions
                )

                results.append({
                    "Model": model_name,
                    "RMSE": rmse,
                    "R2 Score": r2
                })

        except Exception as error:

            st.warning(f"{model_name} failed: {error}")

    if not results:

        st.error("No models could be trained.")
        return None

    results_df = pd.DataFrame(results)

    st.subheader("Model Evaluation")
    st.dataframe(results_df)

    # Select the best model
    if problem_type == "classification":

        best_model_name = results_df.sort_values(
            by="Accuracy",
            ascending=False
        ).iloc[0]["Model"]

    else:

        best_model_name = results_df.sort_values(
            by="RMSE",
            ascending=True
        ).iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    st.success(f"Best Model: {best_model_name}")

    return best_model, X, problem_type


# =====================================================
# 7. MAKE PREDICTIONS
# =====================================================

def make_prediction(model, X, problem_type):

    st.subheader("Make a Prediction")

    st.write(
        "You can make predictions manually or upload "
        "a new dataset."
    )

    # =================================================
    # OPTION 1: MANUAL PREDICTION
    # =================================================

    st.subheader("1. Manual Prediction")

    st.write("Enter values for a new observation.")

    input_data = {}

    for column in X.columns:

        if pd.api.types.is_numeric_dtype(X[column]):

            default_value = X[column].median()

            if pd.isna(default_value):
                default_value = 0

            input_data[column] = st.number_input(
                f"{column}",
                value=float(default_value),
                key=f"manual_{column}"
            )

        else:

            options = X[column].dropna().unique().tolist()

            if options:

                input_data[column] = st.selectbox(
                    f"{column}",
                    options,
                    key=f"manual_{column}"
                )

            else:

                input_data[column] = st.text_input(
                    f"{column}",
                    key=f"manual_{column}"
                )

    if st.button("Predict Manually"):

        try:

            new_data = pd.DataFrame([input_data])

            prediction = model.predict(new_data)

            st.success("Prediction completed!")

            st.write("Predicted Result:")
            st.write(prediction[0])

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    # =================================================
    # OPTION 2: UPLOAD NEW DATASET
    # =================================================

    st.divider()

    st.subheader("2. Upload New Data")

    st.write(
        "Upload a CSV or Excel file containing new data "
        "to generate predictions for multiple rows."
    )

    uploaded_file = st.file_uploader(
        "Upload New Dataset",
        type=["csv", "xlsx"],
        key="prediction_file"
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.endswith(".csv"):

                new_df = pd.read_csv(uploaded_file)

            else:

                new_df = pd.read_excel(uploaded_file)

            st.write("Uploaded Dataset Preview:")
            st.dataframe(new_df.head())

            # Check required columns
            missing_columns = [
                column for column in X.columns
                if column not in new_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            elif new_df.empty:

                st.error("The uploaded dataset is empty.")

            else:

                # Keep the same feature columns and order
                new_df = new_df[X.columns]

                if st.button("Predict Uploaded Data"):

                    predictions = model.predict(new_df)

                    # Add predictions to uploaded dataset
                    result_df = new_df.copy()

                    result_df["Predicted Result"] = predictions

                    st.success(
                        "Predictions generated successfully!"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(result_df)

                    # Download predictions
                    csv = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Predictions as CSV",
                        data=csv,
                        file_name="prediction_results.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(
                f"Error processing uploaded file: {error}"
            )


# =====================================================
# 8. STREAMLIT APPLICATION
# =====================================================

def main():

    st.title("Universal Machine Learning Agent")

    st.write(
        "Upload a dataset to analyze, clean, preprocess, "
        "train machine-learning models, and make predictions."
    )

    # Initialize session state
    if "trained_model" not in st.session_state:
        st.session_state.trained_model = None

    if "training_features" not in st.session_state:
        st.session_state.training_features = None

    if "problem_type" not in st.session_state:
        st.session_state.problem_type = None

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel File",
        type=["csv", "xlsx"],
        key="training_file"
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.endswith(".csv"):

                df = pd.read_csv(uploaded_file)

            else:

                df = pd.read_excel(uploaded_file)

        except Exception as error:

            st.error(f"Could not read the file: {error}")
            return

        if df.empty:

            st.error("The uploaded dataset is empty.")
            return

        st.subheader("Original Dataset")
        st.dataframe(df.head())

        analyze_dataset(df)
        explore_dataset(df)

        st.subheader("Select Target Column")

        target = st.selectbox(
            "Choose the column you want to predict:",
            df.columns.tolist(),
            key="target_column"
        )

        if st.button("Clean Data and Train Models"):

            # Reset previous model
            st.session_state.trained_model = None
            st.session_state.training_features = None
            st.session_state.problem_type = None

            # Clean the dataset first
            cleaned_df = clean_data(df, target)

            if cleaned_df.empty:

                st.error("No data remains after cleaning.")

            else:

                # Train and evaluate models
                training_result = train_models(
                    cleaned_df,
                    target
                )

                if training_result is not None:

                    best_model, X, problem_type = training_result

                    # Save trained model for future predictions
                    st.session_state.trained_model = best_model
                    st.session_state.training_features = X
                    st.session_state.problem_type = problem_type

    # Display prediction tools after successful training
    if st.session_state.trained_model is not None:

        make_prediction(
            st.session_state.trained_model,
            st.session_state.training_features,
            st.session_state.problem_type
        )


if __name__ == "__main__":
    main()
