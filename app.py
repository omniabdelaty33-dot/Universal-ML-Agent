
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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Universal Machine Learning Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Universal Machine Learning Agent")
st.write("Upload your dataset, analyze it, train ML models, and make predictions.")


# --------------------------------------------------
# 2. DATASET ANALYSIS
# --------------------------------------------------

def analyze_dataset(df):

    st.subheader("Dataset Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Duplicates", df.duplicated().sum())

    st.write("### Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.write("### Column Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(info_df, use_container_width=True)

    st.write("### Statistical Summary")
    st.dataframe(df.describe(include="all"), use_container_width=True)


# --------------------------------------------------
# 3. DATA CLEANING
# --------------------------------------------------

def clean_data(df, target):

    st.subheader("Data Cleaning")

    df = df.copy()

    original_rows = len(df)

    # Remove duplicate rows
    df.drop_duplicates(inplace=True)

    # Replace infinity values in numerical columns
    numeric_columns = df.select_dtypes(include=np.number).columns

    df[numeric_columns] = df[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove rows where target is missing
    df.dropna(subset=[target], inplace=True)

    removed_rows = original_rows - len(df)

    st.success(f"Removed {removed_rows} duplicate or invalid-target rows.")

    st.write("### Remaining Missing Values")
    st.dataframe(df.isnull().sum().to_frame("Missing Values"))

    st.write("### Cleaned Dataset Shape")
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

    return df


# --------------------------------------------------
# 4. DATASET EXPLORATION
# --------------------------------------------------

def explore_dataset(df):

    st.subheader("Dataset Exploration")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    st.write("### Numerical Columns")
    st.write(numeric_columns)

    st.write("### Categorical Columns")
    st.write(categorical_columns)

    if categorical_columns:

        st.write("### Categorical Column Unique Values")

        for column in categorical_columns:

            st.write(f"**{column}:** {df[column].nunique()} unique values")


# --------------------------------------------------
# 5. DETECT ML PROBLEM TYPE
# --------------------------------------------------

def detect_problem_type(y):

    if (
        pd.api.types.is_object_dtype(y)
        or pd.api.types.is_categorical_dtype(y)
        or pd.api.types.is_bool_dtype(y)
        or y.nunique() <= 20
    ):

        return "classification"

    return "regression"


# --------------------------------------------------
# 6. CREATE PREPROCESSOR
# --------------------------------------------------

def create_preprocessor(X):

    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


# --------------------------------------------------
# 7. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

def train_models(df, target, selected_task):

    st.subheader("Model Training")

    X = df.drop(columns=[target])
    y = df[target]

    # Select problem type
    if selected_task == "Automatic Detection":

        problem_type = detect_problem_type(y)

    else:

        problem_type = selected_task.lower()

    st.info(f"Selected ML Task: {problem_type.capitalize()}")

    if X.empty:
        st.error("No feature columns are available for training.")
        return None, None, None

    if len(df) < 4:
        st.error("The dataset needs at least 4 rows for model training.")
        return None, None, None

    # Split dataset
    stratify_data = None

    if problem_type == "classification":

        if y.nunique() < 2:
            st.error("Classification requires at least two target classes.")
            return None, None, None

        if y.value_counts().min() >= 2:
            stratify_data = y

    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify_data
        )

    except ValueError as e:

        st.error(f"Could not split the dataset: {e}")
        return None, None, None

    preprocessor = create_preprocessor(X)

    # Define models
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

    # Train and evaluate each model
    for model_name, model in models.items():

        try:

            pipeline = Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ])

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

                rmse = np.sqrt(
                    mean_squared_error(
                        y_test,
                        predictions
                    )
                )

                r2 = r2_score(
                    y_test,
                    predictions
                )

                results.append({

                    "Model": model_name,
                    "RMSE": rmse,
                    "R2 Score": r2

                })

        except Exception as e:

            st.warning(f"{model_name} could not be trained: {e}")

    if not results:

        st.error("No models were successfully trained.")
        return None, None, None

    # --------------------------------------------------
    # MODEL EVALUATION TABLE
    # --------------------------------------------------

    st.subheader("Model Evaluation")

    results_df = pd.DataFrame(results)

    st.dataframe(
        results_df,
        use_container_width=True
    )

    # Select best model
    if problem_type == "classification":

        best_model_name = max(
            results,
            key=lambda x: x["Accuracy"]
        )["Model"]

    else:

        best_model_name = min(
            results,
            key=lambda x: x["RMSE"]
        )["Model"]

    best_model = trained_models[best_model_name]

    st.success(f"Best Model: {best_model_name}")

    return best_model, X, problem_type


# --------------------------------------------------
# 8. MAKE PREDICTIONS
# --------------------------------------------------

def make_prediction(model, X, problem_type):

    st.subheader("Make a Prediction")

    # Manual prediction
    st.write("### Manual Prediction")

    with st.form("manual_prediction_form"):

        input_data = {}

        for column in X.columns:

            if pd.api.types.is_numeric_dtype(X[column]):

                default_value = float(
                    X[column].median()
                )

                input_data[column] = st.number_input(
                    column,
                    value=default_value,
                    key=f"manual_{column}"
                )

            else:

                options = X[column].dropna().unique().tolist()

                if options:

                    input_data[column] = st.selectbox(
                        column,
                        options,
                        key=f"manual_{column}"
                    )

                else:

                    input_data[column] = st.text_input(
                        column,
                        key=f"manual_{column}"
                    )

        manual_submit = st.form_submit_button(
            "Predict"
        )

    if manual_submit:

        input_df = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        prediction = model.predict(input_df)

        st.success(f"Prediction: {prediction[0]}")

    # Upload new data for batch prediction
    st.divider()

    st.write("### Upload New Data for Prediction")

    uploaded_prediction_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx"],
        key="prediction_file"
    )

    if uploaded_prediction_file is not None:

        try:

            if uploaded_prediction_file.name.endswith(".csv"):

                new_data = pd.read_csv(
                    uploaded_prediction_file
                )

            else:

                new_data = pd.read_excel(
                    uploaded_prediction_file
                )

            st.write("### Uploaded Data Preview")

            st.dataframe(
                new_data.head(),
                use_container_width=True
            )

            # Check required columns
            missing_columns = [
                column for column in X.columns
                if column not in new_data.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            else:

                if st.button("Generate Predictions"):

                    prediction_data = new_data[X.columns]

                    predictions = model.predict(
                        prediction_data
                    )

                    new_data["Predicted Result"] = predictions

                    st.success("Predictions generated successfully!")

                    st.write("### Prediction Results")

                    st.dataframe(
                        new_data,
                        use_container_width=True
                    )

                    # Download predictions
                    csv_data = new_data.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Predictions",
                        data=csv_data,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Error processing uploaded file: {e}")


# --------------------------------------------------
# 9. MAIN APPLICATION
# --------------------------------------------------

def main():

    st.sidebar.title("Navigation")

    st.sidebar.write(
        "Universal Machine Learning Agent"
    )

    st.header("Upload Your Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.endswith(".csv"):

                df = pd.read_csv(uploaded_file)

            else:

                df = pd.read_excel(uploaded_file)

            st.success("Dataset uploaded successfully!")

            # Dataset analysis
            analyze_dataset(df)

            # Dataset exploration
            explore_dataset(df)

            # Select target column
            st.subheader("Select Target Column")

            target = st.selectbox(
                "Choose the column you want to predict",
                df.columns
            )

            # Select ML task
            st.subheader("Select Machine Learning Task")

            selected_task = st.selectbox(
                "Choose the ML task",
                [
                    "Automatic Detection",
                    "Classification",
                    "Regression"
                ]
            )

            # Train models
            if st.button("Clean Data and Train Models"):

                cleaned_df = clean_data(
                    df,
                    target
                )

                best_model, X, problem_type = train_models(
                    cleaned_df,
                    target,
                    selected_task
                )

                if best_model is not None:

                    st.session_state["model"] = best_model
                    st.session_state["X"] = X
                    st.session_state["problem_type"] = problem_type

                    st.success("Model training completed!")

            # Prediction section
            if "model" in st.session_state:

                st.divider()

                make_prediction(
                    st.session_state["model"],
                    st.session_state["X"],
                    st.session_state["problem_type"]
                )

        except Exception as e:

            st.error(f"An error occurred: {e}")


# --------------------------------------------------
# 10. RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    main()
