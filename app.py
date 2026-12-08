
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


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Universal ML Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Universal ML Agent")

st.write(
    "Upload your dataset, train machine learning models, "
    "and predict new data automatically."
)

st.divider()


# =====================================
# 2. READ DATASET
# =====================================

def read_dataset(file):

    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file)

    return pd.read_excel(file)


# =====================================
# 3. CREATE PREPROCESSOR
# =====================================

def create_preprocessor(numerical_columns, categorical_columns):

    transformers = []

    if numerical_columns:

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("num", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("cat", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(transformers=transformers)


# =====================================
# 4. UPLOAD TRAINING DATA
# =====================================

st.header("1. Upload Training Dataset")

uploaded_file = st.file_uploader(
    "Choose CSV or Excel file",
    type=["csv", "xlsx", "xls"],
    key="training_file"
)


if uploaded_file is not None:

    try:

        df = read_dataset(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        col1, col2 = st.columns(2)

        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])

        # Target selection
        st.subheader("2. Select Target Column")

        target = st.selectbox(
            "Choose the column you want to predict:",
            df.columns
        )

        # Problem type selection
        problem_type = st.selectbox(
            "Select Problem Type:",
            [
                "Automatic Detection",
                "Classification",
                "Regression"
            ]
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

        st.info(f"Problem Type: {detected_type}")

        # =====================================
        # 5. TRAIN MODELS
        # =====================================

        if st.button("🚀 Train Models"):

            try:

                clean_df = df.dropna(subset=[target]).copy()

                if detected_type == "Regression":

                    clean_df[target] = pd.to_numeric(
                        clean_df[target],
                        errors="coerce"
                    )

                    clean_df = clean_df.dropna(subset=[target])

                X = clean_df.drop(columns=[target])
                y = clean_df[target]

                # Detect feature types
                numerical_columns = X.select_dtypes(
                    include=np.number
                ).columns.tolist()

                categorical_columns = X.select_dtypes(
                    include=["object", "category", "bool"]
                ).columns.tolist()

                supported_columns = (
                    numerical_columns + categorical_columns
                )

                X = X[supported_columns]

                # Remove completely empty columns
                X = X.dropna(axis=1, how="all")

                numerical_columns = [
                    c for c in numerical_columns if c in X.columns
                ]

                categorical_columns = [
                    c for c in categorical_columns if c in X.columns
                ]

                if len(X) < 5:

                    st.error(
                        "Dataset must contain at least 5 valid rows."
                    )

                elif X.shape[1] == 0:

                    st.error("No usable feature columns found.")

                elif y.nunique() < 2:

                    st.error(
                        "Target must contain at least 2 different values."
                    )

                elif (
                    detected_type == "Classification"
                    and y.value_counts().min() < 2
                ):

                    st.error(
                        "Each target class needs at least 2 records."
                    )

                else:

                    # Split data
                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.2,
                        random_state=42
                    )

                    if (
                        detected_type == "Classification"
                        and y_train.nunique() < 2
                    ):

                        st.error(
                            "Training data contains only one target class. "
                            "Please use a larger dataset."
                        )

                    else:

                        # Select models
                        if detected_type == "Classification":

                            models = {
                                "Logistic Regression":
                                    LogisticRegression(max_iter=1000),

                                "Decision Tree":
                                    DecisionTreeClassifier(random_state=42),

                                "Random Forest":
                                    RandomForestClassifier(random_state=42)
                            }

                        else:

                            models = {
                                "Linear Regression":
                                    LinearRegression(),

                                "Decision Tree":
                                    DecisionTreeRegressor(random_state=42),

                                "Random Forest":
                                    RandomForestRegressor(random_state=42)
                            }

                        results = []
                        trained_models = {}

                        progress = st.progress(0)

                        for i, (name, model) in enumerate(models.items()):

                            try:

                                pipeline = Pipeline([
                                    (
                                        "preprocessor",
                                        create_preprocessor(
                                            numerical_columns,
                                            categorical_columns
                                        )
                                    ),
                                    ("model", model)
                                ])

                                pipeline.fit(X_train, y_train)

                                predictions = pipeline.predict(X_test)

                                if detected_type == "Classification":

                                    result = {
                                        "Model": name,

                                        "Accuracy": accuracy_score(
                                            y_test,
                                            predictions
                                        ),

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
                                    }

                                else:

                                    result = {
                                        "Model": name,

                                        "MAE": mean_absolute_error(
                                            y_test,
                                            predictions
                                        ),

                                        "R2 Score": (
                                            r2_score(y_test, predictions)
                                            if len(y_test) > 1
                                            else np.nan
                                        )
                                    }

                                results.append(result)
                                trained_models[name] = pipeline

                            except Exception as model_error:

                                st.warning(
                                    f"{name} could not be trained: "
                                    f"{model_error}"
                                )

                            progress.progress((i + 1) / len(models))

                        # Display results
                        if trained_models:

                            results_df = pd.DataFrame(results)

                            st.success(
                                "Training completed successfully!"
                            )

                            st.subheader("3. Model Comparison")
                            st.dataframe(results_df)

                            # Select best model
                            if detected_type == "Classification":

                                best_index = results_df[
                                    "Accuracy"
                                ].idxmax()

                            else:

                                best_index = results_df[
                                    "MAE"
                                ].idxmin()

                            best_name = results_df.loc[
                                best_index,
                                "Model"
                            ]

                            best_model = trained_models[best_name]

                            st.subheader("4. Best Model")

                            st.success(f"Best Model: {best_name}")

                            # Save model in session
                            st.session_state["best_model"] = best_model

                            st.session_state["feature_columns"] = (
                                X.columns.tolist()
                            )

                            st.session_state["feature_data"] = X.copy()

                            st.session_state["problem_type"] = (
                                detected_type
                            )

                            st.session_state["target_name"] = target

                            st.session_state["training_file_id"] = (
                                uploaded_file.name,
                                uploaded_file.size
                            )

                            st.session_state["best_model_name"] = best_name

                            st.info(
                                "Your model is ready to predict new data!"
                            )

                        else:

                            st.error(
                                "No model could be trained. "
                                "Please check your dataset."
                            )

            except Exception as e:

                st.error(f"Training error: {e}")

    except Exception as e:

        st.error(f"Could not read or process uploaded file: {e}")


# =====================================
# 6. PREDICTION SECTION
# =====================================

if (
    "best_model" in st.session_state
    and uploaded_file is not None
    and st.session_state.get("training_file_id")
    == (uploaded_file.name, uploaded_file.size)
):

    st.divider()

    st.header("5. Predict New Data")

    st.write(
        "Enter new values or upload another dataset "
        "to get predictions using your trained model."
    )

    best_model = st.session_state["best_model"]

    feature_columns = st.session_state["feature_columns"]

    feature_data = st.session_state["feature_data"]

    # =====================================
    # 7. MANUAL PREDICTION
    # =====================================

    st.subheader("Option 1: Enter New Data Manually")

    with st.form("manual_prediction_form"):

        new_values = {}

        cols = st.columns(2)

        for i, column in enumerate(feature_columns):

            with cols[i % 2]:

                if pd.api.types.is_numeric_dtype(
                    feature_data[column]
                ):

                    default_value = float(
                        feature_data[column].median()
                    )

                    new_values[column] = st.number_input(
                        column,
                        value=default_value,
                        key=f"manual_{column}"
                    )

                else:

                    available_values = (
                        feature_data[column]
                        .dropna()
                        .unique()
                        .tolist()
                    )

                    if available_values:

                        new_values[column] = st.selectbox(
                            column,
                            available_values,
                            key=f"manual_{column}"
                        )

                    else:

                        new_values[column] = st.text_input(
                            column,
                            key=f"manual_{column}"
                        )

        predict_button = st.form_submit_button("🔮 Predict")

    if predict_button:

        new_data = pd.DataFrame(
            [new_values],
            columns=feature_columns
        )

        prediction = best_model.predict(new_data)

        st.success(f"Prediction: {prediction[0]}")

    # =====================================
    # 8. BATCH PREDICTION
    # =====================================

    st.divider()

    st.subheader("Option 2: Upload New Dataset")

    prediction_file = st.file_uploader(
        "Upload a new CSV or Excel file without the target column",
        type=["csv", "xlsx", "xls"],
        key="prediction_file"
    )

    if prediction_file is not None:

        try:

            new_df = read_dataset(prediction_file)

            st.write("New Dataset Preview")
            st.dataframe(new_df.head())

            missing_columns = [
                c for c in feature_columns
                if c not in new_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            else:

                new_df = new_df[feature_columns]

                if st.button("🔮 Predict All Rows"):

                    predictions = best_model.predict(new_df)

                    output_df = new_df.copy()

                    output_df[
                        st.session_state["target_name"] + "_Prediction"
                    ] = predictions

                    st.success("Predictions completed!")

                    st.dataframe(output_df)

                    csv = output_df.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "⬇️ Download Predictions",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Prediction error: {e}")
