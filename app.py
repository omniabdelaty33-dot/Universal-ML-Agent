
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


# --------------------------------------------------
# 1.1 MODERN UI/UX DESIGN SYSTEM
# --------------------------------------------------

st.markdown("""
<style>

/* ================================
   GLOBAL APPLICATION
================================ */

.stApp {
    background: linear-gradient(
        135deg,
        #0b1120 0%,
        #111c32 100%
    );
    color: #e5e7eb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* ================================
   TYPOGRAPHY
================================ */

h1 {
    color: #f8fafc !important;
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #e2e8f0 !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #cbd5e1;
}

/* ================================
   SIDEBAR
================================ */

[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p {
    color: #f8fafc !important;
}

/* ================================
   HEADER
================================ */

.main-header {
    background: linear-gradient(
        120deg,
        #172554,
        #312e81
    );
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #3730a3;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}

.header-label {
    font-size: 12px;
    color: #93c5fd;
    font-weight: 700;
    letter-spacing: 2px;
}

.header-title {
    color: white !important;
    font-size: 34px !important;
    font-weight: 800;
    margin: 12px 0 5px 0;
}

.header-description {
    color: #c7d2fe !important;
    font-size: 15px;
}

/* ================================
   METRIC CARDS
================================ */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #17243b,
        #1e293b
    );
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #334155;
    box-shadow: 0 5px 20px rgba(0,0,0,0.18);
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
    font-weight: 800;
}

/* ================================
   BUTTONS
================================ */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        135deg,
        #2563eb,
        #4f46e5
    );
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.5rem;
    font-weight: 700;
    transition: all 0.25s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(
        135deg,
        #1d4ed8,
        #4338ca
    );
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(37,99,235,0.3);
}

/* ================================
   FILE UPLOADER
================================ */

[data-testid="stFileUploader"] {
    background: #17243b;
    border: 1px dashed #3b82f6;
    border-radius: 14px;
    padding: 15px;
}

/* ================================
   DATAFRAMES
================================ */

[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 12px;
    overflow: hidden;
}

/* ================================
   INPUT FIELDS
================================ */

.stSelectbox > div > div,
.stNumberInput > div > div,
.stTextInput > div > div {
    background: #1e293b;
    border-radius: 9px;
}

/* ================================
   FORMS
================================ */

[data-testid="stForm"] {
    background: #17243b;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 20px;
}

/* ================================
   ALERTS
================================ */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* ================================
   EXPANDERS
================================ */

[data-testid="stExpander"] {
    background: #17243b;
    border: 1px solid #334155;
    border-radius: 12px;
}

/* ================================
   DIVIDERS
================================ */

hr {
    border-color: #334155;
}

/* ================================
   RESPONSIVE DESIGN
================================ */

@media (max-width: 768px) {

    h1 {
        font-size: 1.8rem !important;
    }

    .block-container {
        padding: 1rem;
    }

    .header-title {
        font-size: 25px !important;
    }

}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 1.2 MODERN APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="main-header">

    <div class="header-label">
        INTELLIGENT DATA SCIENCE PLATFORM
    </div>

    <div class="header-title">
        🤖 Universal ML Agent
    </div>

    <div class="header-description">
        Analyze data • Train machine learning models •
        Evaluate performance • Generate predictions
    </div>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 1.3 SIDEBAR BRANDING
# --------------------------------------------------

st.sidebar.markdown("""
<div style="
    background:linear-gradient(135deg,#1d4ed8,#4338ca);
    padding:22px;
    border-radius:14px;
    text-align:center;
    margin-bottom:20px;
">

    <div style="font-size:38px;">🤖</div>

    <h3 style="color:white !important;margin:8px;">
        Universal ML Agent
    </h3>

    <p style="
        color:#dbeafe !important;
        font-size:12px;
    ">
        Machine Learning Workspace
    </p>

</div>
""", unsafe_allow_html=True)


st.sidebar.markdown("""
<div style="
    background:#17243b;
    border:1px solid #334155;
    border-radius:12px;
    padding:15px;
">

    <p style="
        color:#60a5fa !important;
        font-weight:700;
    ">
        APPLICATION WORKFLOW
    </p>

    <p>📂 Dataset Upload</p>
    <p>🔍 Data Analysis</p>
    <p>🧹 Data Cleaning</p>
    <p>🧠 Model Training</p>
    <p>📊 Model Evaluation</p>
    <p>🎯 Predictions</p>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 1.4 WORKFLOW INDICATOR
# --------------------------------------------------

st.markdown("""
<div style="
    display:flex;
    flex-wrap:wrap;
    gap:10px;
    margin:15px 0 28px 0;
">

    <div style="
        background:#1e3a8a;
        padding:12px 18px;
        border-radius:10px;
        color:white;
        font-weight:600;
    ">
        📂 Upload
    </div>

    <div style="
        background:#1e293b;
        padding:12px 18px;
        border-radius:10px;
        color:#93c5fd;
    ">
        🔍 Analyze
    </div>

    <div style="
        background:#1e293b;
        padding:12px 18px;
        border-radius:10px;
        color:#93c5fd;
    ">
        🧠 Train
    </div>

    <div style="
        background:#1e293b;
        padding:12px 18px;
        border-radius:10px;
        color:#93c5fd;
    ">
        📊 Evaluate
    </div>

    <div style="
        background:#1e293b;
        padding:12px 18px;
        border-radius:10px;
        color:#93c5fd;
    ">
        🎯 Predict
    </div>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 1.5 REUSABLE UI SECTION HEADING
# --------------------------------------------------

def ui_section(title, subtitle, icon="✨"):

    st.markdown(f"""
    <div style="
        margin-top:28px;
        margin-bottom:18px;
        padding:18px 20px;
        background:linear-gradient(120deg,#172554,#1e293b);
        border-left:4px solid #3b82f6;
        border-radius:10px;
    ">

        <h3 style="
            margin:0;
            color:#f8fafc !important;
        ">
            {icon} {title}
        </h3>

        <p style="
            margin:5px 0 0 0;
            color:#94a3b8 !important;
            font-size:13px;
        ">
            {subtitle}
        </p>

    </div>
    """, unsafe_allow_html=True)


st.title("🤖 Universal Machine Learning Agent")

st.write(
    "Upload your dataset, analyze it, train ML models, and make predictions."
)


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

    # Main workflow introduction
    ui_section(
        "Machine Learning Workspace",
        "Upload your dataset to begin the machine learning workflow.",
        "🚀"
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
            ui_section(
                "Dataset Analysis",
                "Explore dataset structure, quality and statistics.",
                "🔍"
            )

            analyze_dataset(df)

            # Dataset exploration
            ui_section(
                "Dataset Exploration",
                "Understand numerical and categorical features.",
                "📊"
            )

            explore_dataset(df)

            # Select target column
            ui_section(
                "Target Configuration",
                "Choose the target column for your prediction model.",
                "🎯"
            )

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

            # Training button
            st.markdown("""
            <div style="
                background:linear-gradient(120deg,#172554,#1e293b);
                border:1px solid #334155;
                border-radius:12px;
                padding:16px;
                margin:15px 0;
            ">
                <h4 style="color:#93c5fd !important;">
                    🧠 Ready to Train?
                </h4>
                <p style="color:#cbd5e1 !important;">
                    Clean your dataset, train multiple models,
                    and automatically identify the best-performing model.
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Train models
            if st.button("🚀 Clean Data and Train Models"):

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

                ui_section(
                    "Prediction Center",
                    "Make individual predictions or process entire datasets.",
                    "🎯"
                )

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
