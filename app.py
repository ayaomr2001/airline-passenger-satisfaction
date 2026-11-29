
import io
import logging
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Airline Passenger Satisfaction")
st.write("Data Preparation & Engineering Dashboard")
st.caption("Exploration | Cleaning | Feature Engineering | Visualization | Logging")

# ----------------------------------
# Logging configuration
# ----------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

log_stream = io.StringIO()
logger = logging.getLogger("airline_streamlit")
logger.setLevel(logging.INFO)
logger.propagate = False
logger.handlers.clear()

handler = logging.StreamHandler(log_stream)
handler.setFormatter(
    logging.Formatter("%(levelname)s - %(message)s")
)
logger.addHandler(handler)

# ----------------------------------
# Load dataset
# ----------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("airline_features.csv")

try:
    df = load_data()
    logger.info("Dataset loaded successfully")
    logger.info(f"Original dataset shape: {df.shape}")
except Exception as e:
    logger.error(f"Dataset loading failed: {e}")
    st.error(f"Could not load dataset: {e}")
    st.stop()

# ----------------------------------
# Sidebar
# ----------------------------------
st.sidebar.header("✈️ Dashboard Controls")

class_options = ["All"] + sorted(
    df["Class"].dropna().astype(str).unique().tolist()
)

selected_class = st.sidebar.selectbox(
    "Select Travel Class",
    class_options
)

filtered_df = df.copy()

if selected_class != "All":
    filtered_df = filtered_df[
        filtered_df["Class"] == selected_class
    ]

logger.info(f"Selected travel class: {selected_class}")

# ----------------------------------
# Tabs
# ----------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🧹 Cleaning",
    "⚙️ Preprocessing",
    "📈 Visualizations",
    "📋 Execution Logs"
])

# ----------------------------------
# Tab 1: Dataset Overview
# ----------------------------------
with tab1:
    st.header("Dataset Exploration")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Passengers", len(df))
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Filtered Passengers", len(filtered_df))

    st.subheader("Dataset Preview")
    st.dataframe(filtered_df.head(20), use_container_width=True)

    st.subheader("Column Information")

    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(column_info, use_container_width=True)

    st.subheader("Numerical Statistics")
    st.dataframe(df.describe(), use_container_width=True)

# ----------------------------------
# Tab 2: Data Cleaning
# ----------------------------------
with tab2:
    st.header("Data Cleaning & Validation")

    missing_before = int(df.isnull().sum().sum())
    duplicates_before = int(df.duplicated().sum())

    col1, col2 = st.columns(2)
    col1.metric("Missing Values", missing_before)
    col2.metric("Duplicate Rows", duplicates_before)

    st.subheader("Cleaning Steps")

    cleaned_df = df.copy()

    # Remove accidental CSV index columns
    extra_columns = [
        c for c in cleaned_df.columns
        if c.startswith("Unnamed:")
    ]

    cleaned_df = cleaned_df.drop(
        columns=extra_columns,
        errors="ignore"
    )

    # Remove duplicates
    cleaned_df = cleaned_df.drop_duplicates()

    # Handle missing values
    for col in cleaned_df.columns:
        if cleaned_df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                median_value = cleaned_df[col].median()
                cleaned_df[col] = cleaned_df[col].fillna(
                    median_value
                )
                logger.info(f"Median imputation: {col}")
            else:
                mode_values = cleaned_df[col].mode()
                if not mode_values.empty:
                    cleaned_df[col] = cleaned_df[col].fillna(
                        mode_values.iloc[0]
                    )
                    logger.info(f"Mode imputation: {col}")

    if missing_before > 0:
        logger.warning(
            f"Original dataset contained {missing_before} missing values"
        )

    if duplicates_before > 0:
        logger.warning(
            f"Original dataset contained {duplicates_before} duplicates"
        )

    logger.info("Data cleaning completed")

    st.success("Cleaning completed successfully!")

    col1, col2 = st.columns(2)
    col1.metric("Rows After Cleaning", len(cleaned_df))
    col2.metric(
        "Missing Values After Cleaning",
        int(cleaned_df.isnull().sum().sum())
    )

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(cleaned_df.head(10), use_container_width=True)

    st.download_button(
        "Download Cleaned Dataset",
        cleaned_df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_airline_data.csv",
        mime="text/csv"
    )

# ----------------------------------
# Tab 3: Feature Engineering & Pipeline
# ----------------------------------
with tab3:
    st.header("Feature Engineering & Preprocessing")

    st.write(
        "Total Delay is calculated from departure and arrival delays."
    )

    if "Total Delay" not in cleaned_df.columns:
        cleaned_df["Total Delay"] = (
            cleaned_df["Departure Delay in Minutes"]
            + cleaned_df["Arrival Delay in Minutes"]
        )

    st.dataframe(
        cleaned_df[[
            "Departure Delay in Minutes",
            "Arrival Delay in Minutes",
            "Total Delay"
        ]].head(10),
        use_container_width=True
    )

    numeric_features = [
        "Age",
        "Flight Distance",
        "Departure Delay in Minutes",
        "Arrival Delay in Minutes",
        "Total Delay"
    ]

    categorical_features = [
        "Gender",
        "Customer Type",
        "Type of Travel",
        "Class"
    ]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )

    st.subheader("Preprocessing Pipeline")

    st.write("**Numeric:** Median Imputation → StandardScaler")
    st.write("**Categorical:** Mode Imputation → One-Hot Encoding")

    if st.button("Run Preprocessing Pipeline", type="primary"):
        try:
            logger.info("Preprocessing started")

            X = cleaned_df[
                numeric_features + categorical_features
            ].copy()

            logger.info(f"Input shape: {X.shape}")

            X_processed = preprocessor.fit_transform(X)

            if hasattr(X_processed, "toarray"):
                X_processed = X_processed.toarray()

            feature_names = preprocessor.get_feature_names_out()

            processed_df = pd.DataFrame(
                X_processed,
                columns=feature_names
            )

            logger.info(
                f"Processed shape: {processed_df.shape}"
            )
            logger.info("Preprocessing completed successfully")

            st.success("Pipeline executed successfully!")

            col1, col2 = st.columns(2)
            col1.metric("Input Features", X.shape[1])
            col2.metric(
                "Processed Features",
                processed_df.shape[1]
            )

            st.subheader("Processed Data Preview")
            st.dataframe(
                processed_df.head(10),
                use_container_width=True
            )

            st.download_button(
                "Download Processed Features",
                processed_df.to_csv(index=False).encode("utf-8"),
                file_name="processed_airline_features.csv",
                mime="text/csv"
            )

        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            st.error(f"Preprocessing error: {e}")

# ----------------------------------
# Tab 4: Visualizations
# ----------------------------------
with tab4:
    st.header("Interactive Data Visualizations")

    st.caption(
        f"Showing data for travel class: {selected_class}"
    )

    st.subheader("Passenger Satisfaction Distribution")

    satisfaction_counts = (
        filtered_df["satisfaction"]
        .value_counts()
        .reset_index()
    )
    satisfaction_counts.columns = [
        "Satisfaction", "Passengers"
    ]

    fig1 = px.bar(
        satisfaction_counts,
        x="Satisfaction",
        y="Passengers",
        color="Satisfaction",
        title="Passenger Satisfaction"
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Passengers by Travel Class")

    class_counts = (
        filtered_df["Class"]
        .value_counts()
        .reset_index()
    )
    class_counts.columns = ["Class", "Passengers"]

    fig2 = px.bar(
        class_counts,
        x="Class",
        y="Passengers",
        color="Class",
        title="Travel Class Distribution"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Age Distribution")

    fig3 = px.histogram(
        filtered_df,
        x="Age",
        nbins=30,
        title="Passenger Age Distribution"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Flight Distance by Satisfaction")

    fig4 = px.box(
        filtered_df,
        x="satisfaction",
        y="Flight Distance",
        color="satisfaction",
        title="Flight Distance and Satisfaction"
    )

    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Total Delay by Satisfaction")

    fig5 = px.box(
        filtered_df,
        x="satisfaction",
        y="Total Delay",
        color="satisfaction",
        title="Total Delay and Satisfaction"
    )

    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Data Insights")

    if not filtered_df.empty:
        satisfaction_share = (
            filtered_df["satisfaction"]
            .value_counts(normalize=True) * 100
        )

        for category, percentage in satisfaction_share.items():
            st.write(
                f"{category}: {percentage:.1f}% of selected passengers"
            )

        st.write(
            f"Average flight distance: "
            f"{filtered_df['Flight Distance'].mean():.1f}"
        )

        st.write(
            f"Average total delay: "
            f"{filtered_df['Total Delay'].mean():.1f} minutes"
        )

# ----------------------------------
# Tab 5: Execution Logs
# ----------------------------------
with tab5:
    st.header("Python Logging & Execution Monitoring")

    st.write(
        "Logs record dataset loading, cleaning, "
        "preprocessing steps, warnings, and errors."
    )

    st.code(log_stream.getvalue(), language="text")

    st.info(
        "To see preprocessing logs, click "
        "'Run Preprocessing Pipeline' in the Preprocessing tab, "
        "then open Execution Logs."
    )

logger.removeHandler(handler)
handler.close()
