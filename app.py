
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
import warnings

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Data Analyser Pro",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #60A5FA;
}
.subtitle {
    color: #94A3B8;
    font-size: 15px;
}
div[data-testid="stMetric"] {
    background: #172033;
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">📊 DATA ANALYSER PRO</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Advanced Analytics | Statistical Intelligence | Machine Learning</div>',
    unsafe_allow_html=True
)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("CONTROL PANEL")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel Dataset",
    type=["csv", "xlsx", "xls"]
)

st.sidebar.markdown("---")
st.sidebar.info("Professional Data Analytics Platform")

# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data(show_spinner=False)
def load_data(file_bytes, filename):
    buffer = io.BytesIO(file_bytes)

    if filename.lower().endswith(".csv"):
        return pd.read_csv(buffer)

    return pd.read_excel(buffer)


if uploaded_file is None:

    st.title("Welcome to Data Analyser Pro")

    st.write("""
    Upload your dataset to access:

    - Interactive Plotly visualisations
    - Advanced statistical analysis
    - Correlation heatmaps
    - 3D scatter plots
    - Data cleaning
    - Machine learning prediction
    - Excel and CSV export
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Chart Engine", "Plotly")
    c2.metric("ML Engine", "Scikit-learn")
    c3.metric("Platform", "Streamlit")

    st.stop()

try:
    df_original = load_data(
        uploaded_file.getvalue(),
        uploaded_file.name
    )
except Exception as e:
    st.error(f"File loading error: {e}")
    st.stop()

if df_original.empty:
    st.error("Your dataset is empty.")
    st.stop()

df = df_original.copy()

# Remove duplicate column names safely
df.columns = pd.io.parsers.ParserBase(
    {"names": df.columns}
)._maybe_dedup_names(df.columns) if df.columns.duplicated().any() else df.columns

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

categorical_cols = df.select_dtypes(
    include=["object", "category", "bool", "string"]
).columns.tolist()

all_cols = df.columns.tolist()

# ==========================================
# OVERVIEW
# ==========================================

st.markdown("## DATASET OVERVIEW")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Records", f"{len(df):,}")
c2.metric("Total Variables", f"{len(df.columns):,}")
c3.metric("Missing Values", f"{df.isna().sum().sum():,}")
c4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

st.markdown("---")

tabs = st.tabs([
    "Dashboard",
    "Data Explorer",
    "Visual Analytics",
    "Statistics",
    "Machine Learning",
    "Data Cleaning",
    "Export"
])

# ==========================================
# TAB 1 - DASHBOARD
# ==========================================

with tabs[0]:

    st.subheader("Dataset Intelligence Dashboard")

    col1, col2 = st.columns(2)

    with col1:

        dtype_counts = df.dtypes.astype(str).value_counts()

        fig = px.pie(
            names=dtype_counts.index,
            values=dtype_counts.values,
            hole=0.55,
            template="plotly_dark",
            title="Data Type Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        missing = df.isna().sum()
        missing = missing[missing > 0]

        if not missing.empty:

            fig = px.bar(
                x=missing.index,
                y=missing.values,
                template="plotly_dark",
                title="Missing Value Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.success("No missing values detected.")

    if numeric_cols:
        st.subheader("Numerical Summary")
        st.dataframe(
            df[numeric_cols].describe().T,
            use_container_width=True
        )

# ==========================================
# TAB 2 - DATA EXPLORER
# ==========================================

with tabs[1]:

    st.subheader("Dataset Explorer")

    st.dataframe(
        df,
        use_container_width=True,
        height=400
    )

    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non Null": df.notna().sum().values,
        "Missing": df.isna().sum().values,
        "Unique": df.nunique().values
    })

    st.subheader("Column Information")

    st.dataframe(info, use_container_width=True)

    st.subheader("Descriptive Statistics")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

# ==========================================
# TAB 3 - VISUAL ANALYTICS
# ==========================================

with tabs[2]:

    st.subheader("Advanced Visual Analytics")

    if not numeric_cols:
        st.warning("No numerical columns available.")
    else:

        chart = st.selectbox(
            "Choose Chart",
            [
                "Scatter Plot",
                "Line Chart",
                "Bar Chart",
                "Histogram",
                "Box Plot",
                "Violin Plot",
                "3D Scatter Plot",
                "Correlation Heatmap",
                "Scatter Matrix",
                "Treemap",
                "Sunburst",
                "Density Contour"
            ]
        )

        if chart == "Scatter Plot":

            x = st.selectbox("X Axis", numeric_cols, key="sx")
            y = st.selectbox("Y Axis", numeric_cols, key="sy")

            color = st.selectbox(
                "Color Group",
                ["None"] + categorical_cols,
                key="sc"
            )

            fig = px.scatter(
                df,
                x=x,
                y=y,
                color=None if color == "None" else color,
                trendline="ols" if len(df) > 2 else None,
                template="plotly_dark",
                title=f"{y} vs {x}"
            )

            st.plotly_chart(fig, use_container_width=True)

        elif chart == "Line Chart":

            x = st.selectbox("X Axis", all_cols, key="lx")
            y = st.selectbox("Y Axis", numeric_cols, key="ly")

            fig = px.line(
                df,
                x=x,
                y=y,
                markers=True,
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        elif chart == "Bar Chart":

            x = st.selectbox("Category", all_cols, key="bx")
            y = st.selectbox("Value", numeric_cols, key="by")

            grouped = df.groupby(
                x, dropna=False
            )[y].mean().reset_index()

            fig = px.bar(
                grouped,
                x=x,
                y=y,
                color=y,
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        elif chart == "Histogram":

            x = st.selectbox("Variable", numeric_cols, key="hx")

            fig = px.histogram(
                df,
                x=x,
                marginal="box",
                nbins=40,
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        elif chart == "Box Plot":

            x = st.selectbox("Variable", numeric_cols, key="boxx")

            group = st.selectbox(
                "Group By",
                ["None"] + categorical_cols,
                key="boxg"
            )

            fig = px.box(
                df,
                y=x,
                x=None if group == "None" else group,
                points="outliers",
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        elif chart == "Violin Plot":

            x = st.selectbox("Variable", numeric_cols, key="vx")

            group = st.selectbox(
                "Group By",
                ["None"] + categorical_cols,
                key="vg"
            )

            fig = px.violin(
                df,
                y=x,
                x=None if group == "None" else group,
                box=True,
                points="outliers",
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        elif chart == "3D Scatter Plot":

            if len(numeric_cols) < 3:
                st.warning("Three numerical columns are required.")
            else:

                x = st.selectbox("X", numeric_cols, key="3x")
                y = st.selectbox("Y", numeric_cols, key="3y")
                z = st.selectbox("Z", numeric_cols, key="3z")

                fig = px.scatter_3d(
                    df,
                    x=x,
                    y=y,
                    z=z,
                    template="plotly_dark"
                )

                st.plotly_chart(fig, use_container_width=True)

        elif chart == "Correlation Heatmap":

            if len(numeric_cols) < 2:
                st.warning("At least two numerical columns are required.")
            else:

                corr = df[numeric_cols].corr()

                fig = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    template="plotly_dark",
                    title="Correlation Matrix"
                )

                st.plotly_chart(fig, use_container_width=True)

        elif chart == "Scatter Matrix":

            selected = st.multiselect(
                "Select Variables (maximum 6)",
                numeric_cols,
                default=numeric_cols[:min(4, len(numeric_cols))]
            )

            if 2 <= len(selected) <= 6:

                fig = px.scatter_matrix(
                    df,
                    dimensions=selected,
                    template="plotly_dark"
                )

                st.plotly_chart(fig, use_container_width=True)

            else:
                st.info("Select 2 to 6 variables.")

        elif chart == "Treemap":

            if not categorical_cols:
                st.warning("Categorical columns are required.")
            else:

                category = st.selectbox(
                    "Category",
                    categorical_cols,
                    key="tc"
                )

                value = st.selectbox(
                    "Value",
                    numeric_cols,
                    key="tv"
                )

                grouped = df.groupby(
                    category, dropna=False
                )[value].sum().reset_index()

                grouped[category] = grouped[category].astype(str)

                fig = px.treemap(
                    grouped,
                    path=[category],
                    values=value,
                    template="plotly_dark"
                )

                st.plotly_chart(fig, use_container_width=True)

        elif chart == "Sunburst":

            if len(categorical_cols) < 2:
                st.warning("Two categorical columns are required.")
            else:

                categories = st.multiselect(
                    "Hierarchy",
                    categorical_cols,
                    default=categorical_cols[:2]
                )

                value = st.selectbox(
                    "Numerical Value",
                    numeric_cols,
                    key="sv"
                )

                if len(categories) in [2, 3]:

                    grouped = df.groupby(
                        categories, dropna=False
                    )[value].sum().reset_index()

                    for c in categories:
                        grouped[c] = grouped[c].astype(str)

                    fig = px.sunburst(
                        grouped,
                        path=categories,
                        values=value,
                        template="plotly_dark"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.info("Select 2 or 3 hierarchy columns.")

        elif chart == "Density Contour":

            if len(numeric_cols) < 2:
                st.warning("Two numerical columns are required.")
            else:

                x = st.selectbox("X", numeric_cols, key="dx")
                y = st.selectbox("Y", numeric_cols, key="dy")

                fig = px.density_contour(
                    df,
                    x=x,
                    y=y,
                    template="plotly_dark"
                )

                fig.update_traces(
                    contours_coloring="fill",
                    contours_showlabels=True
                )

                st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 4 - STATISTICS
# ==========================================

with tabs[3]:

    st.subheader("Statistical Intelligence")

    if numeric_cols:

        variable = st.selectbox(
            "Select Variable",
            numeric_cols,
            key="statvar"
        )

        series = df[variable].dropna()

        if len(series) > 0:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Mean", f"{series.mean():,.3f}")
            c2.metric("Median", f"{series.median():,.3f}")
            c3.metric("Std Dev", f"{series.std():,.3f}")
            c4.metric("Variance", f"{series.var():,.3f}")

            fig = px.histogram(
                series,
                nbins=40,
                marginal="violin",
                template="plotly_dark",
                title="Distribution Analysis"
            )

            st.plotly_chart(fig, use_container_width=True)

            c1, c2 = st.columns(2)

            c1.metric("Skewness", f"{series.skew():.4f}")
            c2.metric("Kurtosis", f"{series.kurt():.4f}")

            percentiles = pd.DataFrame({
                "Percentile": [0, 10, 25, 50, 75, 90, 95, 99, 100],
                "Value": [
                    series.quantile(p / 100)
                    for p in [0, 10, 25, 50, 75, 90, 95, 99, 100]
                ]
            })

            st.subheader("Percentile Analysis")
            st.dataframe(percentiles, use_container_width=True)

        else:
            st.info("No valid numerical observations.")

    else:
        st.warning("No numerical variables found.")

# ==========================================
# TAB 5 - MACHINE LEARNING
# ==========================================

with tabs[4]:

    st.subheader("Machine Learning Laboratory")

    st.write(
        "Train a Random Forest regression model using your dataset."
    )

    if len(numeric_cols) < 1 or len(df) < 10:

        st.warning(
            "At least one numerical target and 10 rows are required."
        )

    else:

        target = st.selectbox(
            "Select Prediction Target",
            numeric_cols,
            key="target"
        )

        features = st.multiselect(
            "Select Input Features",
            [c for c in all_cols if c != target],
            default=[
                c for c in all_cols
                if c != target
            ][:min(5, len(all_cols)-1)]
        )

        test_size = st.slider(
            "Test Data Percentage",
            min_value=10,
            max_value=40,
            value=20
        )

        if st.button("🚀 Train Machine Learning Model"):

            if not features:
                st.error("Select at least one input feature.")

            else:

                try:

                    model_data = df[features + [target]].copy()

                    model_data[target] = pd.to_numeric(
                        model_data[target],
                        errors="coerce"
                    )

                    model_data = model_data.dropna(
                        subset=[target]
                    )

                    X = model_data[features]
                    y = model_data[target]

                    if len(model_data) < 10:
                        raise ValueError(
                            "Not enough valid observations."
                        )

                    num_features = X.select_dtypes(
                        include=np.number
                    ).columns.tolist()

                    cat_features = [
                        c for c in features
                        if c not in num_features
                    ]

                    transformers = []

                    if num_features:
                        num_pipeline = Pipeline([
                            ("imputer", SimpleImputer(strategy="median"))
                        ])

                        transformers.append(
                            ("num", num_pipeline, num_features)
                        )

                    if cat_features:
                        cat_pipeline = Pipeline([
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore"))
                        ])

                        transformers.append(
                            ("cat", cat_pipeline, cat_features)
                        )

                    preprocessor = ColumnTransformer(
                        transformers=transformers
                    )

                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=test_size / 100,
                        random_state=42
                    )

                    pipeline = Pipeline([
                        ("preprocessor", preprocessor),
                        ("model", RandomForestRegressor(
                            n_estimators=200,
                            random_state=42,
                            n_jobs=-1
                        ))
                    ])

                    with st.spinner("Training model..."):

                        pipeline.fit(X_train, y_train)

                        predictions = pipeline.predict(X_test)

                    r2 = r2_score(y_test, predictions)
                    mae = mean_absolute_error(y_test, predictions)
                    rmse = np.sqrt(
                        mean_squared_error(y_test, predictions)
                    )

                    st.session_state["ml_results"] = {
                        "actual": y_test.to_numpy(),
                        "pr
