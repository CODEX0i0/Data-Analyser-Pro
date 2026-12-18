import streamlit as st
import pandas as pd

st.set_page_config(page_title="Data Analyzer", layout="wide")
st.title("Data Analyzer")

file = st.file_uploader("Upload a CSV file", type=["csv"])

if file:
    df = pd.read_csv(file)
    rows, cols = df.shape

    missing = df.isna().sum().sum()
    dups = df.duplicated().sum()
    score = round(100 * (0.7 * (1 - missing / (rows * cols)) + 0.3 * (1 - dups / rows)))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", rows)
    c2.metric("Columns", cols)
    c3.metric("Missing cells", int(missing))
    c4.metric("Duplicates", int(dups))
    c5.metric("Quality score", f"{score}/100")

    st.subheader("Column summary")
    summary = pd.DataFrame({
        "type": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    })
    st.dataframe(summary)

    st.subheader("Statistics (numeric columns)")
    st.dataframe(df.describe().T)

    st.subheader("Preview")
    st.dataframe(df.head(10))
