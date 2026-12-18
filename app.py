import streamlit as st
import pandas as pd
st.set_page_config(page_title="Data Analyser Pro", layout="wide")
st.title_uploader("Upload a CSV file", type=["CSV"])
if file:
  df = pd.read_CSV(file)
  st.success(f"Loaded {df.shape[0]} rows and {df.shape[1]}
  st.dataframe(df.head(10))
  
