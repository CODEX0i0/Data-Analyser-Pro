import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, f1_score, confusion_matrix

st.set_page_config(page_title="Data Analyzer Pro", layout="wide")
st.title("Data Analyzer Pro")

file = st.file_uploader("Upload a CSV file", type=["csv"])
if not file:
    st.info("Upload a CSV file to begin.")
    st.stop()

df = pd.read_csv(file)
rows, cols = df.shape
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols and df[c].nunique() <= 12]

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Charts", "Correlation", "Model", "Data"])

with tab1:
    missing = int(df.isna().sum().sum())
    dups = int(df.duplicated().sum())
    score = round(100 * (0.7 * (1 - missing / (rows * cols)) + 0.3 * (1 - dups / rows)))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", rows)
    c2.metric("Columns", cols)
    c3.metric("Missing cells", missing)
    c4.metric("Duplicates", dups)
    c5.metric("Quality score", f"{score}/100")
    st.subheader("Column summary")
    summary = pd.DataFrame({"type": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()})
    st.dataframe(summary)
    st.subheader("Statistics")
    st.dataframe(df.describe().T)

with tab2:
    st.subheader("Category shares")
    for c in cat_cols[:4]:
        fig, ax = plt.subplots(figsize=(4, 4))
        df[c].value_counts().head(7).plot.pie(autopct="%1.0f%%", ax=ax)
        ax.set_ylabel("")
        ax.set_title(c)
        st.pyplot(fig)
    st.subheader("Distributions")
    for c in num_cols[:4]:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(df[c].dropna(), bins=20)
        ax.set_title(c)
        st.pyplot(fig)
    if len(num_cols) >= 2:
        st.subheader("Relationship explorer")
        x = st.selectbox("X axis", num_cols)
        y = st.selectbox("Y axis", num_cols, index=1)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df[x], df[y], alpha=0.5)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        st.pyplot(fig)

with tab3:
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(num_cols)))
        ax.set_xticklabels(num_cols, rotation=45, ha="right")
        ax.set_yticks(range(len(num_cols)))
        ax.set_yticklabels(num_cols)
        for i in range(len(num_cols)):
            for j in range(len(num_cols)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im)
        st.pyplot(fig)
    else:
        st.write("Need at least two numeric columns.")

with tab4:
    target = st.selectbox("Column to predict", df.columns)
    if st.button("Train model"):
        data = df.dropna(subset=[target])
        X = data.drop(columns=[target])
        drop = [c for c in X.columns if X[c].dtype == "object" and X[c].nunique() > 20]
        X = pd.get_dummies(X.drop(columns=drop), drop_first=True)
        X = X.fillna(X.median(numeric_only=True)).fillna(0)
        y = data[target]
        if len(X) < 20 or X.shape[1] == 0:
            st.error("Not enough rows or usable columns to train.")
            st.stop()
        is_reg = pd.api.types.is_numeric_dtype(y) and y.nunique() > 10
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        if is_reg:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            m1, m2 = st.columns(2)
            m1.metric("R2 score", f"{r2_score(y_te, pred):.3f}")
            m2.metric("RMSE", f"{np.sqrt(mean_squared_error(y_te, pred)):.2f}")
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(y_te, pred, alpha=0.5)
            lims = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
            ax.plot(lims, lims, color="red")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            st.pyplot(fig)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{accuracy_score(y_te, pred) * 100:.1f}%")
            m2.metric("Macro F1", f"{f1_score(y_te, pred, average='macro'):.3f}")
            st.write("Confusion matrix (rows actual, columns predicted)")
            cm = confusion_matrix(y_te, pred, labels=model.classes_)
            st.dataframe(pd.DataFrame(cm, index=model.classes_, columns=model.classes_))
        st.subheader("Most important features")
        imp = pd.Series(model.feature_importances_, index=X.columns).sort_values().tail(10)
        fig, ax = plt.subplots(figsize=(6, 4))
        imp.plot.barh(ax=ax)
        st.pyplot(fig)

with tab5:
    st.dataframe(df)
