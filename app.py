import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import re

# PAGE CONFIG
st.set_page_config(page_title="SME Financial Analysis", layout="wide")

# DATA LOADING & CLEANING
@st.cache_data
def load_data(uploaded_file):
    return pd.read_csv(uploaded_file)

def clean_data(df):
    df = df.drop_duplicates()
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    categorical_cols = df.select_dtypes(include="object").columns
    for col in categorical_cols:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df

# SME SCORE CALCULATION

def calculate_sme_scores(df):
    df = df.copy()
    literacy_cols = [c for c in df.columns if "Literacy" in c]
    risk_cols = [c for c in df.columns if "Risk" in c]
    decision_cols = [c for c in df.columns if "Assessment" in c or "Decision" in c]

    df["Literacy_Score"] = df[literacy_cols].mean(axis=1) if literacy_cols else np.nan
    df["Risk_Score"] = df[risk_cols].mean(axis=1) if risk_cols else np.nan
    df["Decision_Score"] = df[decision_cols].mean(axis=1) if decision_cols else np.nan

    return df


# LOGISTIC REGRESSION MODEL
def predict_overall_risk(df):
    st.subheader("📊 Multinomial Logistic Regression Prediction")

    df = df.copy()
    features = ["Literacy_Score","Risk_Score","Decision_Score"]
    X = df[features]

    # If Overall_Risk exists, use it; else generate from Risk_Score
    if "Overall_Risk" in df.columns:
        y = df["Overall_Risk"]
    else:
        df["Overall_Risk"] = pd.cut(df["Risk_Score"], bins=[-np.inf, 2, 3.5, np.inf],
                                    labels=["Low Risk", "Medium Risk", "High Risk"])
        y = df["Overall_Risk"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y.astype(str))

    # Fit Logistic Regression
    model = LogisticRegression(solver='liblinear', max_iter=500)
    model = LogisticRegression(solver='lbfgs', max_iter=500)

    model.fit(X, y_encoded)

    preds_encoded = model.predict(X)
    df["Predicted_Risk"] = le.inverse_transform(preds_encoded)

    # Predicted probabilities
    probs = model.predict_proba(X)
    for idx, class_label in enumerate(le.classes_):
        df[f"{class_label}_Prob"] = probs[:, idx]

    st.success("✅ Prediction Complete")
    return df, model, le

# SUMMARY PARAGRAPH
def generate_summary(df):
    total_smes = df.shape[0]
    low_risk_count = df[df["Predicted_Risk"] == "Low Risk"].shape[0]
    medium_risk_count = df[df["Predicted_Risk"] == "Medium Risk"].shape[0]
    high_risk_count = df[df["Predicted_Risk"] == "High Risk"].shape[0]
    top_literacy = df.loc[df["Literacy_Score"].idxmax()]

    summary = f"""
    This dataset contains {total_smes} SMEs. 
    Among them, {low_risk_count} are classified as low-risk (loan-eligible), 
    {medium_risk_count} as medium-risk, and {high_risk_count} as high-risk. 
    The SME with the highest literacy score is of type {top_literacy['SME_Type']} 
    in sector {top_literacy['Industry_Sector']} with a literacy score of {top_literacy['Literacy_Score']:.2f}.
    """
    st.subheader("📄 Dataset Summary Report")
    st.write(summary)


# ENHANCED SCORE DISTRIBUTIONS
def plot_score_distributions(df):
    st.subheader("📊 Score Distributions & Predicted Probabilities")

    # Histograms + KDE
    for col, color in zip(["Literacy_Score","Risk_Score","Decision_Score"], ['#6C7A52','orange','green']):
        st.markdown(f"*{col} Distribution*")
        fig, ax = plt.subplots()
        sns.histplot(df[col], bins=10, kde=True, ax=ax, color=color, alpha=0.6)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        st.pyplot(fig)

    st.markdown("*Combined Score KDE Plot*")
    fig, ax = plt.subplots()
    for col, color in zip(["Literacy_Score","Risk_Score","Decision_Score"], ['#6C7A52','orange','green']):
        sns.kdeplot(df[col], fill=True, alpha=0.3, label=col, color=color)
    ax.legend()
    st.pyplot(fig)

    # Probability sliders for filtering
    st.markdown("*Filter SMEs by Predicted Probability Thresholds*")
    prob_cols = [c for c in df.columns if "_Prob" in c]
    thresholds = {}
    for col in prob_cols:
        thresholds[col] = st.slider(f"Minimum {col}", 0.0, 1.0, 0.0, 0.01)

    filtered_df = df.copy()
    for col, val in thresholds.items():
        filtered_df = filtered_df[filtered_df[col] >= val]

    st.markdown(f"Filtered SMEs: {filtered_df.shape[0]} remaining")
    st.dataframe(filtered_df[["SME_Type","Industry_Sector","Predicted_Risk"] + prob_cols])

# FEATURE IMPORTANCE
def plot_feature_importance(model, le):
    st.subheader("🧮 Feature Importance (Model Coefficients)")
    coef_df = pd.DataFrame(model.coef_.T, index=["Literacy_Score","Risk_Score","Decision_Score"], columns=le.classes_)
    coef_df = coef_df.reset_index().melt(id_vars="index", var_name="Class", value_name="Coefficient")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(data=coef_df, x="index", y="Coefficient", hue="Class", palette="viridis", ax=ax)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Coefficient Value")
    ax.set_title("Feature Influence on Predicted Risk")
    st.pyplot(fig)

# CONFUSION MATRIX
def plot_confusion_matrix(df, le):
    if "Overall_Risk" not in df.columns:
        st.info("No labeled Overall_Risk found. Confusion Matrix cannot be displayed.")
        return

    st.subheader("🧾 Confusion Matrix")
    y_true = le.transform(df["Overall_Risk"].astype(str))
    y_pred = le.transform(df["Predicted_Risk"].astype(str))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    fig, ax = plt.subplots(figsize=(6,5))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    st.pyplot(fig)

# RISK SUMMARY TABLES
def risk_summary_smes(df, top_n=5):
    st.subheader("SME Risk Summary")
    eligible = df[df["Predicted_Risk"] == "Low Risk"].sort_values("Risk_Score").head(top_n)
    risky = df[df["Predicted_Risk"] == "High Risk"].sort_values("Risk_Score", ascending=False).head(top_n)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("*✅ Top Loan-Eligible SMEs (Low Risk)*")
        if eligible.empty:
            st.info("No low-risk SMEs found.")
        else:
            st.dataframe(eligible[['SME_Age','SME_Type','Industry_Sector','Risk_Score','Predicted_Risk']])
    with col2:
        st.markdown("*⚠ Top High-Risk SMEs*")
        if risky.empty:
            st.info("No high-risk SMEs found.")
        else:
            st.dataframe(risky[['SME_Age','SME_Type','Industry_Sector','Risk_Score','Predicted_Risk']])

# SME CARDS

def display_sme_cards(df):
    st.subheader("SME Overview Cards (Top 10 shown, searchable)")
    search_term = st.text_input("Search by SME Type, Industry Sector, or Risk", key="cards_search")

    df_reset = df.reset_index(drop=True)

    if search_term:
        filtered_df = df_reset[
            df_reset["SME_Type"].astype(str).str.contains(search_term, case=False) |
            df_reset["Industry_Sector"].astype(str).str.contains(search_term, case=False) |
            df_reset["Predicted_Risk"].astype(str).str.contains(search_term, case=False)
        ]
    else:
        filtered_df = df_reset

    if filtered_df.empty:
        st.info("No SMEs found for your search.")
        return

    for idx, row in filtered_df.head(10).iterrows():
        st.markdown(f"*SME #{idx+1}*")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Literacy Score", f"{row['Literacy_Score']:.2f}")
        col2.metric("Risk Score", f"{row['Risk_Score']:.2f}")
        col3.metric("Decision Score", f"{row['Decision_Score']:.2f}")
        col4.metric("Predicted Risk", row['Predicted_Risk'])
        st.markdown("---")
# MAIN APP

def main():
    if "uploaded_file" not in st.session_state:
        st.session_state.uploaded_file = None

    uploaded_file = st.file_uploader("Upload your SME survey CSV dataset", type=["csv"])
    if uploaded_file is not None:
        st.session_state.uploaded_file = uploaded_file

    if st.session_state.uploaded_file is None:
        st.info("Please upload a CSV file to begin analysis.")
        return

    df = load_data(st.session_state.uploaded_file)
    df = clean_data(df)
    df = calculate_sme_scores(df)
    df, model, le = predict_overall_risk(df)

    menu = st.sidebar.radio(
        "Select View",
        ["Summary Report", "Score Distributions", "Feature Importance", "Confusion Matrix", "Risk Summary", "SME Cards"]
    )

    if menu == "Summary Report":
        generate_summary(df)
    elif menu == "Score Distributions":
        plot_score_distributions(df)
    elif menu == "Feature Importance":
        plot_feature_importance(model, le)
    elif menu == "Confusion Matrix":
        plot_confusion_matrix(df, le)
    elif menu == "Risk Summary":
        risk_summary_smes(df)
    elif menu == "SME Cards":
        display_sme_cards(df)

if __name__ == "__main__":
    main()
