import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Credit Card Fraud EDA",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop_duplicates().copy()


def build_class_labels(series: pd.Series) -> pd.Series:
    return series.map({0: "Normal", 1: "Fraud"})


df = load_data("creditcard.csv")
df["ClassLabel"] = build_class_labels(df["Class"])
df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)
df["LogAmount"] = df["Amount"].map(math.log1p)

st.title("Credit Card Fraud Detection")
st.caption("Exploratory data analysis of bank transactions with a focus on fraud patterns.")

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Project focus")
    st.write(
        """
        This dashboard highlights the structure of the dataset, the imbalance between classes,
        and the variables that look most informative for distinguishing fraudulent transactions.
        """
    )

with right:
    st.subheader("Dataset snapshot")
    st.write(
        {
            "rows_after_deduplication": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "missing_values": int(df.isna().sum().sum()),
            "duplicates_removed": int(pd.read_csv("creditcard.csv").duplicated().sum()),
        }
    )


total_transactions = int(df.shape[0])
fraud_count = int(df["Class"].sum())
normal_count = total_transactions - fraud_count
fraud_rate = (fraud_count / total_transactions) * 100

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
metric_1.metric("Transactions", f"{total_transactions:,}")
metric_2.metric("Fraud cases", f"{fraud_count:,}")
metric_3.metric("Normal cases", f"{normal_count:,}")
metric_4.metric("Fraud rate", f"{fraud_rate:.3f}%")


st.subheader("Class imbalance")
col1, col2 = st.columns(2)

with col1:
    class_counts = (
        df["ClassLabel"]
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Count")
    )
    fig_class = px.bar(
        class_counts,
        x="Class",
        y="Count",
        color="Class",
        color_discrete_map={"Normal": "#2E8B57", "Fraud": "#C0392B"},
        title="Distribution of normal vs fraudulent transactions",
    )
    fig_class.update_layout(showlegend=False)
    st.plotly_chart(fig_class, use_container_width=True)

with col2:
    fig_pie = px.pie(
        class_counts,
        names="Class",
        values="Count",
        color="Class",
        color_discrete_map={"Normal": "#2E8B57", "Fraud": "#C0392B"},
        title="Class share",
    )
    st.plotly_chart(fig_pie, use_container_width=True)


st.subheader("Transaction amount analysis")
amount_col1, amount_col2 = st.columns(2)

with amount_col1:
    fig_amount = px.histogram(
        df,
        x="Amount",
        nbins=80,
        color="ClassLabel",
        opacity=0.8,
        marginal="box",
        color_discrete_map={"Normal": "#2E8B57", "Fraud": "#C0392B"},
        title="Transaction amount distribution",
    )
    st.plotly_chart(fig_amount, use_container_width=True)

with amount_col2:
    fig_box = px.box(
        df,
        x="ClassLabel",
        y="Amount",
        color="ClassLabel",
        color_discrete_map={"Normal": "#2E8B57", "Fraud": "#C0392B"},
        title="Amount by transaction class",
    )
    st.plotly_chart(fig_box, use_container_width=True)

log_amount_fig = px.histogram(
    df,
    x="LogAmount",
    color="ClassLabel",
    nbins=60,
    histnorm="probability density",
    barmode="overlay",
    opacity=0.65,
    color_discrete_map={"Normal": "#2E8B57", "Fraud": "#C0392B"},
    title="Log-scaled amount distribution by class",
)
st.plotly_chart(log_amount_fig, use_container_width=True)

st.write(
    """
    The log transformation makes smaller and medium transaction amounts easier to compare.
    It shows that fraud is not explained by transaction amount alone.
    """
)


st.subheader("Time-based exploration")
hourly_volume, hourly_rate = st.columns(2)

with hourly_volume:
    volume_by_hour = df.groupby("Hour").size().reset_index(name="Transactions")
    fig_volume = px.bar(
        volume_by_hour,
        x="Hour",
        y="Transactions",
        title="Transaction volume by approximate hour",
        color_discrete_sequence=["#F5B041"],
    )
    st.plotly_chart(fig_volume, use_container_width=True)

with hourly_rate:
    fraud_rate_by_hour = df.groupby("Hour")["Class"].mean().reset_index()
    fraud_rate_by_hour["FraudRatePct"] = fraud_rate_by_hour["Class"] * 100
    fig_hour_rate = px.line(
        fraud_rate_by_hour,
        x="Hour",
        y="FraudRatePct",
        markers=True,
        title="Fraud rate by approximate hour",
    )
    fig_hour_rate.update_traces(line_color="#C0392B")
    st.plotly_chart(fig_hour_rate, use_container_width=True)

st.write(
    """
    `Time` does not represent a real calendar timestamp, but this approximation still helps reveal
    whether fraud intensity changes over the observed timeline.
    """
)


st.subheader("Feature relationships with fraud")

correlations = (
    df.drop(columns=["ClassLabel"])
    .corr(numeric_only=True)["Class"]
    .drop("Class")
    .sort_values(key=lambda s: s.abs(), ascending=False)
)

top_corr = correlations.head(10).sort_values()
fig_corr = go.Figure(
    go.Bar(
        x=top_corr.values,
        y=top_corr.index,
        orientation="h",
        marker_color=["#C0392B" if v < 0 else "#2E86C1" for v in top_corr.values],
    )
)
fig_corr.update_layout(
    title="Top 10 features most correlated with fraud",
    xaxis_title="Correlation with Class",
    yaxis_title="Feature",
)
st.plotly_chart(fig_corr, use_container_width=True)


default_features = ["V17", "V14", "V12", "V10"]
available_features = [col for col in default_features if col in df.columns]

selected_feature = st.selectbox(
    "Inspect a high-signal feature",
    options=available_features if available_features else [col for col in df.columns if col.startswith("V")],
)

fig_feature = px.box(
    df,
    x="ClassLabel",
    y=selected_feature,
    color="ClassLabel",
    color_discrete_map={"Normal": "#2E8B57", "Fraud": "#C0392B"},
    title=f"{selected_feature} distribution by class",
)
st.plotly_chart(fig_feature, use_container_width=True)


st.subheader("Business interpretation")
st.write(
    """
    The analysis confirms that fraud detection is primarily a class imbalance problem.
    Some transformed features show strong separation between normal and fraudulent transactions,
    which makes them valuable signals for later modeling.
    """
)
st.write(
    """
    In a banking context, the main priority is not overall accuracy but the ability to detect as
    many fraud cases as possible while keeping false alerts at an acceptable level.
    """
)


with st.expander("Preview raw data"):
    st.dataframe(df.head(20), use_container_width=True)
