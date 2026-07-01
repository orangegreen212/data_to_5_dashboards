import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="AI & Workforce Impact Dashboards", layout="wide")

DATA_PATH = Path(__file__).parent / "data.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["genai"] = df["genai"].astype(str).str.lower() == "true"
    return df

df = load_data()

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")

def multiselect_all(label, options):
    sel = st.sidebar.multiselect(label, options, default=options)
    return sel if sel else options

regions = multiselect_all("Region", sorted(df["region"].unique()))
industries = multiselect_all("Industry", sorted(df["industry"].unique()))
skills = multiselect_all("Skill Category", sorted(df["skill"].unique()))
years = multiselect_all("Year", sorted(df["year"].unique()))

if st.sidebar.button("Reset filters"):
    st.rerun()

fdf = df[
    df["region"].isin(regions) &
    df["industry"].isin(industries) &
    df["skill"].isin(skills) &
    df["year"].isin(years)
]

st.sidebar.markdown(f"**{len(fdf)}** of **{len(df)}** records")

st.title("📊 AI & Workforce Impact — Dashboards")

if fdf.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

# ---------------- helpers ----------------
def trend_growth(data, field):
    g = data.groupby("q")[field].mean().sort_index()
    if len(g) < 2:
        return None, None
    first_q, last_q = g.index[0], g.index[-1]
    first, last = g.iloc[0], g.iloc[-1]
    if first == 0:
        return None, first_q
    return (last - first) / abs(first) * 100, first_q

def metric_with_growth(col, label, value, growth, first_q, fmt="{:.1f}%"):
    delta = None
    if growth is not None:
        delta = fmt.format(growth) + f" since {first_q}"
    col.metric(label, value, delta=delta)

tabs = st.tabs([
    "1️⃣ Data Analyst",
    "2️⃣ Adoption / Marketing Analyst",
    "3️⃣ Engagement / Web Analyst",
    "4️⃣ Revenue Analyst",
    "5️⃣ Workforce (HR) Analyst",
])

# ============ TAB 1: Data Analyst ============
with tabs[0]:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records", f"{len(fdf):,}")
    c2.metric("Avg Data Confidence", f"{fdf['confidence'].mean()*100:.1f}%")
    c3.metric("Countries Covered", fdf["country"].nunique())
    c4.metric("Industries Covered", fdf["industry"].nunique())
    c5.metric("Total Workforce Represented", f"{fdf['workforce'].sum()/1e6:.2f}M")

    col1, col2, col3 = st.columns(3)
    trend = fdf.groupby("q")["adoption"].mean().sort_index().reset_index()
    fig = px.line(trend, x="q", y="adoption", markers=True, title="Avg AI Adoption Rate by Quarter")
    col1.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(fdf, x="confidence", nbins=8, title="Data Confidence Score — distribution")
    col2.plotly_chart(fig, use_container_width=True)

    rc = fdf["region"].value_counts().reset_index()
    rc.columns = ["region", "count"]
    fig = px.bar(rc, x="region", y="count", title="Record Coverage by Region")
    col3.plotly_chart(fig, use_container_width=True)

# ============ TAB 2: Adoption / Marketing Analyst ============
with tabs[1]:
    growth, first_q = trend_growth(fdf, "adoption")
    by_ind = fdf.groupby("industry")["adoption"].mean().sort_values(ascending=False)
    top_ind = by_ind.index[0]
    genai_share = fdf["genai"].mean() * 100
    gap = by_ind.max() - by_ind.min()

    c1, c2, c3, c4 = st.columns(4)
    metric_with_growth(c1, "Avg AI Adoption Rate", f"{fdf['adoption'].mean():.1f}%", growth, first_q)
    c2.metric("Top Industry by Adoption", top_ind, f"{by_ind.iloc[0]:.1f}% avg")
    c3.metric("Records in Generative-AI Era", f"{genai_share:.1f}%")
    c4.metric("Adoption Gap (industries)", f"{gap:.1f} pts", "max − min industry avg")

    col1, col2, col3 = st.columns(3)
    trend = fdf.groupby("q")["adoption"].mean().sort_index().reset_index()
    fig = px.line(trend, x="q", y="adoption", markers=True, title="Adoption Rate Trend")
    col1.plotly_chart(fig, use_container_width=True)

    top10 = by_ind.head(10).reset_index()
    fig = px.bar(top10, x="adoption", y="industry", orientation="h", title="Top 10 Industries by Adoption Rate")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    col2.plotly_chart(fig, use_container_width=True)

    by_reg = fdf.groupby("region")["adoption"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(by_reg, x="region", y="adoption", title="Adoption Rate by Region")
    col3.plotly_chart(fig, use_container_width=True)

# ============ TAB 3: Engagement / Web Analyst ============
with tabs[2]:
    growth, first_q = trend_growth(fdf, "hours")
    by_skill = fdf.groupby("skill").agg(hours=("hours", "mean"), prod=("prod", "mean")).sort_values("hours", ascending=False)
    top_skill = by_skill.index[0]
    corr = fdf["hours"].corr(fdf["prod"])

    c1, c2, c3, c4 = st.columns(4)
    metric_with_growth(c1, "Avg AI Tool Usage", f"{fdf['hours'].mean():.1f} hrs/week", growth, first_q)
    c2.metric("Avg Productivity Impact Score", f"{fdf['prod'].mean():.2f}")
    c3.metric("Most Engaged Skill Category", top_skill, f"{by_skill.loc[top_skill,'hours']:.1f} hrs/week avg")
    c4.metric("Usage↔Productivity Correlation", f"{corr:.2f}" if pd.notna(corr) else "–", "Pearson r")

    col1, col2 = st.columns(2)
    trend = fdf.groupby("q")["hours"].mean().sort_index().reset_index()
    fig = px.line(trend, x="q", y="hours", markers=True, title="AI Tool Usage Hours/Week Trend")
    col1.plotly_chart(fig, use_container_width=True)

    bs = by_skill.reset_index()
    fig = go.Figure()
    fig.add_bar(x=bs["skill"], y=bs["hours"], name="Hours/week", marker_color="#6ea8fe")
    fig.add_scatter(x=bs["skill"], y=bs["prod"], name="Productivity Impact", yaxis="y2",
                     mode="lines+markers", line=dict(color="#fb923c"))
    fig.update_layout(
        title="Productivity Impact vs Usage Hours by Skill Category",
        yaxis=dict(title="Hours/week"),
        yaxis2=dict(title="Productivity Impact", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.1),
    )
    col2.plotly_chart(fig, use_container_width=True)

# ============ TAB 4: Revenue Analyst ============
with tabs[3]:
    total_reskill = fdf["reskill_usd"].sum()
    total_workforce = fdf["workforce"].sum()
    growth, first_q = trend_growth(fdf, "wage_pct")
    efficiency = fdf["prod"].mean() / (fdf["reskill_usd"].mean() / 10000)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reskilling Investment", f"${total_reskill/1e6:.2f}M")
    c2.metric("Investment per Worker", f"${total_reskill/total_workforce:,.0f}")
    metric_with_growth(c3, "Avg Wage Change", f"{fdf['wage_pct'].mean():.2f}%", growth, first_q, fmt="{:.2f}%")
    c4.metric("Efficiency", f"{efficiency:.2f}", "productivity pts per $10k invested")

    col1, col2 = st.columns(2)
    inv = fdf.groupby("q")["reskill_usd"].sum().sort_index().div(1e6).reset_index()
    fig = px.bar(inv, x="q", y="reskill_usd", title="Reskilling Investment by Quarter ($M)")
    col1.plotly_chart(fig, use_container_width=True)

    by_sec = fdf.groupby("sector")["wage_pct"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(by_sec, x="sector", y="wage_pct", title="Avg Wage Change (%) by Sector",
                 color=(by_sec["wage_pct"] >= 0), color_discrete_map={True: "#4ade80", False: "#f87171"})
    fig.update_layout(showlegend=False)
    col2.plotly_chart(fig, use_container_width=True)

# ============ TAB 5: Workforce (HR) Analyst ============
with tabs[4]:
    total_created = fdf["created"].sum()
    total_displaced = fdf["disp_count"].sum()
    net = total_created - total_displaced
    by_ind_risk = fdf.groupby("industry")["disp_risk"].mean().sort_values(ascending=False)
    riskiest = by_ind_risk.index[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jobs Created", f"{total_created:,}")
    c2.metric("Jobs Displaced", f"{total_displaced:,}")
    c3.metric("Net Job Balance", f"{net:+,}", "net positive" if net >= 0 else "net negative")
    c4.metric("Highest-Risk Industry", riskiest, f"{by_ind_risk.iloc[0]:.1f} risk score")

    col1, col2 = st.columns(2)
    by_ind = fdf.groupby("industry")[["created", "disp_count"]].sum()
    by_ind["net"] = by_ind["created"] - by_ind["disp_count"]
    top8 = by_ind.sort_values("net", ascending=False).head(8).reset_index()
    melted = top8.melt(id_vars="industry", value_vars=["created", "disp_count"], var_name="type", value_name="jobs")
    melted["type"] = melted["type"].map({"created": "Created", "disp_count": "Displaced"})
    fig = px.bar(melted, x="industry", y="jobs", color="type", barmode="group",
                 title="Jobs Created vs Displaced — Top 8 Industries",
                 color_discrete_map={"Created": "#4ade80", "Displaced": "#f87171"})
    col1.plotly_chart(fig, use_container_width=True)

    by_reg_risk = fdf.groupby("region")["disp_risk"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(by_reg_risk, x="region", y="disp_risk", title="Avg Displacement Risk Index by Region",
                 color_discrete_sequence=["#f87171"])
    col2.plotly_chart(fig, use_container_width=True)
