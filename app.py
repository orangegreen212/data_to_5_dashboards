import streamlit as st
import pandas as pd
import numpy as np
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
st.caption("5 analytical perspectives on the same dataset — one for each role.")

with st.expander("🧭 What question does each dashboard answer?", expanded=True):
    st.table(pd.DataFrame({
        "Role": ["Data Analyst", "Marketing / Adoption Analyst", "Engagement Analyst",
                 "Revenue Analyst", "HR Analyst"],
        "Main business question": [
            "Can we trust the data?",
            "Where is AI adoption growing — and where should we focus next?",
            "Are employees actively using AI tools?",
            "Are investments delivering value?",
            "Where is workforce risk highest?",
        ],
    }))

if fdf.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

tabs = st.tabs([
    "1️⃣ Data Analyst",
    "2️⃣ Adoption / Marketing Analyst",
    "3️⃣ Engagement Analyst",
    "4️⃣ Revenue Analyst",
    "5️⃣ HR Analyst",
])

# ======================================================================
# TAB 1 — Data Analyst: "Can we trust the data?"
# ======================================================================
with tabs[0]:
    st.subheader("Can we trust the data?")

    numeric_cols = ["adoption", "prod", "disp_risk", "wage_pct", "hours", "reskill_usd", "confidence"]
    missing_pct = fdf[numeric_cols].isna().mean() * 100
    total_missing = int(fdf[numeric_cols].isna().sum().sum())

    # outlier count via IQR
    def outlier_count(s):
        s = s.dropna()
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())

    total_outliers = sum(outlier_count(fdf[c]) for c in numeric_cols)
    completeness = 100 - fdf[numeric_cols].isna().mean().mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Records", f"{len(fdf):,}")
    c2.metric("Completeness", f"{completeness:.1f}%")
    c3.metric("Missing Values", total_missing)
    c4.metric("Avg Confidence Score", f"{fdf['confidence'].mean()*100:.1f}%")
    c5.metric("Outliers (IQR method)", total_outliers)

    col1, col2 = st.columns(2)
    with col1:
        mp = missing_pct.reset_index()
        mp.columns = ["field", "missing_pct"]
        fig = px.bar(mp, x="missing_pct", y="field", orientation="h",
                     title="Missing Values by Field (%)", color_discrete_sequence=["#f0b100"])
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        melted = fdf[numeric_cols].melt(var_name="field", value_name="value")
        fig = px.box(melted, x="field", y="value", title="Distribution & Outliers by Field", points="outliers")
        st.plotly_chart(fig, use_container_width=True)

    coverage = fdf.pivot_table(index="region", columns="year", values="country", aggfunc="count", fill_value=0)
    fig = px.imshow(coverage, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                     title="Data Coverage — Records by Region × Year")
    st.plotly_chart(fig, use_container_width=True)

    worst_field = missing_pct.idxmax()
    quality_verdict = "reliable" if completeness > 95 and total_outliers < len(fdf) * 0.05 else "usable, but check gaps before trusting it fully"
    st.info(f"💡 **Insight:** The data is **{quality_verdict}** — completeness is {completeness:.1f}%, "
            f"the field with the most gaps is **{worst_field}** ({missing_pct.max():.1f}% missing), "
            f"and {total_outliers} extreme values were flagged across key metrics. "
            f"Coverage across region × year looks {'even' if coverage.values.std() < coverage.values.mean() else 'uneven — some region/year combos have far fewer records than others'}.")

# ======================================================================
# TAB 2 — Marketing/Adoption Analyst: "Where is AI adoption growing — and where next?"
# ======================================================================
with tabs[1]:
    st.subheader("Where is AI adoption growing — and where should we focus next?")

    def growth_pct(g):
        g = g.sort_index()
        if len(g) < 2 or g.iloc[0] == 0:
            return 0
        return (g.iloc[-1] - g.iloc[0]) / abs(g.iloc[0]) * 100

    by_ind = fdf.groupby("industry").agg(
        adoption=("adoption", "mean"),
        workforce=("workforce", "sum"),
        sector=("sector", "first"),
    )
    growth_by_ind = fdf.groupby(["industry", "q"])["adoption"].mean().groupby("industry").apply(growth_pct)
    by_ind["growth"] = growth_by_ind

    overall_growth = growth_pct(fdf.groupby("q")["adoption"].mean())
    genai_share = fdf["genai"].mean() * 100
    fastest = by_ind["growth"].idxmax()
    lowest_adopt_high_growth = by_ind[(by_ind["adoption"] < by_ind["adoption"].median())].sort_values("growth", ascending=False)
    focus_next = lowest_adopt_high_growth.index[0] if len(lowest_adopt_high_growth) else "-"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Adoption Rate", f"{fdf['adoption'].mean():.1f}%", f"{overall_growth:+.1f}% trend")
    c2.metric("GenAI-Era Penetration", f"{genai_share:.1f}%")
    c3.metric("Fastest-Growing Industry", fastest, f"{by_ind.loc[fastest,'growth']:+.1f}%")
    c4.metric("Focus-Next Candidate", focus_next, "low adoption, high growth")

    col1, col2 = st.columns([2, 1])
    with col1:
        plot_df = by_ind.reset_index()
        fig = px.scatter(plot_df, x="adoption", y="growth", size="workforce", color="sector",
                          hover_name="industry", size_max=45,
                          title="Adoption Level vs Growth Rate by Industry (bubble = workforce size)")
        fig.add_hline(y=plot_df["growth"].median(), line_dash="dot", line_color="gray")
        fig.add_vline(x=plot_df["adoption"].median(), line_dash="dot", line_color="gray")
        fig.add_annotation(x=plot_df["adoption"].min(), y=plot_df["growth"].max(), text="Focus next ↑",
                            showarrow=False, font=dict(color="#4ade80"))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        trend = fdf.groupby("q")["adoption"].mean().sort_index().reset_index()
        fig = px.line(trend, x="q", y="adoption", markers=True, title="Overall Adoption Trend")
        st.plotly_chart(fig, use_container_width=True)

    by_reg = fdf.groupby("region")["adoption"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(by_reg, x="region", y="adoption", title="Adoption Rate by Region", color_discrete_sequence=["#6ea8fe"])
    st.plotly_chart(fig, use_container_width=True)

    st.info(f"💡 **Insight:** Adoption is growing {overall_growth:+.1f}% overall. "
            f"**{fastest}** is growing fastest, while **{focus_next}** still has below-average adoption "
            f"but strong growth — that's where extra investment would likely pay off most. "
            f"**{by_reg.iloc[0]['region']}** leads all regions in adoption.")

# ======================================================================
# TAB 3 — Engagement Analyst: "Are employees actively using AI tools?"
# ======================================================================
with tabs[2]:
    st.subheader("Are employees actively using AI tools?")

    hrs = fdf["hours"].dropna()
    low, high = hrs.quantile(.33), hrs.quantile(.66)
    def band(h):
        if pd.isna(h): return np.nan
        if h <= low: return "Low"
        if h <= high: return "Medium"
        return "High"
    fdf_e = fdf.copy()
    fdf_e["engagement_band"] = fdf_e["hours"].apply(band)
    corr = fdf["hours"].corr(fdf["prod"])
    high_share = (fdf_e["engagement_band"] == "High").mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Usage", f"{fdf['hours'].mean():.1f} hrs/week")
    c2.metric("High-Engagement Share", f"{high_share:.1f}%")
    c3.metric("Usage↔Productivity Correlation", f"{corr:.2f}" if pd.notna(corr) else "–", "Pearson r")
    c4.metric("Avg Productivity Impact", f"{fdf['prod'].mean():.2f}")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(fdf_e, x="hours", y="prod", color="engagement_band",
                          title="Usage Hours vs Productivity Impact (per record)",
                          color_discrete_map={"Low": "#f87171", "Medium": "#f0b100", "High": "#4ade80"})
        valid = fdf_e.dropna(subset=["hours", "prod"])
        if len(valid) > 1:
            m, b = np.polyfit(valid["hours"], valid["prod"], 1)
            xs = np.linspace(valid["hours"].min(), valid["hours"].max(), 50)
            fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", name="Trend",
                                      line=dict(color="white", dash="dash")))
        st.plotly_chart(fig, use_container_width=True)
        if pd.notna(corr):
            direction = "rises" if corr > 0 else "falls"
            strength = "strongly" if abs(corr) > 0.5 else ("moderately" if abs(corr) > 0.2 else "barely")
            st.info(f"💡 **Insight:** Productivity {direction} {strength} as usage hours increase "
                    f"(r={corr:.2f}). {'More usage is paying off.' if corr>0.2 else 'Usage alone does not guarantee productivity gains — check tool quality or training.'}")
    with col2:
        band_counts = fdf_e["engagement_band"].value_counts().reindex(["Low", "Medium", "High"]).reset_index()
        band_counts.columns = ["band", "count"]
        fig = px.bar(band_counts, x="band", y="count", title="Engagement Segments (record count)",
                     color="band", color_discrete_map={"Low": "#f87171", "Medium": "#f0b100", "High": "#4ade80"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    trend = fdf.groupby("q")["hours"].mean().sort_index().reset_index()
    fig = px.line(trend, x="q", y="hours", markers=True, title="Usage Hours Trend Over Time")
    st.plotly_chart(fig, use_container_width=True)

    st.info(f"💡 **Insight:** {high_share:.0f}% of records fall in the High-engagement band. "
            f"{'Engagement is broad-based, not just a few outliers.' if high_share > 30 else 'Only a minority of employees are heavy users — there is room to drive adoption of AI tools further.'}")

# ======================================================================
# TAB 4 — Revenue Analyst: "Are investments delivering value?"
# ======================================================================
with tabs[3]:
    st.subheader("Are investments delivering value?")

    by_ind_r = fdf.groupby("industry").agg(
        investment=("reskill_usd", "sum"),
        workforce=("workforce", "sum"),
        prod=("prod", "mean"),
        sector=("sector", "first"),
    )
    by_ind_r["inv_per_worker"] = by_ind_r["investment"] / by_ind_r["workforce"]
    by_ind_r["efficiency"] = by_ind_r["prod"] / (by_ind_r["inv_per_worker"] / 1000)

    best_eff = by_ind_r["efficiency"].idxmax()
    worst_eff = by_ind_r["efficiency"].idxmin()
    by_reg_r = fdf.groupby("region").apply(lambda g: g["reskill_usd"].sum() / g["workforce"].sum())
    highest_cost_region = by_reg_r.idxmax()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best ROI Industry", best_eff, f"{by_ind_r.loc[best_eff,'efficiency']:.2f} pts/$1k")
    c2.metric("Diminishing-Returns Industry", worst_eff, f"{by_ind_r.loc[worst_eff,'efficiency']:.2f} pts/$1k")
    c3.metric("Highest Cost-per-Worker Region", highest_cost_region, f"${by_reg_r.max():,.0f}/worker")
    c4.metric("Avg Investment per Worker", f"${by_ind_r['inv_per_worker'].mean():,.0f}")

    col1, col2 = st.columns([2, 1])
    with col1:
        plot_df = by_ind_r.reset_index()
        fig = px.scatter(plot_df, x="inv_per_worker", y="prod", size="workforce", color="sector",
                          hover_name="industry", size_max=45,
                          title="Investment per Worker vs Productivity Impact (bubble = workforce)")
        fig.add_hline(y=plot_df["prod"].median(), line_dash="dot", line_color="gray")
        fig.add_vline(x=plot_df["inv_per_worker"].median(), line_dash="dot", line_color="gray")
        fig.add_annotation(x=plot_df["inv_per_worker"].max(), y=plot_df["prod"].min(),
                            text="Diminishing returns ↓", showarrow=False, font=dict(color="#f87171"))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        reg_df = by_reg_r.reset_index()
        reg_df.columns = ["region", "cost_per_worker"]
        reg_df = reg_df.sort_values("cost_per_worker", ascending=False)
        fig = px.bar(reg_df, x="cost_per_worker", y="region", orientation="h",
                     title="Cost per Worker by Region ($)", color_discrete_sequence=["#fb923c"])
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    eff_rank = by_ind_r["efficiency"].sort_values(ascending=False).reset_index()
    eff_rank.columns = ["industry", "efficiency"]
    fig = px.bar(eff_rank, x="efficiency", y="industry", orientation="h",
                 title="Investment Efficiency Ranking (productivity pts per $1k invested)",
                 color="efficiency", color_continuous_scale="RdYlGn")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    st.info(f"💡 **Insight:** **{best_eff}** gets the most productivity per dollar invested — a model worth copying. "
            f"**{worst_eff}** spends heavily but sees little productivity gain, a sign of diminishing returns. "
            f"Workers in **{highest_cost_region}** cost the most to reskill, so investment there needs the strongest justification.")

# ======================================================================
# TAB 5 — HR Analyst: "Where is workforce risk highest?"
# ======================================================================
with tabs[4]:
    st.subheader("Where is workforce risk highest?")

    by_ind_h = fdf.groupby("industry").agg(
        disp_risk=("disp_risk", "mean"),
        created=("created", "sum"),
        displaced=("disp_count", "sum"),
        workforce=("workforce", "sum"),
        sector=("sector", "first"),
    )
    by_ind_h["net"] = by_ind_h["created"] - by_ind_h["displaced"]

    total_created = fdf["created"].sum()
    total_displaced = fdf["disp_count"].sum()
    net = total_created - total_displaced
    riskiest = by_ind_h["disp_risk"].idxmax()
    critical = by_ind_h[(by_ind_h["disp_risk"] > by_ind_h["disp_risk"].median()) & (by_ind_h["net"] < 0)]
    critical_count = len(critical)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net Job Balance", f"{net:+,}", "positive" if net >= 0 else "negative")
    c2.metric("Highest-Risk Industry", riskiest, f"{by_ind_h.loc[riskiest,'disp_risk']:.1f} risk score")
    c3.metric("High-Risk & Shrinking Industries", critical_count, "risk > median AND net jobs < 0")
    c4.metric("Avg Displacement Risk", f"{fdf['disp_risk'].mean():.1f}")

    col1, col2 = st.columns([2, 1])
    with col1:
        plot_df = by_ind_h.reset_index()
        fig = px.scatter(plot_df, x="disp_risk", y="net", size="workforce", color="sector",
                          hover_name="industry", size_max=45,
                          title="Risk Matrix: Displacement Risk vs Net Job Balance (bubble = workforce)")
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.add_vline(x=plot_df["disp_risk"].median(), line_dash="dot", line_color="gray")
        fig.add_annotation(x=plot_df["disp_risk"].max(), y=plot_df["net"].min(),
                            text="Critical zone ↓", showarrow=False, font=dict(color="#f87171"))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        by_reg_h = fdf.groupby("region")["disp_risk"].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(by_reg_h, x="disp_risk", y="region", orientation="h",
                     title="Avg Displacement Risk by Region", color_discrete_sequence=["#f87171"])
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    top8 = by_ind_h.sort_values("net", ascending=True).head(8).reset_index()
    melted = top8.melt(id_vars="industry", value_vars=["created", "displaced"], var_name="type", value_name="jobs")
    melted["type"] = melted["type"].map({"created": "Created", "displaced": "Displaced"})
    fig = px.bar(melted, x="industry", y="jobs", color="type", barmode="group",
                 title="Jobs Created vs Displaced — 8 Highest-Risk-of-Net-Loss Industries",
                 color_discrete_map={"Created": "#4ade80", "Displaced": "#f87171"})
    st.plotly_chart(fig, use_container_width=True)

    balance_verdict = "AI is creating more jobs than it displaces overall" if net >= 0 else "AI is displacing more jobs than it creates overall"
    st.info(f"💡 **Insight:** {balance_verdict} ({net:+,} net). "
            f"**{riskiest}** carries the highest displacement risk, and **{critical_count} industries** combine "
            f"above-average risk with actual net job losses — these deserve the most urgent workforce planning attention.")
