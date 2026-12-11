from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_processing import (
    clean_data,
    find_target_column,
    normalize_column_name,
    prepare_model_data,
)
from src.database import read_records, store_records
from src.model import MODEL_PATH, predict, train_model


st.set_page_config(
    page_title="Campus Placement Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "navy": "#142b4a",
    "blue": "#3468f6",
    "teal": "#00a887",
    "coral": "#f17768",
    "muted": "#66758a",
}
STATUS_COLORS = {"Placed": COLORS["teal"], "Not Placed": COLORS["coral"]}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#142b4a; --muted:#66758a; --blue:#3468f6; --line:#e6ebf2; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:#f6f8fc; color:var(--ink); }
    .block-container { max-width:1450px; padding-top:2rem; padding-bottom:3rem; }
    [data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top:1.6rem; }
    .brand { font:800 1.12rem 'Manrope',sans-serif; color:var(--ink); letter-spacing:-.03em; }
    .brand-sub { color:var(--muted); font-size:.78rem; margin-top:.15rem; }
    .hero {
      padding:1.65rem 1.8rem; border-radius:18px; color:white; margin-bottom:1.25rem;
      background:linear-gradient(112deg,#142b4a 0%,#1d4778 65%,#3468f6 100%);
      box-shadow:0 12px 30px rgba(20,43,74,.14);
    }
    .hero-kicker { text-transform:uppercase; letter-spacing:.14em; font-weight:700; font-size:.7rem; opacity:.72; }
    .hero h1 { font:800 clamp(1.6rem,3vw,2.25rem) 'Manrope',sans-serif; margin:.35rem 0 .4rem; color:white; }
    .hero p { color:rgba(255,255,255,.82); margin:0; font-size:.94rem; }
    .section-heading { font:700 1.18rem 'Manrope',sans-serif; color:var(--ink); margin:.35rem 0 .15rem; }
    .section-caption { color:var(--muted); font-size:.87rem; margin-bottom:1rem; }
    [data-testid="stMetric"] {
      background:#fff; border:1px solid var(--line); border-radius:14px; padding:1rem 1.05rem;
      box-shadow:0 4px 14px rgba(20,43,74,.035);
    }
    [data-testid="stMetricLabel"] p { color:var(--muted); font-size:.82rem; font-weight:600; }
    [data-testid="stMetricValue"] { color:var(--ink); font:800 1.6rem 'Manrope',sans-serif; }
    [data-testid="stMetricDelta"] { font-size:.76rem; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background:#fff; border-radius:14px; }
    div[data-testid="stVerticalBlock"] div[data-testid="stExpander"] { background:#fff; border-radius:12px; }
    .note { background:#edf3ff; border:1px solid #dce7ff; padding:.85rem 1rem; border-radius:12px; color:#345179; font-size:.86rem; }
    .success-note { background:#eaf8f3; border:1px solid #cceee1; padding:.9rem 1rem; border-radius:12px; color:#126b55; }
    div.stButton > button[kind="primary"] { border-radius:10px; font-weight:700; }
    div.stButton > button { border-radius:9px; }
    .stTabs [data-baseweb="tab-list"] { gap:.45rem; }
    @media (max-width: 700px) {
      .block-container { padding:1rem .85rem 2rem; }
      .hero { padding:1.3rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_demo_data():
    return pd.read_csv(Path(__file__).parent / "data" / "campus_placement.csv")


def section_title(title, caption=None):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def style_figure(fig, height=360):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=18, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=COLORS["muted"]),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e8edf3")
    fig.update_yaxes(gridcolor="#edf1f6", zeroline=False)
    return fig


with st.sidebar:
    st.markdown(
        '<div class="brand">🎓 Campus Insights</div>'
        '<div class="brand-sub">Placement analytics workspace</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("#### Your data")
    uploaded_file = st.file_uploader(
        "Upload a placement CSV",
        type=["csv"],
        help="Your file is processed locally by this app. Upload a CSV with a placement-status column.",
    )
    use_demo = st.toggle("Use sample dataset", value=uploaded_file is None)

    st.divider()
    st.markdown("#### Navigate")
    page = st.radio(
        "Choose a page",
        ["Overview", "Explore trends", "Placement prediction", "Data & quality"],
        label_visibility="collapsed",
        format_func=lambda item: {
            "Overview": "◉  Overview",
            "Explore trends": "▥  Explore trends",
            "Placement prediction": "✳  Prediction",
            "Data & quality": "▤  Data & quality",
        }[item],
    )

    st.divider()
    st.caption("Predictions are estimates for learning and analysis—not hiring decisions.")

try:
    if uploaded_file is not None:
        raw_data = pd.read_csv(uploaded_file)
        data_source = uploaded_file.name
    elif use_demo:
        raw_data = load_demo_data()
        data_source = "Sample placement dataset"
    else:
        raw_data = read_records()
        data_source = "Saved SQLite dataset"
        if raw_data is None:
            st.info("Upload a CSV or turn on the sample dataset to get started.")
            st.stop()
except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
    st.error(f"Could not read this CSV. Check the file format and try again. Details: {exc}")
    st.stop()

if raw_data.empty:
    st.warning("The selected dataset has no rows. Upload a CSV with data to continue.")
    st.stop()

normalized_headers = [normalize_column_name(column) for column in raw_data.columns]
detected_target = find_target_column(pd.DataFrame(columns=normalized_headers))
manual_target = None
if detected_target is None:
    st.warning(
        "I couldn’t identify the placement outcome column automatically. "
        "Choose the column that says whether each student was placed."
    )
    target_options = ["Choose a column"] + normalized_headers
    manual_target = st.selectbox("Placement outcome column", target_options)
    if manual_target == "Choose a column":
        st.info("Common column names include `placement_status`, `PlacedOrNot`, and `status`.")
        st.stop()
    st.caption(f"Using `{manual_target}` as the placement outcome.")

try:
    df, quality = clean_data(raw_data, target_column=manual_target)
except ValueError as exc:
    st.error(f"Could not prepare the uploaded dataset: {exc}")
    st.stop()

if df.empty:
    st.warning("No usable records remain after cleaning. Check missing values and column formats.")
    st.stop()

target = quality["target"]

store_records(df)

with st.sidebar:
    st.markdown("#### Filters")
    filtered = df.copy()
    if "branch" in filtered.columns:
        branch_options = sorted(filtered["branch"].dropna().astype(str).unique())
        chosen_branches = st.multiselect("Branch", branch_options, default=branch_options)
        filtered = filtered[filtered["branch"].astype(str).isin(chosen_branches)]
    if target in filtered.columns:
        status_options = sorted(filtered[target].dropna().astype(str).unique())
        chosen_statuses = st.multiselect("Placement status", status_options, default=status_options)
        filtered = filtered[filtered[target].astype(str).isin(chosen_statuses)]
    if "cgpa" in filtered.columns and filtered["cgpa"].notna().any():
        cgpa_min = float(filtered["cgpa"].min())
        cgpa_max = float(filtered["cgpa"].max())
        if cgpa_min < cgpa_max:
            cgpa_range = st.slider(
                "CGPA range", min_value=cgpa_min, max_value=cgpa_max,
                value=(cgpa_min, cgpa_max), step=0.1,
            )
            filtered = filtered[filtered["cgpa"].between(cgpa_range[0], cgpa_range[1])]
    if "internships" in filtered.columns and filtered["internships"].notna().any():
        internship_options = sorted(filtered["internships"].dropna().unique().tolist())
        chosen_internships = st.multiselect(
            "Internships", internship_options, default=internship_options,
        )
        filtered = filtered[filtered["internships"].isin(chosen_internships)]

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-kicker">Campus placement intelligence</div>
      <h1>{page}</h1>
      <p>Understand outcomes, explore student trends, and make data-informed decisions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No records match the selected filters. Adjust or clear one or more filters in the sidebar.")
    st.stop()

placed_count = int(filtered[target].astype(str).eq("Placed").sum())
not_placed_count = int(filtered[target].astype(str).eq("Not Placed").sum())
placement_rate = placed_count / len(filtered) * 100 if len(filtered) else 0
overall_rate = (
    df[target].astype(str).eq("Placed").mean() * 100 if len(df) else 0
)

if page == "Overview":
    st.caption(f"Showing {len(filtered):,} of {len(df):,} records · Source: {data_source}")
    metrics = st.columns(4)
    metrics[0].metric("Records in view", f"{len(filtered):,}", f"{len(df):,} total")
    metrics[1].metric("Placed", f"{placed_count:,}")
    metrics[2].metric("Not placed", f"{not_placed_count:,}")
    metrics[3].metric(
        "Placement rate",
        f"{placement_rate:.1f}%",
        f"{placement_rate - overall_rate:+.1f} pp vs overall",
        help="Percentage-point difference from the full dataset's placement rate.",
    )

    st.write("")
    chart_col, insight_col = st.columns([1.45, 1], gap="large")
    with chart_col:
        section_title("Placement outcomes", "Hover over the chart to inspect counts.")
        distribution = filtered[target].astype(str).value_counts().rename_axis("Status").reset_index(name="Students")
        fig = px.pie(
            distribution,
            names="Status",
            values="Students",
            hole=0.68,
            color="Status",
            color_discrete_map=STATUS_COLORS,
        )
        fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>%{value:,} students (%{percent})<extra></extra>")
        fig.add_annotation(text=f"<b>{len(filtered):,}</b><br><span style='font-size:12px'>students</span>",
                           x=0.5, y=0.5, showarrow=False, font=dict(size=21, color=COLORS["navy"]))
        st.plotly_chart(style_figure(fig, 340), width="stretch", config={"displayModeBar": False})

    with insight_col:
        section_title("At a glance", "A quick read of your current selection.")
        if placement_rate >= overall_rate:
            insight_text = f"This selection is performing <b>{placement_rate - overall_rate:.1f} percentage points above</b> the overall placement rate."
        else:
            insight_text = f"This selection is performing <b>{overall_rate - placement_rate:.1f} percentage points below</b> the overall placement rate."
        st.markdown(f'<div class="note">{insight_text}</div>', unsafe_allow_html=True)
        st.write("")
        if "cgpa" in filtered.columns:
            st.metric("Average CGPA", f"{filtered['cgpa'].mean():.2f} / 10")
        if "internships" in filtered.columns:
            st.metric("Average internships", f"{filtered['internships'].mean():.1f}")
        if "salary_lpa" in filtered.columns and filtered["salary_lpa"].notna().any():
            st.metric("Median salary (placed)", f"₹{filtered['salary_lpa'].median():.1f} LPA")

    st.write("")
    section_title("Placement rate by branch", "Compare outcomes across branches; select a bar to inspect its exact value.")
    if "branch" in filtered.columns:
        branch_summary = (
            filtered.assign(_is_placed=filtered[target].astype(str).eq("Placed"))
            .groupby("branch", as_index=False)
            .agg(Placement_Rate=("_is_placed", "mean"), Students=("_is_placed", "size"))
        )
        branch_summary["Placement_Rate"] *= 100
        fig = px.bar(
            branch_summary.sort_values("Placement_Rate", ascending=True),
            x="Placement_Rate",
            y="branch",
            orientation="h",
            color="Placement_Rate",
            color_continuous_scale=["#c7d7ff", COLORS["blue"]],
            text=branch_summary.sort_values("Placement_Rate", ascending=True)["Placement_Rate"].map(lambda x: f"{x:.1f}%"),
            hover_data={"Students": True, "Placement_Rate": ":.1f"},
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Placed (%)", yaxis_title="")
        st.plotly_chart(style_figure(fig, max(260, 48 * len(branch_summary))), width="stretch")
    else:
        st.info("Add a `branch` column to compare placement rates by branch.")

    with st.expander("Download current view"):
        st.download_button(
            "Download filtered data (CSV)",
            filtered.to_csv(index=False).encode("utf-8"),
            "campus_placement_filtered.csv",
            "text/csv",
        )

elif page == "Explore trends":
    st.caption(f"Charts update with your sidebar filters · Source: {data_source}")
    left, right = st.columns(2, gap="large")
    with left:
        if "cgpa" in filtered.columns:
            section_title("CGPA distribution", "Compare CGPA profiles by placement outcome.")
            fig = px.histogram(filtered, x="cgpa", color=target, barmode="overlay", nbins=18,
                               opacity=0.82, color_discrete_map=STATUS_COLORS)
            fig.update_traces(hovertemplate="CGPA: %{x}<br>Students: %{y}<extra></extra>")
            st.plotly_chart(style_figure(fig), width="stretch")
        else:
            st.info("No CGPA column found in this dataset.")
    with right:
        if "internships" in filtered.columns:
            section_title("Internship experience", "How placement outcomes vary with internship experience.")
            grouped = filtered.groupby(["internships", target]).size().reset_index(name="Students")
            fig = px.bar(grouped, x="internships", y="Students", color=target, barmode="group",
                         color_discrete_map=STATUS_COLORS)
            st.plotly_chart(style_figure(fig), width="stretch")
        else:
            st.info("No internships column found in this dataset.")

    left, right = st.columns(2, gap="large")
    with left:
        if "branch" in filtered.columns:
            section_title("Branch comparison", "Choose branches in the sidebar to focus the comparison.")
            by_branch = (filtered.assign(_placed=filtered[target].astype(str).eq("Placed"))
                         .groupby("branch", as_index=False)
                         .agg(Rate=("_placed", "mean"), Students=("_placed", "size")))
            by_branch["Rate"] *= 100
            fig = px.bar(by_branch, x="branch", y="Rate", color="Rate", text=by_branch["Rate"].map(lambda x: f"{x:.0f}%"),
                         hover_data={"Students": True, "Rate": ":.1f"}, color_continuous_scale="Teal")
            fig.update_layout(coloraxis_showscale=False, yaxis_title="Placed (%)")
            st.plotly_chart(style_figure(fig), width="stretch")
    with right:
        if "salary_lpa" in filtered.columns and filtered["salary_lpa"].notna().any():
            section_title("Salary distribution", "Salary is shown for records where it is available.")
            salary_data = filtered[filtered["salary_lpa"].notna()]
            fig = px.histogram(salary_data, x="salary_lpa", color=target, nbins=16,
                               color_discrete_map=STATUS_COLORS)
            fig.update_layout(xaxis_title="Salary (LPA)")
            st.plotly_chart(style_figure(fig), width="stretch")
        else:
            st.info("Add a `salary_lpa` column to explore salary distribution.")

elif page == "Placement prediction":
    st.markdown(
        '<div class="note">Predictions are educational estimates from historical data. They should not be used as hiring recommendations or guarantees.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    form_col, results_col = st.columns([1, 1.15], gap="large")
    try:
        X_all, y_all = prepare_model_data(df)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    with form_col:
        section_title("Try a prediction", "Enter a profile using the fields supported by this dataset.")
        with st.form("prediction_form"):
            prediction_inputs = {}
            fields = st.columns(2)
            for index, column in enumerate(X_all.columns):
                container = fields[index % 2]
                label = column.replace("_", " ").title()
                if pd.api.types.is_numeric_dtype(X_all[column]):
                    values = X_all[column].dropna()
                    lower = float(values.min()) if not values.empty else 0.0
                    upper = float(values.max()) if not values.empty else 10.0
                    if column.lower() == "cgpa":
                        lower, upper = 0.0, 10.0
                    if lower == upper:
                        upper = lower + 1.0
                    default = min(max(float(values.median()) if not values.empty else lower, lower), upper)
                    step = 0.1 if column.lower() == "cgpa" else 1.0
                    prediction_inputs[column] = container.number_input(
                        label, min_value=lower, max_value=upper, value=default, step=step,
                    )
                else:
                    options = sorted(X_all[column].dropna().astype(str).unique())
                    if not options:
                        options = ["Unknown"]
                    prediction_inputs[column] = container.selectbox(label, options)
            submitted = st.form_submit_button("Estimate placement outcome", type="primary", width="stretch")

        if submitted:
            with st.spinner("Training the model and generating an estimate..."):
                try:
                    report = train_model(X_all, y_all)
                    st.session_state["model_report"] = report
                    result = predict(prediction_inputs)
                    st.session_state["last_prediction"] = result
                except (ValueError, KeyError) as exc:
                    st.error(f"Could not generate a prediction: {exc}")

        if st.session_state.get("last_prediction"):
            result = st.session_state["last_prediction"]
            status_color = "success-note" if result == "Placed" else "note"
            st.markdown(
                f'<div class="{status_color}"><b>Estimated outcome: {result}</b><br>Based on the model and features entered above.</div>',
                unsafe_allow_html=True,
            )

    with results_col:
        section_title("Model performance", "Held-out test results. Train or refresh when your dataset changes.")
        if st.button("Train / refresh model", key="train_model_button"):
            with st.spinner("Training and evaluating the model..."):
                try:
                    st.session_state["model_report"] = train_model(X_all, y_all)
                except ValueError as exc:
                    st.error(f"Could not train the model: {exc}")

        report = st.session_state.get("model_report")
        if report is None and MODEL_PATH.exists():
            st.info("A saved model is available. Submit a profile to evaluate it on this dataset.")
        elif report:
            cards = st.columns(4)
            cards[0].metric("Accuracy", f"{report['accuracy']:.1%}")
            cards[1].metric("Precision", f"{report['precision']:.1%}")
            cards[2].metric("Recall", f"{report['recall']:.1%}")
            cards[3].metric("F1 score", f"{report['f1']:.1%}")
            matrix = report["confusion_matrix"]
            fig = px.imshow(
                matrix, text_auto=True, aspect="auto",
                labels={"x": "Predicted", "y": "Actual", "color": "Students"},
                x=["Not placed", "Placed"], y=["Not placed", "Placed"],
                color_continuous_scale=["#f1f5fb", COLORS["blue"]],
            )
            st.plotly_chart(style_figure(fig, 320), width="stretch", config={"displayModeBar": False})
            st.caption(f"Evaluated on {report['test_rows']} held-out records · Trained on {report['train_rows']} records.")
        else:
            st.markdown(
                '<div class="note">Model metrics appear here after you make a prediction or select <b>Train / refresh model</b>.</div>',
                unsafe_allow_html=True,
            )

elif page == "Data & quality":
    st.caption(f"Source: {data_source} · Prepared using documented cleaning rules.")
    stats_col, missing_col = st.columns([1, 1], gap="large")
    with stats_col:
        section_title("Dataset summary", "Understand what was loaded and how it was prepared.")
        st.dataframe(
            pd.DataFrame({
                "Measure": ["Rows in source", "Rows after cleaning", "Columns", "Duplicate rows removed", "Missing values remaining"],
                "Value": [quality["original_rows"], quality["rows"], len(df.columns),
                          quality["duplicates_removed"], quality["missing_values"]],
            }),
            hide_index=True,
            width="stretch",
        )
        st.markdown("**Missing values by column**")
        missing = df.isna().sum().sort_values(ascending=False)
        missing = missing[missing > 0]
        if missing.empty:
            st.success("No missing values remain after preprocessing.")
        else:
            missing_frame = missing.rename_axis("Column").reset_index(name="Missing values")
            st.dataframe(missing_frame, hide_index=True, width="stretch")

    with missing_col:
        section_title("Preprocessing notes", "These rules apply to the currently loaded data.")
        st.markdown(
            f"""
            <div class="note">
            <b>Duplicate rows:</b> {quality['duplicates_removed']:,} removed.<br><br>
            <b>Numeric fields:</b> Missing numeric values are filled with the column median when available.<br><br>
            <b>Categories:</b> Text labels are trimmed and normalized for consistent grouping.<br><br>
            <b>Privacy:</b> The dashboard presents aggregate analysis; identifiable fields are excluded from model features.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("**Local database**")
        st.code("SQLite · placement_records", language="text")

    st.write("")
    section_title("Prepared data preview", "Personal identifiers are omitted from this preview.")
    private_columns = {"name", "student_id", "roll_no", "email", "phone", "mobile", "contact"}
    safe_preview = df.drop(columns=[c for c in df.columns if c.lower() in private_columns], errors="ignore")
    st.dataframe(safe_preview.head(100), width="stretch")
    st.download_button(
        "Download prepared data (CSV)",
        safe_preview.to_csv(index=False).encode("utf-8"),
        "campus_placement_prepared.csv",
        "text/csv",
    )
