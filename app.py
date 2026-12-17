"""
BudgetPlanner - Streamlit web app

Run:
    streamlit run app.py

Tabs:
    1. Budget Planner     - priority-based needs/wants allocation
    2. Savings Predictor  - ML prediction from the trained model
    3. Insights           - EDA figures and model results from reports/
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from budget_logic import Item, plan_budget  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_PATH = PROJECT_ROOT / "models" / "budget_model.joblib"

# Fallback choices, used if they can't be read from the trained model.
DEFAULT_CATEGORIES = {
    "occupation": ["Professional", "Self_Employed", "Student", "Retired"],
    "city_tier": ["Tier_1", "Tier_2", "Tier_3"],
}

# Colours for the three kinds of money in a plan.
KIND_COLORS = {"Need": "#3B82F6", "Want": "#F59E0B", "Savings": "#14B8A6"}

st.set_page_config(
    page_title="BudgetPlanner",
    page_icon="💰",
    layout="wide",
)


# ============================================================
# THEME
# ============================================================
# .streamlit/config.toml defines a dark and a light theme, and the
# ⋮ menu switches between them. Streamlit starts on "System" by
# default, so on a visitor's first visit this sets their choice to
# "Dark" (a choice they make later is kept). It also tags <html>
# with data-bp-theme="dark"/"light" from the real background colour,
# so the custom CSS below follows the theme switch straight away.

st.html(
    """
    <script>
    (function () {
      const w = window;
      if (w.__bpThemeInit) return;
      w.__bpThemeInit = true;

      // Streamlit saves "System" here on load, so our own flag marks
      // whether this browser has had its default set yet.
      const key = "stActiveTheme-" + w.location.pathname + "-v2";
      const flag = "bpDarkDefaultSet";
      if (!w.localStorage.getItem(flag)) {
        w.localStorage.setItem(flag, "1");
        if (JSON.parse(w.localStorage.getItem(key) || '"System"') !== "Dark") {
          w.localStorage.setItem(key, JSON.stringify("Dark"));
          w.location.reload();
          return;
        }
      }

      function tag() {
        const app = w.document.querySelector('[data-testid="stApp"]');
        if (!app) return;
        const m = getComputedStyle(app).backgroundColor.match(/\\d+/g);
        if (!m) return;
        const lum = (0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2]) / 255;
        const mode = lum < 0.5 ? "dark" : "light";
        if (w.document.documentElement.dataset.bpTheme !== mode)
          w.document.documentElement.dataset.bpTheme = mode;
      }
      tag();
      setInterval(tag, 400);
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
    :root, html[data-bp-theme="dark"] {
        --bp-card: #111827;  --bp-border: #1F2937;
        --bp-muted: #94A3B8; --bp-shadow: 0 4px 18px rgba(0,0,0,.35);
        --bp-chip-ok-bg: rgba(34,197,94,.16);  --bp-chip-ok: #86EFAC;
        --bp-chip-no-bg: rgba(239,68,68,.16);  --bp-chip-no: #FCA5A5;
        --bp-result-bg: linear-gradient(120deg, rgba(20,184,166,.18), rgba(59,130,246,.18));
        --bp-result-border: rgba(45,212,191,.35);
        --bp-result-label: #5EEAD4; --bp-result-value: #F0FDFA;
        --bp-hero: linear-gradient(120deg, #0F766E 0%, #0E7490 55%, #1E40AF 100%);
        --bp-hero-shadow: 0 10px 30px rgba(20,184,166,.18);
        --bp-chart-text: #E5E7EB;
    }
    html[data-bp-theme="light"] {
        --bp-card: #FFFFFF;  --bp-border: #E5E7EB;
        --bp-muted: #6B7280; --bp-shadow: 0 2px 10px rgba(17,24,39,.05);
        --bp-chip-ok-bg: #DCFCE7; --bp-chip-ok: #166534;
        --bp-chip-no-bg: #FEE2E2; --bp-chip-no: #991B1B;
        --bp-result-bg: linear-gradient(120deg, #ECFDF5, #EFF6FF);
        --bp-result-border: #A7F3D0;
        --bp-result-label: #047857; --bp-result-value: #064E3B;
        --bp-hero: linear-gradient(120deg, #0F766E 0%, #0E7490 55%, #1D4ED8 100%);
        --bp-hero-shadow: 0 10px 30px rgba(15,118,110,.25);
        --bp-chart-text: #1F2937;
    }

    .block-container { padding-top: 3.5rem; max-width: 1200px; }

    .hero {
        background: var(--bp-hero);
        color: #fff; border-radius: 18px; padding: 1.8rem 2.2rem;
        margin-bottom: 1.4rem; box-shadow: var(--bp-hero-shadow);
    }
    .hero h1 { color: #fff; margin: 0; font-size: 2.2rem; font-weight: 800; }
    .hero p  { color: rgba(255,255,255,.88); margin: .35rem 0 0; font-size: 1.05rem; }

    div[data-testid="stMetric"] {
        background: var(--bp-card); border: 1px solid var(--bp-border);
        border-radius: 14px; padding: 1rem 1.2rem; box-shadow: var(--bp-shadow);
        min-height: 135px;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: .8rem; text-transform: uppercase; letter-spacing: .05em;
        color: var(--bp-muted);
    }
    div[data-testid="stMetricValue"] { font-weight: 700; }

    .stTabs [role="tablist"] {
        gap: .4rem; background: var(--bp-card); padding: .35rem;
        border-radius: 12px; border: 1px solid var(--bp-border);
        width: fit-content; margin-bottom: .6rem; box-shadow: var(--bp-shadow);
    }
    .stTabs [data-testid="stTab"] {
        border-radius: 9px; padding: .45rem 1.1rem; height: auto;
    }
    .stTabs [data-testid="stTab"][aria-selected="true"] { background: #0F766E; }
    .stTabs [data-testid="stTab"][aria-selected="true"] p { color: #fff; }

    /* Cards: bordered containers that hold a .card-marker */
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .card-marker) {
        background: var(--bp-card); border-radius: 16px;
        border-color: var(--bp-border); box-shadow: var(--bp-shadow);
        padding: 1.1rem 1.3rem;
    }
    div[data-testid="stElementContainer"]:has(.card-marker) { display: none; }

    .section-title { font-size: 1.05rem; font-weight: 700; margin: 0 0 .2rem; }
    .section-sub   { color: var(--bp-muted); font-size: .9rem; margin: 0 0 .8rem; }

    .chip {
        display: inline-block; padding: .25rem .7rem; margin: .2rem .25rem .2rem 0;
        border-radius: 999px; font-size: .85rem; font-weight: 600;
    }
    .chip-ok { background: var(--bp-chip-ok-bg); color: var(--bp-chip-ok); }
    .chip-no { background: var(--bp-chip-no-bg); color: var(--bp-chip-no); }

    .big-result {
        background: var(--bp-result-bg); border: 1px solid var(--bp-result-border);
        border-radius: 16px; padding: 1.4rem 1.6rem; text-align: center;
    }
    .big-result .label { color: var(--bp-result-label); font-weight: 600;
                         text-transform: uppercase; letter-spacing: .06em;
                         font-size: .8rem; }
    .big-result .value { font-size: 2.6rem; font-weight: 800;
                         color: var(--bp-result-value); }

    div[data-testid="stImage"] img { border-radius: 12px; }

    /* Chart labels follow the theme switch without a rerun */
    .vega-embed text { fill: var(--bp-chart-text) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def money(value):
    return f"₹{value:,.0f}"


def section(title, subtitle=""):
    st.markdown(f'<p class="section-title">{title}</p>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="section-sub">{subtitle}</p>',
                    unsafe_allow_html=True)


def card():
    """A bordered card container."""
    box = st.container(border=True)
    box.markdown('<span class="card-marker"></span>', unsafe_allow_html=True)
    return box


# ============================================================
# MODEL
# ============================================================

@st.cache_resource
def load_model():
    """Return the saved model bundle, or None if it hasn't been trained."""
    if not MODEL_PATH.exists():
        return None
    import joblib

    model = joblib.load(MODEL_PATH)
    if "pipeline" not in model:
        return None
    return model


def model_inputs(model):
    """Return (features, numeric_features, {categorical_feature: choices})."""
    preprocessor = model["pipeline"].named_steps["preprocessor"]
    features = list(preprocessor.feature_names_in_)

    categorical = {}
    for _, transformer, columns in preprocessor.transformers_:
        if transformer == "drop" or isinstance(transformer, str):
            continue
        encoder = transformer
        if hasattr(transformer, "named_steps"):
            encoder = next(
                (s for s in transformer.named_steps.values()
                 if hasattr(s, "categories_")),
                None,
            )
        if encoder is not None and hasattr(encoder, "categories_"):
            for column, cats in zip(columns, encoder.categories_):
                categorical[column] = [str(c) for c in cats]

    for column in features:
        if column in DEFAULT_CATEGORIES and column not in categorical:
            categorical[column] = DEFAULT_CATEGORIES[column]

    numeric = [f for f in features if f not in categorical]
    return features, numeric, categorical


# ============================================================
# TAB 1: BUDGET PLANNER
# ============================================================

def budget_planner_tab():
    column_config = {
        "name": st.column_config.TextColumn("Item", required=True),
        "priority": st.column_config.NumberColumn(
            "Priority", min_value=1, max_value=10, step=1, required=True,
            help="10 = most important",
        ),
        "cost": st.column_config.NumberColumn(
            "Cost (₹)", min_value=0, step=100, required=True, format="₹%d"
        ),
    }

    with card():
        section("1 · Your month",
                "How much you have, and how much you'd like to keep.")
        col1, col2 = st.columns(2)
        budget = col1.number_input(
            "Monthly budget (₹)", min_value=0.0, value=50000.0, step=1000.0
        )
        savings_goal = col2.number_input(
            "Savings goal (₹)", min_value=0.0, value=10000.0, step=500.0,
        )

    with card():
        section("2 · Needs and wants",
                "Add, edit or delete rows. Needs are funded first, then "
                "wants, highest priority first.")
        left, right = st.columns(2)
        with left:
            st.markdown("🏠 **Needs**")
            needs_df = st.data_editor(
                pd.DataFrame({
                    "name": ["Rent", "Groceries", "Utilities", "Transport"],
                    "priority": [10, 9, 8, 7],
                    "cost": [15000, 8000, 3000, 2500],
                }),
                column_config=column_config, num_rows="dynamic",
                width="stretch", hide_index=True, key="needs",
            )
        with right:
            st.markdown("🎉 **Wants**")
            wants_df = st.data_editor(
                pd.DataFrame({
                    "name": ["Eating out", "Streaming subscriptions",
                             "New shoes"],
                    "priority": [6, 4, 3],
                    "cost": [3000, 800, 6000],
                }),
                column_config=column_config, num_rows="dynamic",
                width="stretch", hide_index=True, key="wants",
            )

    def to_items(df, kind):
        df = df.dropna(subset=["name", "priority", "cost"])
        return [
            Item(str(r.name), int(r.priority), float(r.cost), kind)
            for r in df.itertuples(index=False)
        ]

    try:
        plan = plan_budget(
            budget, savings_goal,
            to_items(needs_df, "Need"), to_items(wants_df, "Want"),
        )
    except ValueError as error:
        st.error(str(error), icon="⚠️")
        return

    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
    section("3 · Your plan")

    total_items = len(plan.funded) + len(plan.unfunded)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Budget", money(plan.budget))
    m2.metric("Spending", money(plan.spent))
    m3.metric("Total savings", money(plan.total_savings),
              delta=f"+{money(plan.leftover)} over goal"
              if plan.leftover > 0 else None)
    m4.metric("Items funded", f"{len(plan.funded)} / {total_items}")

    used = plan.spent / plan.budget if plan.budget else 0
    st.progress(min(used, 1.0),
                text=f"{used:.0%} of your budget is spent, "
                     f"{1 - used:.0%} is saved")

    left, right = st.columns([3, 2], gap="medium")

    with left, card():
        section("Step by step",
                "What gets paid, in order, and what's left after each.")
        rows = [
            {"Item": i.name, "Type": i.kind, "Priority": i.priority,
             "Cost": i.cost, "Left after": remaining}
            for i, remaining in plan.steps
        ]
        if rows:
            st.dataframe(
                pd.DataFrame(rows), hide_index=True, width="stretch",
                column_config={
                    "Cost": st.column_config.NumberColumn(format="₹%d"),
                    "Left after": st.column_config.ProgressColumn(
                        format="₹%d", min_value=0,
                        max_value=max(plan.budget - plan.savings_goal, 1),
                    ),
                },
            )
        chips = "".join(
            f'<span class="chip chip-ok">✓ {i.name}</span>'
            for i in plan.funded
        ) + "".join(
            f'<span class="chip chip-no">✗ {i.name} · {money(i.cost)}</span>'
            for i in plan.unfunded
        )
        st.markdown(chips, unsafe_allow_html=True)
        if plan.unfunded:
            st.caption("Red items don't fit in what's left of your budget.")

    with right, card():
        section("Where the money goes")
        breakdown = pd.DataFrame(
            [{"Item": i.name, "Type": i.kind, "Amount": i.cost}
             for i in plan.funded]
            + [{"Item": "Savings", "Type": "Savings",
                "Amount": plan.total_savings}]
        )
        totals = breakdown.groupby("Type", as_index=False)["Amount"].sum()
        base = alt.Chart(totals)
        arcs = (
            base
            .mark_arc(innerRadius=72, outerRadius=115, cornerRadius=6,
                      padAngle=0.02)
            .encode(
                theta="Amount:Q",
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(domain=list(KIND_COLORS),
                                    range=list(KIND_COLORS.values())),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=["Type", alt.Tooltip("Amount:Q", format=",.0f")],
            )
        )
        center = alt.Chart(pd.DataFrame({"t": [money(plan.budget)]})).mark_text(
            fontSize=20, fontWeight="bold"
        ).encode(text="t:N")
        donut = (
            (arcs + center)
            .properties(height=290, background="transparent")
            .configure_view(stroke=None)
        )
        st.altair_chart(donut, width="stretch", theme=None)

        if plan.funded:
            shopping_list = "\n".join(f"- {i.name}: {money(i.cost)}"
                                      for i in plan.funded)
            st.download_button(
                "⬇  Download this month's plan",
                data=f"Buy these items this month:\n{shopping_list}\n\n"
                     f"Total spending: {money(plan.spent)}\n"
                     f"Total savings: {money(plan.total_savings)}\n",
                file_name="budget_plan.txt",
                width="stretch",
            )


# ============================================================
# TAB 2: SAVINGS PREDICTOR
# ============================================================

def result_box(label, value):
    st.markdown(
        f'<div class="big-result"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def predictor_tab():
    model = load_model()

    if model is None:
        st.info(
            "**No trained model yet.** Download the Kaggle dataset into "
            "`data/raw/`, run `python src/data_preprocessing.py` and "
            "`python src/model_training.py`, then reload. Until then, "
            "here is a quick estimate.",
            icon="🤖",
        )
        with card():
            section("Quick savings estimate")
            c1, c2 = st.columns(2)
            income = c1.number_input("Monthly income (₹)", min_value=0.0,
                                     value=40000.0, step=1000.0)
            pct = c2.slider("Desired savings %", 0.0, 50.0, 10.0, 0.5)
        result_box("Estimated monthly savings", money(income * pct / 100))
        return

    target = model.get("target_column", "savings")
    features, numeric, categorical = model_inputs(model)

    core = [f for f in numeric if not f.startswith("potential_savings")]
    advanced = [f for f in numeric if f.startswith("potential_savings")]

    with st.form("predict"):
        section(f"Predict your {target.replace('_', ' ')}",
                "Fill in your monthly figures, then press Predict.")
        values = {}
        cols = st.columns(3)
        for idx, feature in enumerate(list(categorical) + core):
            label = feature.replace("_", " ").title()
            col = cols[idx % 3]
            if feature in categorical:
                values[feature] = col.selectbox(label, categorical[feature])
            elif feature in ("age", "dependents"):
                values[feature] = col.number_input(
                    label, min_value=0, value=30 if feature == "age" else 0,
                    step=1)
            else:
                values[feature] = col.number_input(
                    label, min_value=0.0, value=0.0, step=500.0)

        if advanced:
            with st.expander("Potential savings by category (optional)"):
                acols = st.columns(3)
                for idx, feature in enumerate(advanced):
                    label = (feature.replace("potential_savings_", "")
                             .replace("_", " ").title())
                    values[feature] = acols[idx % 3].number_input(
                        label, min_value=0.0, value=0.0, step=100.0)

        submitted = st.form_submit_button("Predict", type="primary",
                                          width="stretch")

    if submitted:
        frame = pd.DataFrame([values])[features]
        prediction = float(model["pipeline"].predict(frame)[0])
        result_box(f"Predicted {target.replace('_', ' ')}",
                   money(prediction))

    results = model.get("model_results")
    if results is not None:
        with st.expander("Model evaluation"):
            st.dataframe(pd.DataFrame(results), hide_index=True)


# ============================================================
# TAB 3: INSIGHTS
# ============================================================

def insights_tab():
    results_path = REPORTS_DIR / "model_results.csv"
    if results_path.exists():
        results = pd.read_csv(results_path)
        section("Model comparison",
                "How each model did on the test set.")
        cols = st.columns(len(results))
        for col, row in zip(cols, results.itertuples(index=False)):
            col.metric(row.model, f"R² {row.R2:.3f}",
                       f"MAE {row.MAE:,.0f} · RMSE {row.RMSE:,.0f}",
                       delta_color="off", delta_arrow="off")

    figures = [
        ("Numerical distributions", "numerical_distributions.png"),
        ("Categorical distributions", "categorical_distributions.png"),
        ("Correlation heatmap", "correlation_heatmap.png"),
    ]
    available = [(t, FIGURES_DIR / f) for t, f in figures
                 if (FIGURES_DIR / f).exists()]
    if available:
        st.markdown("<div style='height:.6rem'></div>",
                    unsafe_allow_html=True)
        section("Exploring the data",
                "20,000 records of Indian personal finance and spending.")
        for tab, (_, path) in zip(st.tabs([t for t, _ in available]),
                                  available):
            with tab:
                st.image(str(path), width="stretch")

    summary_path = REPORTS_DIR / "numerical_summary.csv"
    if summary_path.exists():
        with st.expander("Numerical summary table"):
            st.dataframe(pd.read_csv(summary_path, index_col=0))


# ============================================================
# LAYOUT
# ============================================================

st.markdown(
    """
    <div class="hero">
      <h1>💰 BudgetPlanner</h1>
      <p>Plan your month, predict your savings and see where your money goes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["📋  Budget Planner", "🔮  Savings Predictor",
                            "📊  Insights"])
with tab1:
    budget_planner_tab()
with tab2:
    predictor_tab()
with tab3:
    insights_tab()
