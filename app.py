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

st.set_page_config(
    page_title="BudgetPlanner",
    page_icon="💰",
    layout="wide",
)


def money(value):
    return f"₹{value:,.0f}"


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
    """Return (numeric_features, {categorical_feature: choices})."""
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
    st.subheader("Monthly Budget Planner")
    st.caption(
        "List your needs and wants with a priority from 1 to 10 "
        "(10 = most important). Needs are funded first, then wants, "
        "highest priority first. Whatever is left goes to savings."
    )

    col1, col2 = st.columns(2)
    budget = col1.number_input(
        "Monthly budget (₹)", min_value=0.0, value=50000.0, step=1000.0
    )
    savings_goal = col2.number_input(
        "Amount you want to save (₹)", min_value=0.0, value=10000.0,
        step=500.0,
    )

    column_config = {
        "name": st.column_config.TextColumn("Item", required=True),
        "priority": st.column_config.NumberColumn(
            "Priority", min_value=1, max_value=10, step=1, required=True
        ),
        "cost": st.column_config.NumberColumn(
            "Cost (₹)", min_value=0, step=100, required=True
        ),
    }

    left, right = st.columns(2)
    with left:
        st.markdown("**Needs**")
        needs_df = st.data_editor(
            pd.DataFrame({
                "name": ["Rent", "Groceries", "Utilities", "Transport"],
                "priority": [10, 9, 8, 7],
                "cost": [15000, 8000, 3000, 2500],
            }),
            column_config=column_config,
            num_rows="dynamic",
            width="stretch",
            key="needs",
        )
    with right:
        st.markdown("**Wants**")
        wants_df = st.data_editor(
            pd.DataFrame({
                "name": ["Eating out", "Streaming subscriptions", "New shoes"],
                "priority": [6, 4, 3],
                "cost": [3000, 800, 6000],
            }),
            column_config=column_config,
            num_rows="dynamic",
            width="stretch",
            key="wants",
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
        st.error(str(error))
        return

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Budget", money(plan.budget))
    m2.metric("Spending", money(plan.spent))
    m3.metric("Total savings", money(plan.total_savings),
              delta=f"{money(plan.leftover)} over goal")
    m4.metric("Items funded",
              f"{len(plan.funded)} / {len(plan.funded) + len(plan.unfunded)}")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Your plan**")
        rows = [
            {"Item": i.name, "Type": i.kind, "Priority": i.priority,
             "Cost": i.cost, "Left after": remaining, "Status": "✅ Funded"}
            for i, remaining in plan.steps
        ] + [
            {"Item": i.name, "Type": i.kind, "Priority": i.priority,
             "Cost": i.cost, "Left after": None,
             "Status": "❌ Over budget"}
            for i in plan.unfunded
        ]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Cost": st.column_config.NumberColumn(format="₹%d"),
                "Left after": st.column_config.NumberColumn(format="₹%d"),
            },
        )
    with right:
        st.markdown("**Where the money goes**")
        breakdown = pd.DataFrame(
            {"Amount": [i.cost for i in plan.funded] + [plan.total_savings]},
            index=[i.name for i in plan.funded] + ["Savings"],
        )
        st.bar_chart(breakdown, horizontal=True)

    if plan.funded:
        shopping_list = "\n".join(f"- {i.name}: {money(i.cost)}"
                                  for i in plan.funded)
        st.download_button(
            "Download this month's list",
            data=f"Buy these items this month:\n{shopping_list}\n\n"
                 f"Total spending: {money(plan.spent)}\n"
                 f"Total savings: {money(plan.total_savings)}\n",
            file_name="budget_plan.txt",
        )


# ============================================================
# TAB 2: SAVINGS PREDICTOR
# ============================================================

def predictor_tab():
    st.subheader("Savings Predictor")
    model = load_model()

    if model is None:
        st.warning(
            "No trained model found at `models/budget_model.joblib`. "
            "Download the Kaggle dataset into `data/raw/`, then run:\n\n"
            "```\npython src/data_preprocessing.py\n"
            "python src/model_training.py\n```\n\n"
            "and reload this page. Until then, here is a simple estimate."
        )
        c1, c2 = st.columns(2)
        income = c1.number_input("Monthly income (₹)", min_value=0.0,
                                 value=40000.0, step=1000.0)
        pct = c2.slider("Desired savings %", 0.0, 50.0, 10.0, 0.5)
        st.metric("Estimated desired savings", money(income * pct / 100))
        return

    target = model.get("target_column", "savings")
    features, numeric, categorical = model_inputs(model)

    st.caption(
        f"Predicts **{target.replace('_', ' ')}** with the trained "
        "model. Fill in your monthly figures."
    )

    core = [f for f in numeric if not f.startswith("potential_savings")]
    advanced = [f for f in numeric if f.startswith("potential_savings")]

    with st.form("predict"):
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

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        frame = pd.DataFrame([values])[features]
        prediction = float(model["pipeline"].predict(frame)[0])
        st.metric(f"Predicted {target.replace('_', ' ').title()}",
                  money(prediction))

    results = model.get("model_results")
    if results is not None:
        with st.expander("Model evaluation"):
            st.dataframe(pd.DataFrame(results), hide_index=True)


# ============================================================
# TAB 3: INSIGHTS
# ============================================================

def insights_tab():
    st.subheader("Dataset & Model Insights")
    st.caption("From the EDA and training reports in `reports/`.")

    results_path = REPORTS_DIR / "model_results.csv"
    if results_path.exists():
        results = pd.read_csv(results_path)
        st.markdown("**Model comparison**")
        cols = st.columns(len(results))
        for col, row in zip(cols, results.itertuples(index=False)):
            col.metric(row.model, f"R² {row.R2:.3f}",
                       f"MAE {row.MAE:,.0f}", delta_color="off")
        st.dataframe(results, hide_index=True)

    figures = [
        ("Numerical distributions", "numerical_distributions.png"),
        ("Categorical distributions", "categorical_distributions.png"),
        ("Correlation heatmap", "correlation_heatmap.png"),
    ]
    for title, filename in figures:
        path = FIGURES_DIR / filename
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), width="stretch")

    summary_path = REPORTS_DIR / "numerical_summary.csv"
    if summary_path.exists():
        with st.expander("Numerical summary"):
            st.dataframe(pd.read_csv(summary_path, index_col=0))


# ============================================================
# LAYOUT
# ============================================================

st.title("💰 BudgetPlanner")
st.caption("Plan your monthly budget, predict savings and explore "
           "spending patterns.")

tab1, tab2, tab3 = st.tabs(["Budget Planner", "Savings Predictor",
                            "Insights"])
with tab1:
    budget_planner_tab()
with tab2:
    predictor_tab()
with tab3:
    insights_tab()
