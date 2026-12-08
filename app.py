import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# Set Page Config
st.set_page_config(
    page_title="HR Fair Salary Benchmarking Tool",
    page_icon="⚖️",
    layout="wide"
)

# --- CACHED MODEL TRAINING PIPELINE ---
@st.cache_resource
def load_data_and_train_model():
    np.random.seed(42)
    n_samples = 300

    experience = np.round(np.random.uniform(0.0, 15.0, n_samples), 1)
    skills = np.random.randint(1, 11, n_samples)
    education = np.random.choice([1, 2, 3], size=n_samples, p=[0.5, 0.35, 0.15])
    city_cost = np.random.choice([1, 2, 3], size=n_samples, p=[0.3, 0.4, 0.3])
    role_level = np.random.randint(1, 6, n_samples)

    gender_group = np.random.choice(['Group A', 'Group B'], size=n_samples, p=[0.6, 0.4])

    career_gap = []
    for gender in gender_group:
        if gender == 'Group A':
            gap = np.random.choice([0, 6, 12, 18], p=[0.7, 0.2, 0.08, 0.02])
        else:
            gap = np.random.choice([0, 6, 12, 18], p=[0.3, 0.3, 0.25, 0.15])
        career_gap.append(gap)
    career_gap = np.array(career_gap)

    base_salary = 5.0 + (experience * 1.5) + (skills * 0.8) + (education * 2.0) + (city_cost * 1.2) + (role_level * 3.0)
    gender_penalty = np.where(gender_group == 'Group B', -1.8, 0.0)
    gap_penalty = -0.08 * career_gap
    noise = np.random.normal(0, 1.0, n_samples)

    historical_salary = base_salary + gender_penalty + gap_penalty + noise
    historical_salary = np.round(np.clip(historical_salary, 4.0, 50.0), 2)

    df = pd.DataFrame({
        'Experience_Years': experience,
        'Skills_Score': skills,
        'Education_Level': education,
        'City_Cost_Index': city_cost,
        'Role_Level': role_level,
        'Career_Gap_Months': career_gap,
        'Gender_Group': gender_group,
        'Historical_Salary_LPA': historical_salary
    })

    fair_features = ['Experience_Years', 'Skills_Score', 'Education_Level', 'City_Cost_Index', 'Role_Level']
    X = df[fair_features]
    y = df['Historical_Salary_LPA']

    X_train, X_test, y_train, y_test, gender_train, gender_test = train_test_split(
        X, y, df['Gender_Group'], test_size=0.2, random_state=42, stratify=df['Role_Level']
    )

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)

    eval_df = pd.DataFrame({
        'Gender_Group': gender_test,
        'Predicted_Salary': y_pred
    })
    fairness_metrics = eval_df.groupby('Gender_Group')['Predicted_Salary'].mean().to_dict()

    return model, mae, fairness_metrics, df

# Load artifacts
model, mae, fairness_metrics, raw_df = load_data_and_train_model()

# --- STREAMLIT UI ---
st.title("⚖️ HR Fair Salary Benchmarking Tool")
st.markdown("""
This application is a **Bias-Free Auditable Compensation Planner**. It uses Ridge Regression trained exclusively
on objective, job-relevant skills and experience to eliminate systemic gender and career gap pay discrepancies.
""")

# Sidebar - Live Compensations Predictor Inputs
st.sidebar.header("🔍 Candidate Compensations Planner")

exp_input = st.sidebar.slider("Experience (Years)", 0.0, 15.0, 5.0, 0.5)
skills_input = st.sidebar.slider("Skills Score (1-10)", 1, 10, 5)
educ_label = st.sidebar.selectbox("Education Level", ["Bachelor's", "Master's", "PhD"])
city_label = st.sidebar.selectbox("City Cost of Living", ["Tier-3 City (Low)", "Tier-2 Hub (Medium)", "Tier-1 Metro (High)"])
role_label = st.sidebar.selectbox("Role Level", ["L1 - Junior", "L2 - Associate", "L3 - Specialist", "L4 - Lead", "L5 - Principal"])

educ_map = {"Bachelor's": 1, "Master's": 2, "PhD": 3}
city_map = {"Tier-3 City (Low)": 1, "Tier-2 Hub (Medium)": 2, "Tier-1 Metro (High)": 3}
role_map = {"L1 - Junior": 1, "L2 - Associate": 2, "L3 - Specialist": 3, "L4 - Lead": 4, "L5 - Principal": 5}

input_data = pd.DataFrame([[
    exp_input,
    skills_input,
    educ_map[educ_label],
    city_map[city_label],
    role_map[role_label]
]], columns=['Experience_Years', 'Skills_Score', 'Education_Level', 'City_Cost_Index', 'Role_Level'])

predicted_salary = model.predict(input_data)[0]
lower_band = predicted_salary - mae
upper_band = predicted_salary + mae

tab_calc, tab_audit = st.tabs(["🎯 Live Salary Calculator", "🛡️ Transparency & Fairness Audit"])

with tab_calc:
    st.header("Salary Recommendation & Market Alignment")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Recommended Point Salary", value=f"₹ {predicted_salary:.2f} LPA")
    with col2:
        st.metric(label="Fair Band Lower Range (Point - MAE)", value=f"₹ {lower_band:.2f} LPA")
    with col3:
        st.metric(label="Fair Band Upper Range (Point + MAE)", value=f"₹ {upper_band:.2f} LPA")

    st.markdown("---")
    st.subheader("External Market Comparison")
    market_benchmark_input = st.number_input("External Market Benchmark for this Role (LPA)", min_value=1.0, max_value=60.0, value=22.0, step=0.5)

    fig, ax = plt.subplots(figsize=(10, 3))
    y_pos = [0]
    error = [[predicted_salary - lower_band], [upper_band - predicted_salary]]

    ax.errorbar(predicted_salary, y_pos, xerr=error, fmt='o', color='teal',
                elinewidth=4, capsize=10, label='Fair Recommended Band (±1 MAE)', markersize=10)
    ax.scatter(market_benchmark_input, y_pos, color='crimson', marker='X', s=180, zorder=5, label='Market Benchmark')

    ax.set_yticks([])
    ax.set_xlabel('Salary in INR LPA', fontsize=12)
    ax.set_title('Configured Candidate Band vs External Market Benchmark', fontsize=14, pad=15)
    ax.legend(loc='lower right')
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig)

with tab_audit:
    st.header("Model Transparency & Algorithmic Parity Report")
    st.markdown("""
    We enforce systemic fairness by **completely excluding** gender and historical proxy variables (like career gap durations)
    from model parameterization. Below is the active algorithmic audit.
    """)

    col_coef, col_parity = st.columns(2)

    with col_coef:
        st.subheader("Model Coefficients")
        coeff_df = pd.DataFrame({
            'Feature': ['Experience Years', 'Skills Score', 'Education Level', 'City Cost Index', 'Role Level'],
            'Weight (LPA)': model.coef_
        })
        st.dataframe(coeff_df, use_container_width=True)

    with col_parity:
        st.subheader("Active Demographic Parity Ratio Check")
        mean_pred_a = fairness_metrics['Group A']
        mean_pred_b = fairness_metrics['Group B']
        dp_ratio = mean_pred_b / mean_pred_a

        st.metric(label="Demographic Parity Ratio (Group B / Group A)", value=f"{dp_ratio:.4f}")

        if dp_ratio >= 0.95:
            st.success(f"✅ PASS: Active parity ratio of {dp_ratio:.2%} satisfies the fair benchmarking allocation threshold (>= 95%).")
        else:
            st.error(f"❌ FAIL: Demographic disparity ratio of {dp_ratio:.2%} is below requirements.")
