import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# 1. PAGE SETUP
st.set_page_config(
    page_title="Salary Calculator",
    page_icon="💼",
    layout="wide"
)

# Inject custom styling to prevent title cutoff
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem !important;
    }
</style>
""", unsafe_allow_html=True)

# --- 2. PIPELINE & CACHED TRAINING ---
@st.cache_resource
def get_model_and_data():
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

model, mae, fairness_metrics, df = get_model_and_data()

# --- 3. SESSION STATE FOR PRESETS & MANUAL OFFERS ---
if 'exp' not in st.session_state:
    st.session_state.exp = 5.0
if 'skills' not in st.session_state:
    st.session_state.skills = "Average (5/10)"
if 'educ' not in st.session_state:
    st.session_state.educ = "Master's"
if 'city' not in st.session_state:
    st.session_state.city = "Tier 2 (Growing Hub)"
if 'role' not in st.session_state:
    st.session_state.role = "L3 - Specialist"
if 'tested_offer' not in st.session_state:
    st.session_state.tested_offer = 35.0

def load_preset(exp, skills, educ, city, role, offer_val):
    st.session_state.exp = exp
    st.session_state.skills = skills
    st.session_state.educ = educ
    st.session_state.city = city
    st.session_state.role = role
    st.session_state.tested_offer = float(offer_val)

# Header
st.title("💼 Fair Salary Calculator")
st.markdown("An objective, bias-free compensation planner based exclusively on job-relevant parameters.")

# Preset Buttons row
col_p1, col_p2, col_p3 = st.columns(3)
with col_p1:
    st.button("Junior Grad", use_container_width=True, on_click=load_preset,
              args=(1.0, "Strong (8/10)", "Bachelor's", "Tier 2 (Growing Hub)", "L1 - Junior", 19.0))
with col_p2:
    st.button("Mid-Level", use_container_width=True, on_click=load_preset,
              args=(5.0, "Strong (8/10)", "Master's", "Tier 1 (Metro)", "L3 - Specialist", 35.0))
with col_p3:
    st.button("Senior Lead", use_container_width=True, on_click=load_preset,
              args=(12.0, "Expert (10/10)", "PhD", "Tier 1 (Metro)", "L5 - Principal", 48.0))

# --- 4. SIDEBAR ---
st.sidebar.header("Candidate Details")

exp_input = st.sidebar.slider("Experience (Years)", 0.0, 15.0, step=0.5, key="exp")

skills_input = st.sidebar.selectbox("Skill Assessment Rating",
                                     ["Basic (3/10)", "Average (5/10)", "Strong (8/10)", "Expert (10/10)"],
                                     key="skills")

educ_input = st.sidebar.selectbox("Education", ["Bachelor's", "Master's", "PhD"], key="educ")

city_input = st.sidebar.selectbox("City Tier", ["Tier 3 (Small City)", "Tier 2 (Growing Hub)", "Tier 1 (Metro)"], key="city")

role_input = st.sidebar.selectbox("Job Level",
                                    ["L1 - Junior", "L2 - Associate", "L3 - Specialist", "L4 - Lead", "L5 - Principal"],
                                    key="role")

# Convert inputs
skill_map = {"Basic (3/10)": 3, "Average (5/10)": 5, "Strong (8/10)": 8, "Expert (10/10)": 10}
educ_map = {"Bachelor's": 1, "Master's": 2, "PhD": 3}
city_map = {"Tier 3 (Small City)": 1, "Tier 2 (Growing Hub)": 2, "Tier 1 (Metro)": 3}
role_map = {"L1 - Junior": 1, "L2 - Associate": 2, "L3 - Specialist": 3, "L4 - Lead": 4, "L5 - Principal": 5}

input_data = pd.DataFrame([[
    exp_input,
    skill_map[skills_input],
    educ_map[educ_input],
    city_map[city_input],
    role_map[role_input]
]], columns=['Experience_Years', 'Skills_Score', 'Education_Level', 'City_Cost_Index', 'Role_Level'])

# Inference
pred = model.predict(input_data)[0]
low_end = max(4.0, pred - mae)
high_end = pred + mae

# --- 5. TABS INTERFACE ---
tab1, tab2 = st.tabs(["💰 Salary Estimate", "🛡️ Bias & Data Check"])

with tab1:
    # Metric Cards
    st.markdown("### Target Range Recommendations")
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        st.metric("Low End", f"₹ {low_end:.2f} LPA")
    with col_c2:
        st.metric("Recommended Salary", f"₹ {pred:.2f} LPA")
    with col_c3:
        st.metric("High End", f"₹ {high_end:.2f} LPA")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Attributes Contribution")
        st.caption(f"Total Predicted Salary = ₹ {pred:.2f} LPA")

        vals = [
            model.intercept_,
            exp_input * model.coef_[0],
            skill_map[skills_input] * model.coef_[1],
            educ_map[educ_input] * model.coef_[2],
            city_map[city_input] * model.coef_[3],
            role_map[role_input] * model.coef_[4]
        ]

        labels = [
            "Starting Base Pay",
            f"Experience ({exp_input:.1f} yrs)",
            f"Skills ({skills_input.split(' ')[0]})",
            f"Education ({educ_input})",
            f"Location ({city_input.split(' ')[0]} {city_input.split(' ')[1]})",
            f"Job Level ({role_input.split(' ')[0]})"
        ]

        # Percentage Calculation
        pcts = [(v / pred) * 100 for v in vals]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)

        # Distinct colors for each bar
        bar_colors = ['#475569', '#3b82f6', '#06b6d4', '#10b981', '#f59e0b', '#8b5cf6']
        bars = ax.barh(labels, vals, color=bar_colors, height=0.55, edgecolor='#ffffff', linewidth=0.3)

        for b, pct in zip(bars, pcts):
            w = b.get_width()
            ax.text(w + 0.3 if w >= 0 else w - 2.5, b.get_y() + b.get_height()/2,
                    f"+₹{w:.2f} LPA  ({pct:.0f}%)" if w >= 0 else f"-₹{abs(w):.2f} LPA  ({pct:.0f}%)",
                    va='center', ha='left', color='#e2e8f0', fontsize=9, fontweight='semibold')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#94a3b8')
        ax.spines['bottom'].set_color('#94a3b8')
        ax.tick_params(colors='#94a3b8', labelsize=9)
        ax.xaxis.grid(True, linestyle=':', alpha=0.3, color='#94a3b8')
        plt.tight_layout()
        st.pyplot(fig)

    with col_right:
        st.subheader("Test a Candidate / Market Offer")
        st.caption("Enter a candidate's expected compensation or a competing offer to audit alignment against range boundaries.")

        # Store offer in state
        offer = st.number_input("Compare a Market Offer (₹ LPA)", min_value=1.0, max_value=60.0, step=0.5, key="tested_offer")

        diff_val = offer - pred
        diff_pct = (diff_val / pred) * 100

        st.metric(
            label="Tested Offer vs. Recommended Target",
            value=f"₹ {offer:.2f} LPA",
            delta=f"₹ {diff_val:+.2f} LPA ({diff_pct:+.1f}%)",
            delta_color="normal" if abs(diff_pct) < 15 else "inverse"
        )

        # Verdict definition
        if offer < low_end:
            st.markdown("<span style='color:#ef4444; font-weight:bold; font-size:18px;'>Too Low</span> &nbsp;&bull;&nbsp; Offer stands below recommended range guidelines.", unsafe_allow_html=True)
        elif offer > high_end:
            st.markdown("<span style='color:#f59e0b; font-weight:bold; font-size:18px;'>Above Fair Band</span> &nbsp;&bull;&nbsp; Offer exceeds standard fair benchmarking limits.", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#10b981; font-weight:bold; font-size:18px;'>Within Fair Band</span> &nbsp;&bull;&nbsp; Offer lies securely inside objective standard boundaries.", unsafe_allow_html=True)

        # Extract Historical average for selected Job Level
        selected_level_code = role_map[role_input]
        level_avg_salary = df[df['Role_Level'] == selected_level_code]['Historical_Salary_LPA'].mean()

        # Range Plotting comparing 4 points
        fig2, ax2 = plt.subplots(figsize=(8, 2.5))
        fig2.patch.set_alpha(0.0)
        ax2.patch.set_alpha(0.0)

        # Recommended Fair Band shaded span
        ax2.axvspan(low_end, high_end, color='#0f766e', alpha=0.3, label='Recommended Range')

        # Plotting the 4 comparative points
        ax2.scatter([pred], [0], color='#0d9488', s=120, zorder=5, label='Target Recommended')
        ax2.scatter([level_avg_salary], [0], color='#3b82f6', s=120, zorder=4, label=f'Historical Avg for {role_input.split(" ")[0]}')
        ax2.scatter([offer], [0], color='#ef4444', s=160, marker='X', zorder=6, label='Tested Offer')

        ax2.get_yaxis().set_visible(False)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_visible(False)
        ax2.spines['bottom'].set_color('#94a3b8')
        ax2.tick_params(colors='#94a3b8', labelsize=9)
        ax2.legend(facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0', loc='lower center', bbox_to_anchor=(0.5, -0.65), ncol=2, fontsize=8)
        plt.title("Standard Benchmarks Comparison Map", color='#e2e8f0', fontsize=10, pad=10)
        plt.tight_layout()
        st.pyplot(fig2)

with tab2:
    st.subheader("Algorithmic Fairness Audit")
    st.write("Our pipeline is designed from the ground up to prevent discriminatory feedback loops. We completely exclude \"Gender Group\" and \"Career Gap Months\" from the modeling dataset, isolating purely meritocratic job attributes.")

    mean_pred_a = fairness_metrics['Group A']
    mean_pred_b = fairness_metrics['Group B']
    ratio = mean_pred_b / mean_pred_a

    st.markdown("#### Demographic Parity Benchmark")
    if ratio >= 0.95:
        st.success(f"✅ PASS: Active Demographic Parity Ratio is {ratio:.2%}, exceeding the standard compliance barrier (>= 95%)")
    else:
        st.error(f"❌ DISPARITY DETECTED: Parity Ratio is {ratio:.2%}, falling below critical standards.")

    st.markdown("---")
    st.subheader("Anonymized Base Calibration Data")
    st.dataframe(df, use_container_width=True)
