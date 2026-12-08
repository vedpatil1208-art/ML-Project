import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# 1. PAGE CONFIGURATION & CUSTOM STYLING
st.set_page_config(
    page_title="HR Fair Salary Benchmarking Tool",
    page_icon="⚖️",
    layout="wide"
)

# Injecting CSS to reduce top margin padding so title is not cut off
st.markdown("""
<style>
    .block-container {
        padding-top: 2.2rem !important;
    }
</style>
""", unsafe_allow_html=True)

# --- 2. CACHED PIPELINE GENERATION AND MODEL TRAINING ---
@st.cache_resource
def build_fair_model():
    # Generate Synthetic HR Dataset with built-in gender and proxy biases
    np.random.seed(42)
    n_samples = 300

    experience = np.round(np.random.uniform(0.0, 15.0, n_samples), 1)
    skills = np.random.randint(1, 11, n_samples)
    education = np.random.choice([1, 2, 3], size=n_samples, p=[0.5, 0.35, 0.15]) # 1=Bachelors, 2=Masters, 3=PhD
    city_cost = np.random.choice([1, 2, 3], size=n_samples, p=[0.3, 0.4, 0.3])    # 1=Tier-3, 2=Tier-2, 3=Tier-1
    role_level = np.random.randint(1, 6, n_samples)                                # L1 to L5

    gender_group = np.random.choice(['Group A', 'Group B'], size=n_samples, p=[0.6, 0.4])

    # Simulation of proxy variable career gap
    career_gap = []
    for gender in gender_group:
        if gender == 'Group A':
            gap = np.random.choice([0, 6, 12, 18], p=[0.7, 0.2, 0.08, 0.02])
        else:
            gap = np.random.choice([0, 6, 12, 18], p=[0.3, 0.3, 0.25, 0.15])
        career_gap.append(gap)
    career_gap = np.array(career_gap)

    # Biased ground truth salary generation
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

    # Build model solely on fair components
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

# Instantiate resources
model, mae, fairness_metrics, df = build_fair_model()

# Define clean labels for UI dropdowns
educ_labels = ["Bachelor's", "Master's", "PhD"]
city_labels = ["Tier-3 City (Small/Medium Hub)", "Tier-2 City (Growing Hub)", "Tier-1 Metro (Large/Mega City)"]
role_labels = ["L1 - Entry level (Junior)", "L2 - Intermediate (Associate)", "L3 - Experienced (Specialist)", "L4 - Advanced (Lead)", "L5 - Expert (Principal)"]

# --- 3. SESSION STATE FOR PRESET BUTTONS ---
if 'exp' not in st.session_state:
    st.session_state.exp = 5.0
if 'skills' not in st.session_state:
    st.session_state.skills = 5
if 'educ' not in st.session_state:
    st.session_state.educ = "Master's"
if 'city' not in st.session_state:
    st.session_state.city = "Tier-2 City (Growing Hub)"
if 'role' not in st.session_state:
    st.session_state.role = "L3 - Experienced (Specialist)"

def set_preset(exp, skills, educ, city, role):
    st.session_state.exp = exp
    st.session_state.skills = skills
    st.session_state.educ = educ
    st.session_state.city = city
    st.session_state.role = role

# App Header
st.title("⚖️ HR Fair Salary Benchmarking Tool")
st.markdown("### AI-Powered, Auditable Salary Assessment free from Systemic Historical Pay Gaps")

# Collapsible Quick-Start Guide
with st.expander("ℹ️ New here? How this tool works in 30 seconds"):
    st.write("""
    1. **Pick a Profile:** Choose one of the quick preset buttons below or fine-tune your parameters in the left sidebar.
    2. **Review the Fair Salary:** Let our machine learning algorithm calculate an objective point target and range without historical biases.
    3. **Compare Against Market Offer:** Type in an external market offer to see if it stands within our audit-vetted fair boundaries.
    """)

# One-click Presets
st.subheader("⚡ One-Click Sample Profiles")
col_btn1, col_btn2, col_btn3 = st.columns(3)
with col_btn1:
    st.button("🎓 Entry-Level Graduate", use_container_width=True,
              on_click=set_preset, args=(1.0, 7, "Bachelor's", "Tier-2 City (Growing Hub)", "L1 - Entry level (Junior)"))
with col_btn2:
    st.button("💼 Mid-Level Specialist", use_container_width=True,
              on_click=set_preset, args=(5.0, 9, "Master's", "Tier-1 Metro (Large/Mega City)", "L3 - Experienced (Specialist)"))
with col_btn3:
    st.button("🚀 Senior Principal Lead", use_container_width=True,
              on_click=set_preset, args=(12.0, 10, "PhD", "Tier-1 Metro (Large/Mega City)", "L5 - Expert (Principal)"))

# --- 4. SIDEBAR INPUTS ---
st.sidebar.header("⚙️ Candidate Attributes Panel")

exp_input = st.sidebar.slider(
    "Years of Experience", 0.0, 15.0, step=0.5, key="exp",
    help="Total professional work experience in years."
)

skills_input = st.sidebar.slider(
    "Skill Match Score", 1, 10, step=1, key="skills",
    help="Reflects technical evaluation performance, alignment with job requirements, and skill level assessment."
)

educ_input = st.sidebar.selectbox(
    "Highest Level of Education", educ_labels, key="educ",
    help="Candidate's certified academic background level."
)

city_input = st.sidebar.selectbox(
    "Cost-of-living Location Index", city_labels, key="city",
    help="Regional cost index tier based on metropolitan living standard differences."
)

role_input = st.sidebar.selectbox(
    "Target Corporate Role Level", role_labels, key="role",
    help="Corporate grading level defining target operational scope and rank."
)

# Convert inputs back to numerical model standards
educ_map = {"Bachelor's": 1, "Master's": 2, "PhD": 3}
city_map = {"Tier-3 City (Small/Medium Hub)": 1, "Tier-2 City (Growing Hub)": 2, "Tier-1 Metro (Large/Mega City)": 3}
role_map = {"L1 - Entry level (Junior)": 1, "L2 - Intermediate (Associate)": 2, "L3 - Experienced (Specialist)": 3, "L4 - Advanced (Lead)": 4, "L5 - Expert (Principal)": 5}

num_educ = educ_map[educ_input]
num_city = city_map[city_input]
num_role = role_map[role_input]

# Predict targeting calculations
input_vector = pd.DataFrame([[
    exp_input,
    skills_input,
    num_educ,
    num_city,
    num_role
]], columns=['Experience_Years', 'Skills_Score', 'Education_Level', 'City_Cost_Index', 'Role_Level'])

target_salary = model.predict(input_vector)[0]
min_fair_offer = max(4.0, target_salary - mae)
max_fair_offer = target_salary + mae

# Create Application Tabs
tab_recomm, tab_transparency, tab_dataset = st.tabs([
    "🎯 Recommended Salary Range",
    "🛡️ Why This Is Fair",
    "📊 Explore Dataset"
])

# --- TAB 1: RECOMMENDATIONS & CHARTS ---
with tab_recomm:
    st.subheader("Computed Fair Range Benchmark")
    col_met1, col_met2, col_met3 = st.columns(3)
    with col_met1:
        st.metric("Minimum Fair Offer", f"₹ {min_fair_offer:.2f} LPA", help="Target salary minus average model variation (MAE).")
    with col_met2:
        st.metric("Target Fair Salary", f"₹ {target_salary:.2f} LPA", help="Model's objective statistical prediction.")
    with col_met3:
        st.metric("Maximum Fair Offer", f"₹ {max_fair_offer:.2f} LPA", help="Target salary plus average model variation (MAE).")

    # Itemized Factor Breakdown
    st.markdown("---")
    st.subheader("🧱 Visual 'Why This Salary?' Factor Contribution Breakdown")
    st.write("See how each individual attribute adds value to the final baseline recommendation.")

    # Calculate raw additive values based on coefficients
    base_pay = model.intercept_
    exp_contribution = exp_input * model.coef_[0]
    skills_contribution = skills_input * model.coef_[1]
    educ_contribution = num_educ * model.coef_[2]
    city_contribution = num_city * model.coef_[3]
    role_contribution = num_role * model.coef_[4]

    factors = ['Base Starting Pay', 'Years of Experience', 'Skills Score Match', 'Education Degree', 'Office Location Class', 'Organizational Grade']
    contributions = [base_pay, exp_contribution, skills_contribution, educ_contribution, city_contribution, role_contribution]

    # Plot dark-mode friendly horizontal contributions
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_alpha(0.0) # Transparent figure background
    ax.patch.set_alpha(0.0) # Transparent chart axes background

    colors = ['#1e293b' if c < 0 else '#0d9488' for c in contributions]
    bars = ax.barh(factors, contributions, color=colors, height=0.6, edgecolor='#ffffff', linewidth=0.5)

    # Format values on bar
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.3 if width >= 0 else width - 1.5, bar.get_y() + bar.get_height()/2,
                f"+₹{width:.2f} LPA" if width >= 0 else f"-₹{abs(width):.2f} LPA",
                va='center', ha='left', color='#e2e8f0', fontweight='bold', fontsize=9)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#94a3b8')
    ax.spines['bottom'].set_color('#94a3b8')
    ax.tick_params(colors='#94a3b8')
    ax.xaxis.grid(True, linestyle='--', alpha=0.3, color='#94a3b8')
    plt.title('Additive Value Contribution of Selected Profile Attributes', color='#e2e8f0', fontsize=12, pad=15)
    plt.tight_layout()
    st.pyplot(fig)

    # Live offer evaluator
    st.markdown("---")
    st.subheader("🤝 Market Offer Alignment Evaluator")
    st.write("How does an active candidate offer align with the model's computed boundaries?")

    competing_offer = st.number_input(
        "Candidate's Offered / Competing Salary (LPA)",
        min_value=1.0, max_value=60.0, value=float(round(target_salary, 1)), step=0.5
    )

    if competing_offer < min_fair_offer:
        st.warning(f"⚠️ Warning: This offer of ₹{competing_offer:.2f} LPA is BELOW our objective fair salary baseline (₹{min_fair_offer:.2f} LPA).")
    elif competing_offer > max_fair_offer:
        st.info(f"ℹ️ Premium Range: This offer of ₹{competing_offer:.2f} LPA is ABOVE our standard baseline parameters. Ensure specialized/unlisted parameters warrant this premium.")
    else:
        st.success(f"✅ Verified: This offer of ₹{competing_offer:.2f} LPA lies safely within the calculated fair range (₹{min_fair_offer:.2f} to ₹{max_fair_offer:.2f} LPA).")

    # Visualizing current offer vs recommendation range
    fig2, ax2 = plt.subplots(figsize=(9, 2.5))
    fig2.patch.set_alpha(0.0)
    ax2.patch.set_alpha(0.0)

    # Plot range bar
    ax2.plot([min_fair_offer, max_fair_offer], [0, 0], color='#2dd4bf', linewidth=10, solid_capstyle='round', label='Fair Recommendation Band')
    ax2.scatter(target_salary, 0, color='#0d9488', marker='o', s=120, zorder=5, label='Target Base Benchmark')
    ax2.scatter(competing_offer, 0, color='#f43f5e', marker='X', s=150, zorder=6, label='Active Competitor Offer')

    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    ax2.spines['bottom'].set_color('#94a3b8')
    ax2.get_yaxis().set_visible(False)
    ax2.tick_params(colors='#94a3b8')
    ax2.set_xlabel('Salary in INR LPA', color='#94a3b8', fontsize=10)
    ax2.legend(facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0', loc='upper center', bbox_to_anchor=(0.5, -0.4), ncol=3)
    plt.title('Offer Mapping Relative to System Boundaries', color='#e2e8f0', fontsize=12, pad=12)
    plt.tight_layout()
    st.pyplot(fig2)

# --- TAB 2: AUDITING AND PARITY ---
with tab_transparency:
    st.subheader("🛡️ Active Comp Bias Mitigation & Auditable Metrics")
    st.markdown("""
    #### Removing Bias by Design
    Standard statistical prediction tools run the risk of reinforcing existing biases. This model completely excludes **Gender Group** and
    **Career Gap Months** from model features, which prevents the algorithm from inheriting proxy-driven disparities.
    """)

    col_aud1, col_aud2 = st.columns(2)

    with col_aud1:
        st.write("**Biased Historic Group Baselines (Dataset Raw Averages):**")
        bias_table = df.groupby('Gender_Group').agg(
            Count=('Gender_Group', 'count'),
            Mean_Career_Gap_Months=('Career_Gap_Months', 'mean'),
            Mean_Historical_Salary_LPA=('Historical_Salary_LPA', 'mean')
        ).reset_index()
        st.dataframe(bias_table, use_container_width=True)

    with col_aud2:
        st.write("**Current Prediction System Parity Validation:**")
        mean_pred_a = fairness_metrics['Group A']
        mean_pred_b = fairness_metrics['Group B']
        dp_ratio = mean_pred_b / mean_pred_a

        st.metric(label="Calculated Demographic Parity Ratio (Group B / Group A)", value=f"{dp_ratio:.4f}")
        if dp_ratio >= 0.95:
            st.success(f"✅ PASS: Current Parity Ratio stands at {dp_ratio:.2%}, matching the required fair allocation threshold (>= 95%).")
        else:
            st.error(f"❌ FAIL: Demographic Parity is at {dp_ratio:.2%}, below compliant guidelines.")

# --- TAB 3: EXPLORE DATASET ---
with tab_dataset:
    st.subheader("📊 Underlying Training Dataset Exploration")
    st.markdown("Browse raw, anonymized dataset samples used for initial model calibration.")

    # Filtering by role level
    selected_role_filter = st.multiselect(
        "Filter Dataset by Role Level(s):",
        options=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5],
        format_func=lambda x: f"L{x}"
    )

    filtered_df = df[df['Role_Level'].isin(selected_role_filter)]
    st.dataframe(filtered_df, use_container_width=True)

    # Download button
    csv_data = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Full Dataset as CSV",
        data=csv_data,
        file_name='hr_salary_data.csv',
        mime='text/csv'
    )
