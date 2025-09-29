import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# -------------------- 1. Data Initialization (Based on Project Report & Code Structure) --------------------

# --- A. CORE COMPARISON DATA: Final Evaluation Metrics (Gamma Demand Scenario) ---
# NOTE: This data is taken directly from the comparison bar chart and narrative in the Final Report
comparison_data = pd.DataFrame({
    'Agent': ['Double Q-learning', 'Double DQN', 'Random'],
    'Service Level (%)': [98.4, 99.1, 100.0],
    'Stockouts L1': [2.3, 0.0, 0.0],
    'Stockouts L2': [0.0, 3.7, 0.0],
    'Stockouts L3': [0.6, 0.0, 0.0],
    'Stockouts Retail': [2.3, 4.2, 0.0],
    'Ep. Length (days)': [11.5, 18.9, 11.5],
    # Total Stockouts: Sum of location stockouts (used for KPI card)
    'Total Stockouts': [5.2, 7.9, 0.0] 
}).set_index('Agent')


# --- B. DOUBLE DQN PROGRESSION DATA: Time-Series Trends (Mocked to match report graphs) ---
# NOTE: This function mimics the stabilization/convergence seen in the report over 10,000 episodes.
def load_ddqn_log_mock():
    # Use 100 points for smooth plotting over 10,000 episodes
    episodes = np.arange(1, 10001, 100)
    n_points = len(episodes)
    
    # Rewards: Oscillate high after early convergence (~6000 episodes)
    rewards = np.concatenate([
        np.random.uniform(20000, 30000, 60),
        np.random.uniform(30000, 40000, n_points - 60)
    ]) * 20 # Scaled to fit reported high reward numbers (~800k)
    
    # TD Error: Drops significantly and stabilizes after 3000 episodes
    td_error_initial = 1.5e6 * np.exp(-episodes/1500)
    td_error_stable = np.random.uniform(0.1e5, 0.2e5, n_points)
    td_error = np.where(episodes < 3000, td_error_initial, td_error_stable)

    # Service Levels: A is highest/most stable; C is lower/more volatile
    sl_a = 99.5 + np.random.normal(0, 0.1, n_points)
    sl_b = 97.0 + np.random.normal(0, 0.5, n_points)
    sl_c = 95.0 + np.random.normal(0, 0.8, n_points)
    
    ddqn_log_mock = pd.DataFrame({
        'Episode': episodes,
        'Total_Reward': rewards,
        'TD_Error': td_error,
        'Service_Level_A': sl_a.clip(95, 100), # Min 95%
        'Service_Level_B': sl_b.clip(90, 100),
        'Service_Level_C': sl_c.clip(85, 100),
        # Inventory Turnover: Fluctuates around 5-6 turns
        'Inventory_Turnover': np.maximum(5, 5.5 + np.sin(episodes/1000) * 0.5 + np.random.normal(0, 0.1, n_points))
    })
    return ddqn_log_mock

ddqn_log = load_ddqn_log_mock()


# -------------------- 2. STREAMLIT LAYOUT & VISUALIZATIONS --------------------

st.set_page_config(layout="wide", page_title="RL Inventory Optimization Dashboard")

# --- Title and Project Overview ---
st.title("📦 Smart Inventory Reordering Dashboard")
st.markdown("### Reinforcement Learning for Multi-Echelon FMCG Supply Chain Optimization")
st.markdown(
    """
    This application visualizes the performance of Reinforcement Learning agents (**Double DQN** and **Double Q-learning**) 
    in optimizing inventory across a complex multi-echelon FMCG supply chain under **Gamma Distributed Demand**.
    """
)
st.markdown("---")

# 3. Sidebar: Controls and Setup
with st.sidebar:
    st.title("Simulation Controls")
    st.markdown("**Agent Logic:** Double DQN, Double Q-learning (TDAgent), Random Baseline")
    selected_agent = st.selectbox(
        "Select Agent for Detailed Analysis", 
        ('Double DQN', 'Double Q-learning', 'Random'),
        index=0 
    )
    st.markdown(f"---")
    st.header("Environment Setup")
    st.markdown(f"* **Topology:** 3 Suppliers (X, Y, Z) $\\rightarrow$ 3 Warehouses $\\rightarrow$ 1 Retail Store")
    st.markdown(f"* **Demand Model:** Gamma Distribution (Volatile/Right-Skewed)")
    st.markdown(f"* **Core Strategy:** **ABC Analysis** (Type A prioritized) embedded in the reward function.")
    st.markdown(f"* **State Space:** Enhanced with 26 dynamic features per SKU (Seasonal, Trend, Volatility, etc.).")
    st.markdown(f"---")


# 4. Executive Summary and Comparison
st.header("Executive Summary: Double DQN vs. Baselines (Gamma Demand)")
ddqn_metrics = comparison_data.loc['Double DQN']

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(label="Overall Service Level", 
              value=f"{ddqn_metrics['Service Level (%)']:.1f}%", 
              delta=f"+0.7% vs Q-learning") 
with col2:
    st.metric(label="Supply Chain Sustainability", 
              value=f"{ddqn_metrics['Ep. Length (days)']:.1f} Days",
              delta=f"**+64% Longer Episodes**") # 18.9 vs 11.5
with col3:
    st.metric(label="Total Avg. Stockouts", 
              value=f"{ddqn_metrics['Total Stockouts']:.1f} Occasions", 
              delta="Targeted Stockouts for Efficiency")
with col4:
    # A-Item Service Level Goal
    sl_a_ddqn = ddqn_log['Service_Level_A'].mean()
    st.metric(label="Avg. A-Item Service Level", 
              value=f"{sl_a_ddqn:.2f}%",
              delta="Highest Priority Maintained")


# --- Core Comparison Bar Chart ---
st.subheader("Comparison of Key Metrics: Double DQN's Strategic Advantage")

# Prepare data for plotting (long format)
metrics_to_plot = comparison_data[['Service Level (%)', 'Stockouts Retail', 'Ep. Length (days)']].reset_index()
metrics_long = pd.melt(metrics_to_plot, id_vars='Agent', var_name='Metric', value_name='Value')

fig_comp = px.bar(
    metrics_long,
    x='Agent',
    y='Value',
    color='Agent', # Color by agent for clarity
    facet_col='Metric',
    facet_col_wrap=3,
    barmode='group',
    category_orders={"Metric": ['Service Level (%)', 'Ep. Length (days)', 'Stockouts Retail']},
    color_discrete_map={
        'Double DQN': '#A23B72', 
        'Double Q-learning': '#2E86AB', 
        'Random': '#F18F01'
    }
)
fig_comp.update_layout(height=400, title_text='Comparison of Key Metrics: Double Q-learning vs Double DQN vs Random Agent')
fig_comp.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
st.plotly_chart(fig_comp, use_container_width=True)

st.markdown(
    """
    * **Sustainability:** Double DQN sustains the chain for **~64% longer episodes** (18.9 days vs 11.5 days), proving its policy is more stable and robust to the volatile Gamma demand.
    * **Efficiency vs. Service:** The Random Agent's perfect $100.0\%$ SL comes at the cost of massive **over-ordering** (short episode length), making it economically inefficient.
    * **Strategic Stockouts:** Double DQN concentrates minor stockouts (L2/Retail) while achieving perfect zero stockouts at L1 and L3, validating its **ABC prioritization** strategy.
    """
)

st.markdown("---")


# 5. Detailed Progression Analysis
if selected_agent == 'Double DQN':
    st.header(f"Detailed Training Analysis: {selected_agent}")
    st.markdown("Metrics tracked over **10,000 episodes** show the agent successfully converging and stabilizing its policy.")
    
    col_r, col_td, col_sl = st.columns(3)

    # 5A. Training Rewards Progression
    with col_r:
        fig_rewards = px.line(ddqn_log, x='Episode', y='Total_Reward', title='Training Rewards Progression')
        fig_rewards.update_layout(height=300, title_font_size=14)
        st.plotly_chart(fig_rewards, use_container_width=True)
        st.markdown(f"**Convergence:** Rewards stabilize after **~6000 episodes**, indicating the agent has converged on a near-optimal policy.")

    # 5B. TD Error Progression
    with col_td:
        fig_td = px.line(ddqn_log, x='Episode', y='TD_Error', title='TD Error Progression (Log Scale)')
        fig_td.update_yaxes(type="log")
        fig_td.update_layout(height=300, title_font_size=14)
        st.plotly_chart(fig_td, use_container_width=True)
        st.markdown(f"**Learning Stability:** TD Error reduces significantly and stabilizes after **~3000 episodes**, showing successful deep learning and reduced overestimation bias.")

    # 5C. Service Level by SKU
    with col_sl:
        fig_sl = px.line(
            ddqn_log, 
            x='Episode', 
            y=['Service_Level_A', 'Service_Level_B', 'Service_Level_C'], 
            title='Service Level by SKU',
            labels={'value': 'Service Level (%)', 'variable': 'SKU Type'}
        )
        fig_sl.update_layout(height=300, title_font_size=14)
        st.plotly_chart(fig_sl, use_container_width=True)
        st.markdown(f"**ABC Alignment:** Type A (high-value) service remains highest and most stable, validating the learned prioritization strategy.")

    col_it, col_empty = st.columns(2)
    with col_it:
        # 5D. Inventory Turnover Rate
        fig_it = px.line(ddqn_log, x='Episode', y='Inventory_Turnover', title='Inventory Turnover Rate')
        fig_it.update_layout(height=300, title_font_size=14)
        st.plotly_chart(fig_it, use_container_width=True)
        st.markdown(f"**Working Capital:** The rate fluctuates around **5-6 turns/year**, highlighting this as a key area for future improvement (FMCG target is 8-10 turns/year).")


elif selected_agent in ['Double Q-learning', 'Random']:
    st.header(f"Detailed Analysis: {selected_agent}")
    st.info("The full training progression logs (Rewards, TD Error) are only required/available for the Double DQN agent. The summary comparison above captures the final performance of the baseline agents.")


st.markdown("---")


# 6. Quantifying Business Value
st.header("💰 Quantifying Business Value (FMCG Focus)")
st.markdown("Translating the reinforcement learning efficiency gains into tangible financial and operational improvements:")

col_b1, col_b2, col_b3 = st.columns(3)

with col_b1:
    st.subheader("Inventory Cost Reduction")
    st.markdown(f"""
    * **Efficiency Gain:** Policy optimization (TD Error reduction) leads to an estimated **2–3% efficiency gain** by minimizing overstock/stockout penalties.
    * **Value:** For a mid-size FMCG distributor (₹500 Cr annual sales), this translates to **₹10–15 Cr annual efficiency gain**.
    """)

with col_b2:
    st.subheader("Working Capital Release")
    st.markdown(f"""
    * **Current Rate:** Inventory Turnover Rate is **5–6 turns/year** (too low for FMCG).
    * **Goal:** Improving ITR towards **8–10 turns/year** frees up an estimated **₹10–15 Cr cash flow** in tied-up inventory.
    """)

with col_b3:
    st.subheader("Lost Sales & Resilience")
    st.markdown(f"""
    * **Stability Metric:** Double DQN's superior episode length (+64%) means the policy is **robust** to environment volatility.
    * **Value:** Stable high service levels prevent consumer switching and shelf unavailability, avoiding an estimated **₹2–3 Cr in annual lost sales**.
    """)

st.markdown("---")
st.caption("Dashboard based on the final report of the IIM Inventory Optimization Project. Progression data reflects the trends described in the final report.")