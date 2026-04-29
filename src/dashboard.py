import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from data_preprocessing import CMAPSSDataLoader, DataPreprocessor, FeatureEngineer, get_feature_names

DATA_DIR   = ROOT / 'data'
OUTPUT_DIR = ROOT / 'outputs'
MODEL_DIR  = OUTPUT_DIR / 'models'
EDA_DIR    = OUTPUT_DIR / 'eda'

st.set_page_config(
    page_title="Turbofan RUL Prediction System",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {font-size: 2.2rem; font-weight: 700; color: #1f4e79; margin-bottom: 0.5rem;}
    .sub-header  {font-size: 1.1rem; color: #555; margin-bottom: 1.5rem;}
    .alert-critical {background-color: #ff4b4b; color: white; padding: 1rem; border-radius: 8px; margin: 0.5rem 0; text-align: center;}
    .alert-warning  {background-color: #ffa726; color: white; padding: 1rem; border-radius: 8px; margin: 0.5rem 0; text-align: center;}
    .alert-caution  {background-color: #ffee58; color: #333; padding: 1rem; border-radius: 8px; margin: 0.5rem 0; text-align: center;}
    .alert-healthy  {background-color: #66bb6a; color: white; padding: 1rem; border-radius: 8px; margin: 0.5rem 0; text-align: center;}
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {padding: 10px 20px; border-radius: 8px 8px 0 0; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    loader = CMAPSSDataLoader(str(DATA_DIR))
    df_train = loader.load_train('FD001')
    df_test  = loader.load_test('FD001')
    rul      = loader.load_rul('FD001')
    return df_train, df_test, rul

@st.cache_data
def load_predictions():
    path = OUTPUT_DIR / 'test_predictions.csv'
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data
def load_comparison():
    path = OUTPUT_DIR / 'model_comparison.csv'
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_resource
def load_models():
    models = {}
    for name, fname in [('Linear Regression', 'linear_regression.pkl'),
                         ('Random Forest', 'random_forest.pkl'),
                         ('XGBoost', 'xgboost.pkl')]:
        p = MODEL_DIR / fname
        if p.exists():
            models[name] = joblib.load(p)
    return models


def health_status(rul):
    """Return status label and colour based on predicted RUL."""
    if rul <= 20:
        return "CRITICAL", "#ff4b4b", "🔴"
    elif rul <= 50:
        return "WARNING", "#ffa726", "🟠"
    elif rul <= 80:
        return "CAUTION", "#ffee58", "🟡"
    else:
        return "HEALTHY", "#66bb6a", "🟢"


def page_home():
    st.markdown('<p class="main-header">✈️ Turbofan Engine RUL Prediction System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predictive Maintenance Dashboard — NASA C-MAPSS FD001 Dataset</p>', unsafe_allow_html=True)

    df_train, df_test, rul = load_data()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Training Engines", df_train['Unit'].nunique())
    col2.metric("Test Engines", df_test['Unit'].nunique())
    col3.metric("Total Sensors", 21)
    col4.metric("Mean Lifetime", f"{df_train.groupby('Unit')['Cycle'].max().mean():.0f} cycles")
    col5.metric("Mean Test RUL", f"{np.mean(rul):.0f} cycles")

    st.markdown("---")

    preds = load_predictions()
    if preds is not None and 'LSTM' in preds.columns:
        st.subheader("Fleet Health Overview (LSTM Predictions)")
        lstm_preds = preds['LSTM'].values

        col1, col2, col3, col4 = st.columns(4)
        critical = int(np.sum(lstm_preds <= 20))
        warning  = int(np.sum((lstm_preds > 20) & (lstm_preds <= 50)))
        caution  = int(np.sum((lstm_preds > 50) & (lstm_preds <= 80)))
        healthy  = int(np.sum(lstm_preds > 80))

        col1.markdown(f'<div class="alert-critical"><h2>{critical}</h2>Critical (RUL ≤ 20)</div>', unsafe_allow_html=True)
        col2.markdown(f'<div class="alert-warning"><h2>{warning}</h2>Warning (20 < RUL ≤ 50)</div>', unsafe_allow_html=True)
        col3.markdown(f'<div class="alert-caution"><h2>{caution}</h2>Caution (50 < RUL ≤ 80)</div>', unsafe_allow_html=True)
        col4.markdown(f'<div class="alert-healthy"><h2>{healthy}</h2>Healthy (RUL > 80)</div>', unsafe_allow_html=True)

        fig = px.histogram(preds, x='LSTM', nbins=25,
                           title='Fleet RUL Distribution (LSTM)',
                           labels={'LSTM': 'Predicted RUL (cycles)', 'count': 'Number of Engines'},
                           color_discrete_sequence=['#667eea'])
        fig.add_vline(x=20, line_dash="dash", line_color="red", annotation_text="Critical Threshold")
        fig.add_vline(x=50, line_dash="dash", line_color="orange", annotation_text="Warning Threshold")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    ### System Overview
    This dashboard provides real-time monitoring and predictive maintenance capabilities for a fleet of
    turbofan engines. The system uses machine learning models trained on the NASA C-MAPSS dataset to
    predict the Remaining Useful Life (RUL) of each engine, enabling proactive maintenance scheduling
    and cost optimization.

    **Navigate using the sidebar** to explore engine-level analysis, model comparisons,
    cost-benefit analysis, and exploratory data analysis visualizations.
    """)


def page_engine_analysis():
    st.header("🔍 Individual Engine Analysis")

    df_train, df_test, rul = load_data()
    preds = load_predictions()

    engine_ids = sorted(df_test['Unit'].unique())
    engine_id = st.sidebar.selectbox("Select Engine ID", engine_ids, index=0)

    engine_data = df_test[df_test['Unit'] == engine_id].sort_values('Cycle')
    actual_rul = rul[engine_id - 1]

    col1, col2, col3 = st.columns(3)
    col1.metric("Engine ID", engine_id)
    col2.metric("Recorded Cycles", len(engine_data))
    col3.metric("Actual RUL", f"{actual_rul} cycles")

    if preds is not None:
        st.subheader("RUL Predictions")
        pred_row = preds.iloc[engine_id - 1]
        model_cols = [c for c in preds.columns if c != 'Actual_RUL']
        cols = st.columns(len(model_cols))
        for i, model_name in enumerate(model_cols):
            pred_val = pred_row[model_name]
            status, color, emoji = health_status(pred_val)
            delta = pred_val - actual_rul
            cols[i].metric(f"{model_name}", f"{pred_val:.1f} cycles",
                          delta=f"{delta:+.1f} vs actual", delta_color="normal")
            cols[i].markdown(f"{emoji} **{status}**")

    st.subheader("Sensor Degradation Trends")
    sensor_cols = [c for c in engine_data.columns if c.startswith('Sensor') and '_' not in c]

    selected_sensors = st.multiselect("Select sensors to display",
                                       sensor_cols,
                                       default=['Sensor2', 'Sensor3', 'Sensor4', 'Sensor7', 'Sensor11', 'Sensor12'][:len(sensor_cols)])

    if selected_sensors:
        fig = make_subplots(rows=len(selected_sensors), cols=1,
                           shared_xaxes=True,
                           subplot_titles=selected_sensors,
                           vertical_spacing=0.04)
        colors = px.colors.qualitative.Set2
        for i, sensor in enumerate(selected_sensors):
            fig.add_trace(
                go.Scatter(x=engine_data['Cycle'], y=engine_data[sensor],
                           mode='lines', name=sensor,
                           line=dict(color=colors[i % len(colors)], width=1.5)),
                row=i + 1, col=1
            )
        fig.update_layout(height=200 * len(selected_sensors), showlegend=False,
                         title_text=f"Engine {engine_id} – Sensor Readings Over Time")
        fig.update_xaxes(title_text="Cycle", row=len(selected_sensors), col=1)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("View Raw Sensor Data"):
        st.dataframe(engine_data, use_container_width=True, height=300)


def page_model_comparison():
    st.header("📊 Model Performance Comparison")

    comparison = load_comparison()
    preds = load_predictions()

    if comparison is None:
        st.error("Model comparison data not found. Run the pipeline first.")
        return

    st.subheader("Performance Metrics Summary")
    st.dataframe(comparison.style.highlight_min(subset=['RMSE', 'MAE', 'NASA_Score'], color='#c8e6c9')
                                  .highlight_max(subset=['R2'], color='#c8e6c9'),
                 use_container_width=True)

    st.subheader("Visual Comparison")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(comparison, x='Model', y='RMSE', color='Model',
                     title='RMSE (Lower is Better)',
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(comparison, x='Model', y='MAE', color='Model',
                     title='MAE (Lower is Better)',
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(comparison, x='Model', y='R2', color='Model',
                     title='R² Score (Higher is Better)',
                     color_discrete_sequence=px.colors.qualitative.Bold)
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:

        comp_copy = comparison.copy()
        comp_copy['NASA_Score_Log'] = np.log10(comp_copy['NASA_Score'].clip(lower=1))
        fig = px.bar(comp_copy, x='Model', y='NASA_Score_Log', color='Model',
                     title='NASA Score – log₁₀ (Lower is Better)',
                     color_discrete_sequence=px.colors.qualitative.Vivid)
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    if preds is not None:
        st.subheader("Predicted vs Actual RUL")
        model_cols = [c for c in preds.columns if c != 'Actual_RUL']
        selected_model = st.selectbox("Select Model", model_cols, index=model_cols.index('LSTM') if 'LSTM' in model_cols else 0)

        fig = px.scatter(preds, x='Actual_RUL', y=selected_model,
                        title=f'{selected_model}: Predicted vs Actual RUL',
                        labels={'Actual_RUL': 'Actual RUL', selected_model: 'Predicted RUL'},
                        color_discrete_sequence=['#667eea'])
        max_val = max(preds['Actual_RUL'].max(), preds[selected_model].max()) + 10
        fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val],
                                mode='lines', name='Perfect Prediction',
                                line=dict(color='red', dash='dash')))
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance")
    col1, col2 = st.columns(2)
    rf_img = EDA_DIR / 'feature_importance_random_forest.png'
    xgb_img = EDA_DIR / 'feature_importance_xgboost.png'
    if rf_img.exists():
        col1.image(str(rf_img), caption='Random Forest', use_column_width=True)
    if xgb_img.exists():
        col2.image(str(xgb_img), caption='XGBoost', use_column_width=True)


def page_cost_benefit():
    st.header("💰 Cost-Benefit Analysis")

    preds = load_predictions()
    if preds is None or 'LSTM' not in preds.columns:
        st.error("Predictions not available. Run the pipeline first.")
        return

    st.markdown("""
    This analysis compares the estimated maintenance costs under three strategies:
    **Reactive** (fix when broken), **Scheduled** (fixed intervals), and
    **Predictive** (using this RUL prediction system).
    """)

    st.sidebar.subheader("Cost Parameters")
    cost_failure   = st.sidebar.number_input("Unplanned Failure Cost ($)", value=500_000, step=50_000)
    cost_scheduled = st.sidebar.number_input("Scheduled Maintenance Cost ($)", value=50_000, step=5_000)
    cost_predictive = st.sidebar.number_input("Predictive Maintenance Cost ($)", value=60_000, step=5_000)
    fleet_size     = st.sidebar.number_input("Fleet Size", value=100, step=10)

    lstm_preds = preds['LSTM'].values

    critical = int(np.sum(lstm_preds <= 20))
    warning  = int(np.sum((lstm_preds > 20) & (lstm_preds <= 50)))
    healthy  = int(np.sum(lstm_preds > 50))

    reactive_cost = fleet_size * cost_failure * 0.15
    scheduled_cost = fleet_size * ((206 / 150) * cost_scheduled + cost_failure * 0.05)
    predictive_cost = (critical * cost_predictive * 1.2 +
                       warning * cost_predictive +
                       healthy * cost_scheduled * 0.3 +
                       fleet_size * cost_failure * 0.02)

    costs = {
        'Reactive': reactive_cost,
        'Scheduled': scheduled_cost,
        'Predictive (This System)': predictive_cost
    }

    col1, col2, col3 = st.columns(3)
    col1.metric("Reactive Cost", f"${reactive_cost:,.0f}")
    col2.metric("Scheduled Cost", f"${scheduled_cost:,.0f}")
    col3.metric("Predictive Cost", f"${predictive_cost:,.0f}",
                delta=f"-${reactive_cost - predictive_cost:,.0f} vs Reactive",
                delta_color="inverse")

    fig = go.Figure(data=[
        go.Bar(x=list(costs.keys()), y=list(costs.values()),
               marker_color=['#ff4b4b', '#ffa726', '#66bb6a'],
               text=[f"${v:,.0f}" for v in costs.values()],
               textposition='auto')
    ])
    fig.update_layout(title='Maintenance Cost Comparison',
                     yaxis_title='Total Cost ($)',
                     height=450)
    st.plotly_chart(fig, use_container_width=True)

    savings_vs_reactive  = reactive_cost - predictive_cost
    savings_vs_scheduled = scheduled_cost - predictive_cost
    pct_reactive  = (savings_vs_reactive / reactive_cost) * 100 if reactive_cost > 0 else 0
    pct_scheduled = (savings_vs_scheduled / scheduled_cost) * 100 if scheduled_cost > 0 else 0

    st.subheader("Savings Summary")
    st.markdown(f"""
    | Comparison | Savings | Percentage |
    |---|---|---|
    | Predictive vs Reactive | **${savings_vs_reactive:,.0f}** | **{pct_reactive:.1f}%** |
    | Predictive vs Scheduled | **${savings_vs_scheduled:,.0f}** | **{pct_scheduled:.1f}%** |
    """)

    st.markdown("---")
    st.subheader("Maintenance Schedule Recommendations")

    schedule_data = []
    for i in range(len(lstm_preds)):
        rul_val = lstm_preds[i]
        status, color, emoji = health_status(rul_val)
        if rul_val <= 20:
            action = "IMMEDIATE maintenance required"
            priority = 1
        elif rul_val <= 50:
            action = "Schedule maintenance within 2 weeks"
            priority = 2
        elif rul_val <= 80:
            action = "Monitor closely, plan maintenance"
            priority = 3
        else:
            action = "No action needed"
            priority = 4
        schedule_data.append({
            'Engine': i + 1,
            'Predicted RUL': f"{rul_val:.0f}",
            'Status': f"{emoji} {status}",
            'Recommended Action': action,
            'Priority': priority
        })

    schedule_df = pd.DataFrame(schedule_data).sort_values('Priority')
    st.dataframe(schedule_df.drop(columns=['Priority']), use_container_width=True, height=400)


def page_eda():
    st.header("📈 Exploratory Data Analysis")

    eda_files = [
        ('data_overview.png', 'Dataset Overview'),
        ('sensor_distributions_training.png', 'Sensor Distributions (Training Set)'),
        ('degradation_patterns.png', 'Engine Degradation Patterns'),
        ('sensor_correlations.png', 'Sensor Correlation Matrix'),
        ('operational_settings.png', 'Operational Settings Distribution'),
        ('rul_vs_sensors.png', 'Last-Cycle Sensor Values vs Engine Lifetime'),
        ('predictions_scatter.png', 'Predicted vs Actual RUL (All Models)'),
        ('residuals_histogram.png', 'Residual Distributions'),
        ('feature_importance_random_forest.png', 'Feature Importance (Random Forest)'),
        ('feature_importance_xgboost.png', 'Feature Importance (XGBoost)'),
    ]

    for filename, title in eda_files:
        filepath = EDA_DIR / filename
        if filepath.exists():
            st.subheader(title)
            st.image(str(filepath), use_column_width=True)


def page_about():
    st.header("ℹ️ About This System")
    st.markdown("""
    ### Remaining Useful Life (RUL) Prediction System

    **Project**: Capstone Project (CS5998) – Master of Data Science & AI  
    **University**: University of Moratuwa, Department of Computer Science & Engineering

    ---

    ### Dataset
    The NASA C-MAPSS dataset (FD001) contains run-to-failure simulation data from 100 turbofan
    engines under a single operating condition with a single fault mode (HPC degradation).
    Each engine has 21 sensor measurements and 3 operational settings recorded at each cycle.

    ### Models Implemented
    | Model | Type | Description |
    |---|---|---|
    | Linear Regression | Baseline | Simple linear model for benchmarking |
    | Random Forest | Baseline | Ensemble of decision trees |
    | XGBoost | Advanced | Gradient-boosted decision trees with regularisation |
    | LSTM | Advanced | Long Short-Term Memory neural network for sequence modelling |

    ### Feature Engineering
    - **Rolling window statistics** (windows: 5, 10, 20 cycles): mean and standard deviation
    - **Rate-of-change features**: first differences per sensor per engine
    - **Degradation indicators**: normalised cycle position
    - **Cross-sensor fusion**: mean, std, max, min, range across all sensors

    ### Evaluation Metrics
    - **RMSE** (Root Mean Squared Error): Measures average prediction error magnitude
    - **MAE** (Mean Absolute Error): Average absolute difference between predicted and actual RUL
    - **R² Score**: Proportion of variance explained by the model
    - **NASA Score**: Asymmetric scoring function that penalises late predictions more heavily

    ### Technology Stack
    - **Python 3.11** with scikit-learn, XGBoost, TensorFlow/Keras
    - **Streamlit** for interactive dashboard
    - **Plotly** for interactive visualizations
    - **Pandas / NumPy** for data manipulation

    ### References
    1. A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft
       Engine Run-to-Failure Simulation," PHM 2008.
    2. NASA Prognostics Center of Excellence Data Repository.
    3. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," KDD 2016.
    4. S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," Neural Computation, 1997.
    """)

def main():
    st.sidebar.title("Navigation")
    pages = {
        "🏠 Home": page_home,
        "🔍 Engine Analysis": page_engine_analysis,
        "📊 Model Comparison": page_model_comparison,
        "💰 Cost-Benefit Analysis": page_cost_benefit,
        "📈 EDA Visualizations": page_eda,
        "ℹ️ About": page_about,
    }
    selection = st.sidebar.radio("Go to", list(pages.keys()))
    pages[selection]()

    st.sidebar.markdown("---")
    st.sidebar.markdown("**RUL Prediction System**")
    st.sidebar.markdown("NASA C-MAPSS FD001 Dataset")


if __name__ == '__main__':
    main()
