"""
🌧️ Application Streamlit — Prédiction de Pluie à Paris
=========================================================
Lancement :
    pip install streamlit pandas numpy scikit-learn xgboost mlflow requests joblib plotly shap
    streamlit run app_streamlit.py

Prérequis : avoir exécuté le notebook complet (génère best_model.pkl, scaler.pkl, etc.)
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import os
import json
from datetime import date, timedelta, datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────
# CONFIG PAGE
# ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌧️ Météo Paris — Prédiction Pluie",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        padding: 2.5rem 2rem; border-radius: 16px; margin-bottom: 2rem;
        border: 1px solid rgba(255,255,255,0.08); box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .main-header h1 { font-family: 'IBM Plex Mono', monospace; color: #e8f4fd; font-size: 2.2rem; margin: 0; letter-spacing: -0.02em; }
    .main-header p  { color: #7fb3d3; margin: 0.5rem 0 0; font-size: 1rem; font-weight: 300; }
    .metric-card {
        background: linear-gradient(145deg, #1a2332, #1e2d3d);
        border: 1px solid rgba(100,180,255,0.15); border-radius: 12px;
        padding: 1.5rem; text-align: center; box-shadow: 0 4px 16px rgba(0,0,0,0.3); transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-card .label { color: #7fb3d3; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; margin-bottom: 0.5rem; }
    .metric-card .value { font-family: 'IBM Plex Mono', monospace; font-size: 2rem; font-weight: 600; color: #e8f4fd; line-height: 1.1; }
    .metric-card .sub   { color: #5a8aa8; font-size: 0.75rem; margin-top: 0.3rem; }
    .prediction-box-rain    { background: linear-gradient(135deg,#1a0a0a,#2d1515); border: 2px solid #e74c3c; border-radius: 16px; padding: 2rem; text-align: center; box-shadow: 0 0 40px rgba(231,76,60,0.2); }
    .prediction-box-sun     { background: linear-gradient(135deg,#0a1a0a,#152d15); border: 2px solid #2ecc71; border-radius: 16px; padding: 2rem; text-align: center; box-shadow: 0 0 40px rgba(46,204,113,0.2); }
    .prediction-box-unknown { background: linear-gradient(135deg,#0f1a25,#1a2535); border: 2px solid #3498db; border-radius: 16px; padding: 2rem; text-align: center; }
    .prediction-emoji  { font-size: 4rem; line-height: 1; margin-bottom: 0.5rem; }
    .prediction-label  { font-family: 'IBM Plex Mono', monospace; font-size: 1.6rem; font-weight: 700; color: #e8f4fd; margin: 0.5rem 0; }
    .prediction-proba  { font-family: 'IBM Plex Mono', monospace; font-size: 3rem; font-weight: 700; margin: 0.5rem 0; }
    .rain-color    { color: #e74c3c; }
    .sun-color     { color: #2ecc71; }
    .neutral-color { color: #3498db; }
    .section-title { font-family: 'IBM Plex Mono', monospace; color: #7fb3d3; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.15em; border-bottom: 1px solid rgba(100,180,255,0.15); padding-bottom: 0.5rem; margin-bottom: 1.5rem; margin-top: 2rem; }
    .feature-pill  { display: inline-block; background: rgba(52,152,219,0.15); border: 1px solid rgba(52,152,219,0.3); color: #7fb3d3; padding: 0.2rem 0.7rem; border-radius: 20px; font-size: 0.75rem; margin: 0.2rem; font-family: 'IBM Plex Mono', monospace; }
    .info-box    { background: rgba(52,152,219,0.08); border-left: 3px solid #3498db; border-radius: 0 8px 8px 0; padding: 1rem 1.2rem; margin: 1rem 0; color: #a8c8e0; font-size: 0.9rem; }
    .warning-box { background: rgba(243,156,18,0.08); border-left: 3px solid #f39c12; border-radius: 0 8px 8px 0; padding: 1rem 1.2rem; margin: 1rem 0; color: #d4a84b; font-size: 0.9rem; }
    .error-fp    { background: rgba(231,76,60,0.08);  border-left: 3px solid #e74c3c; border-radius: 0 8px 8px 0; padding: 1rem 1.2rem; margin: 0.5rem 0; color: #e8a090; font-size: 0.88rem; }
    .error-fn    { background: rgba(52,152,219,0.08); border-left: 3px solid #3498db; border-radius: 0 8px 8px 0; padding: 1rem 1.2rem; margin: 0.5rem 0; color: #90bce8; font-size: 0.88rem; }
    .stButton > button { background: linear-gradient(135deg, #2980b9, #3498db); color: white; border: none; border-radius: 8px; padding: 0.6rem 1.5rem; font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; letter-spacing: 0.05em; transition: all 0.2s; box-shadow: 0 4px 12px rgba(52,152,219,0.3); }
    .stButton > button:hover { background: linear-gradient(135deg, #3498db, #5dade2); transform: translateY(-1px); box-shadow: 0 6px 16px rgba(52,152,219,0.4); }
    div[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1b2a, #1a2535); border-right: 1px solid rgba(100,180,255,0.1); }
    .stTabs [data-baseweb="tab"] { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; letter-spacing: 0.05em; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# CONSTANTES & HELPERS
# ──────────────────────────────────────────────────────────
PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_BG       = "rgba(0,0,0,0)"
PLOTLY_PAPER    = "rgba(0,0,0,0)"

HOURLY_VARS = (
    "temperature_2m,relative_humidity_2m,dew_point_2m,"
    "pressure_msl,surface_pressure,cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,"
    "wind_speed_10m,wind_gusts_10m,vapour_pressure_deficit,sunshine_duration,"
    "direct_radiation,shortwave_radiation,precipitation"
)

def hex_to_rgba(hex_color, alpha=1.0):
    color = hex_color.lstrip('#')
    if len(color) != 6: return hex_color
    r, g, b = int(color[0:2],16), int(color[2:4],16), int(color[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

def plotly_dark_layout(fig, title="", height=350):
    fig.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor=PLOTLY_PAPER, plot_bgcolor=PLOTLY_BG,
        title=dict(text=title, font=dict(family="IBM Plex Mono", size=13, color="#7fb3d3")),
        height=height, margin=dict(l=40, r=20, t=50, b=40),
        font=dict(family="IBM Plex Sans", color="#a8c8e0"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    )
    return fig

# ──────────────────────────────────────────────────────────
# CHARGEMENT DES ARTEFACTS
# ──────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    artifacts = {}
    for fname, key in [
        ('best_model.pkl',        'model'),
        ('scaler.pkl',            'scaler'),
        ('feature_columns.pkl',   'features'),
        ('optimal_threshold.pkl', 'threshold'),
        ('train_medians.pkl',     'train_medians'),
    ]:
        artifacts[key] = joblib.load(fname) if os.path.exists(fname) else None
    return artifacts

artifacts   = load_artifacts()
MODEL_LOADED = artifacts['model'] is not None

# ──────────────────────────────────────────────────────────
# RÉCUPÉRATION DONNÉES MÉTÉO
# ──────────────────────────────────────────────────────────
@st.cache_data(ttl=1800)
def fetch_forecast_data():
    url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=48.85&longitude=2.35"
        f"&hourly={HOURLY_VARS}"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
        "precipitation_probability_max,sunshine_duration,wind_speed_10m_max"
        "&timezone=auto&past_days=7&forecast_days=7"
    )
    try:
        r    = requests.get(url, timeout=30)
        data = r.json()
        df_h = pd.DataFrame(data['hourly']); df_h['time'] = pd.to_datetime(df_h['time']); df_h.set_index('time', inplace=True)
        df_d = pd.DataFrame(data['daily']);  df_d['time'] = pd.to_datetime(df_d['time']); df_d.set_index('time', inplace=True)
        return df_h, df_d, None
    except Exception as e:
        return None, None, str(e)

@st.cache_data(ttl=3600)
def fetch_archive_recent(days=30):
    end   = date.today() - timedelta(days=1)
    start = end - timedelta(days=days)
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=48.85&longitude=2.35"
        f"&start_date={start}&end_date={end}"
        f"&hourly={HOURLY_VARS}"
        "&timezone=auto"
    )
    try:
        r    = requests.get(url, timeout=30)
        data = r.json()
        df   = pd.DataFrame(data['hourly']); df['time'] = pd.to_datetime(df['time']); df.set_index('time', inplace=True)
        return df, None
    except Exception as e:
        return None, str(e)

def extract_day_features(df_h, target_date):
    df_day = df_h[df_h.index.date == target_date]
    if len(df_day) == 0: return {}
    def at_h(h):
        rows = df_day[df_day.index.hour == h]
        return rows.iloc[0] if len(rows) > 0 else df_day.iloc[0]
    r8, r10, r12, r17 = at_h(8), at_h(10), at_h(12), at_h(17)
    feats = {}
    for col in ['temperature_2m','relative_humidity_2m','dew_point_2m','pressure_msl',
                'cloud_cover','cloud_cover_low','cloud_cover_mid','cloud_cover_high',
                'wind_speed_10m','wind_gusts_10m','vapour_pressure_deficit']:
        if col in df_h.columns:
            feats[f'{col}_10am'] = float(r10.get(col, 0))
            feats[f'{col}_5pm']  = float(r17.get(col, 0))
    for col in ['surface_pressure','pressure_msl','vapour_pressure_deficit',
                'cloud_cover','cloud_cover_mid','relative_humidity_2m']:
        if col in df_h.columns:
            feats[f'{col}_8am']  = float(r8.get(col,  0))
            feats[f'{col}_12pm'] = float(r12.get(col, 0))
    feats['Sunshine_hours'] = float(df_day['sunshine_duration'].sum()) / 3600 if 'sunshine_duration' in df_day.columns else 0
    feats['MinTemp']   = float(df_day['temperature_2m'].min())
    feats['MaxTemp']   = float(df_day['temperature_2m'].max())
    feats['RainToday'] = 1 if df_day.get('precipitation', pd.Series([0])).sum() > 0 else 0
    return feats

def build_live_features(df_h):
    today = date.today()
    feats = extract_day_features(df_h, today)
    if not feats: return None
    feats['TempRange']  = feats.get('MaxTemp', 0) - feats.get('MinTemp', 0)
    feats['Month']      = today.month
    # Encodage saisonnier cohérent avec le notebook:
    # Ete=1, Hiver=2, Printemps=3, Automne=4
    if today.month in (6, 7, 8):
        feats['SeasonNumber'] = 1
    elif today.month in (12, 1, 2):
        feats['SeasonNumber'] = 2
    elif today.month in (3, 4, 5):
        feats['SeasonNumber'] = 3
    else:
        feats['SeasonNumber'] = 4
    feats['DayOfYear']  = today.timetuple().tm_yday
    feats['DayOfWeek']  = today.weekday()
    feats['Month_sin']  = np.sin(2 * np.pi * feats['Month'] / 12)
    feats['Month_cos']  = np.cos(2 * np.pi * feats['Month'] / 12)
    feats['TempChange_10to17']     = feats.get('temperature_2m_5pm',0)          - feats.get('temperature_2m_10am',0)
    feats['HumidityChange_10to17'] = feats.get('relative_humidity_2m_5pm',0)    - feats.get('relative_humidity_2m_10am',0)
    feats['PressureChange_10to17'] = feats.get('pressure_msl_5pm',0)            - feats.get('pressure_msl_10am',0)
    feats['CloudChange_10to17']    = feats.get('cloud_cover_5pm',0)             - feats.get('cloud_cover_10am',0)
    feats['WindChange_10to17']     = feats.get('wind_speed_10m_5pm',0)          - feats.get('wind_speed_10m_10am',0)
    feats['DewPointChange_10to17'] = feats.get('dew_point_2m_5pm',0)            - feats.get('dew_point_2m_10am',0)
    feats['VPDChange_10to17']      = feats.get('vapour_pressure_deficit_5pm',0) - feats.get('vapour_pressure_deficit_10am',0)
    feats['PressureChange_8to12']  = feats.get('pressure_msl_12pm',0)            - feats.get('pressure_msl_8am',0)
    feats['HumidityChange_8to12']  = feats.get('relative_humidity_2m_12pm',0)    - feats.get('relative_humidity_2m_8am',0)
    feats['CloudChange_8to12']     = feats.get('cloud_cover_12pm',0)             - feats.get('cloud_cover_8am',0)
    feats['VPDChange_8to12']       = feats.get('vapour_pressure_deficit_12pm',0) - feats.get('vapour_pressure_deficit_8am',0)
    feats['PressureChange_8to17']  = feats.get('pressure_msl_5pm',0)             - feats.get('pressure_msl_8am',0)
    feats['HumidityChange_8to17']  = feats.get('relative_humidity_2m_5pm',0)     - feats.get('relative_humidity_2m_8am',0)
    feats['AvgHumidity']   = (feats.get('relative_humidity_2m_10am',0) + feats.get('relative_humidity_2m_5pm',0)) / 2
    feats['AvgPressure']   = (feats.get('pressure_msl_10am',0) + feats.get('pressure_msl_5pm',0)) / 2
    feats['AvgCloudCover'] = (feats.get('cloud_cover_10am',0)  + feats.get('cloud_cover_5pm',0)) / 2
    return feats

def predict_with_model(feats, artifacts):
    model         = artifacts['model']
    scaler        = artifacts.get('scaler')
    feat_cols     = artifacts['features']
    threshold     = artifacts['threshold'] if artifacts['threshold'] is not None else 0.5
    train_medians = artifacts.get('train_medians') or {}
    X = pd.DataFrame([feats])
    for col in feat_cols:
        if col not in X.columns:
            X[col] = train_medians.get(col, 0.0)
    X = X[feat_cols]
    for col in X.columns:
        if X[col].isnull().any():
            X[col].fillna(train_medians.get(col, X[col].median()), inplace=True)
    model_name = type(model).__name__
    is_tree    = any(t in model_name for t in ['XGB', 'Forest', 'Tree'])
    if is_tree or scaler is None:
        proba = float(model.predict_proba(X)[0, 1])
    else:
        X_sc  = pd.DataFrame(scaler.transform(X), columns=feat_cols)
        proba = float(model.predict_proba(X_sc)[0, 1])
    pred = int(proba > threshold)
    return proba, pred, threshold

# ──────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1.5rem 0 1rem;'>
        <div style='font-family:IBM Plex Mono; color:#7fb3d3; font-size:0.9rem; letter-spacing:0.1em; margin-top:0.5rem;'>MÉTÉO PARIS</div>
        <div style='color:#3d5a72; font-size:0.7rem; margin-top:0.2rem;'>Prédiction ML</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    page = st.radio(
        "Navigation",
        ["Prédiction pour demain", "Conditions météo", "Historique (30 jours)",
         "Performances des modèles", "À propos"],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("<div style='color:#3d5a72; font-size:0.72rem; font-family:IBM Plex Mono; margin-bottom:0.5rem;'>STATUT MODÈLE</div>", unsafe_allow_html=True)
    if MODEL_LOADED:
        st.success("Modèle chargé")
        t = artifacts['threshold']
        st.caption(f"Seuil optimal : `{t:.3f}`" if t else "Seuil : `0.500`")
    else:
        st.warning("Modèle introuvable")
        st.caption("Exécutez le notebook pour générer les artefacts.")
    st.divider()
    st.markdown(f"<div style='color:#3d5a72; font-size:0.7rem;'>📅 {datetime.now().strftime('%d/%m/%Y %H:%M')}</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#3d5a72; font-size:0.7rem;'>📍 Paris, France (48.85°N, 2.35°E)</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#3d5a72; font-size:0.7rem;'>🔌 API Open-Meteo</div>", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>Prédiction des précipitations à Paris</h1>
    <p>Modèle XGBoost optimisé par Optuna · Split chronologique · MLflow tracking · API Open-Meteo</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# PAGE 1 — PRÉDICTION DEMAIN
# ──────────────────────────────────────────────────────────
if page == "Prédiction pour demain":
    df_h, df_d, err = fetch_forecast_data()
    if err: st.error(f"❌ Erreur API : {err}"); st.stop()

    today_str = date.today().isoformat()
    feats     = build_live_features(df_h)
    df_today  = df_h[df_h.index.date == date.today()]

    col_pred, col_gauge = st.columns([1, 1])

    with col_pred:
        st.markdown("<div class='section-title'>🔮 Prédiction pour demain</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='color:#5a8aa8; font-size:0.85rem; margin-bottom:1rem;'>Basée sur les données météo d'aujourd'hui ({today_str})</div>", unsafe_allow_html=True)

        if MODEL_LOADED and feats:
            proba, pred, threshold = predict_with_model(feats, artifacts)
            confiance = 'Élevée' if abs(proba - 0.5) > 0.25 else 'Modérée' if abs(proba - 0.5) > 0.1 else 'Faible'
            box_class  = "prediction-box-rain" if pred == 1 else "prediction-box-sun"
            emoji      = "🌧️"  if pred == 1 else "☀️"
            label      = "PLUIE PRÉVUE" if pred == 1 else "PAS DE PLUIE"
            pct_color  = "rain-color" if pred == 1 else "sun-color"
            st.markdown(f"""
            <div class="{box_class}">
                <div class="prediction-emoji">{emoji}</div>
                <div class="prediction-label">{label}</div>
                <div class="prediction-proba {pct_color}">{proba*100:.0f}%</div>
                <div style="color:#5a8aa8; font-size:0.85rem;">probabilité de pluie</div>
                <div style="margin-top:1rem;">
                    <span style="background:rgba(255,255,255,0.05); padding:0.3rem 0.8rem; border-radius:20px; font-size:0.78rem; color:#7fb3d3; font-family:'IBM Plex Mono';">
                        seuil: {threshold:.2f} · confiance: {confiance}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="prediction-box-unknown">
                <div class="prediction-emoji">🤖</div>
                <div class="prediction-label">MODÈLE NON CHARGÉ</div>
                <div style="color:#5a8aa8; font-size:0.85rem; margin-top:1rem;">
                    Exécutez le notebook complet pour générer :<br>
                    <code style="color:#7fb3d3">best_model.pkl · scaler.pkl · feature_columns.pkl · optimal_threshold.pkl</code>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_gauge:
        if MODEL_LOADED and feats:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=proba * 100,
                number={'suffix': '%', 'font': {'size': 36, 'family': 'IBM Plex Mono', 'color': '#e8f4fd'}},
                title={'text': "Probabilité de pluie", 'font': {'size': 13, 'color': '#7fb3d3', 'family': 'IBM Plex Mono'}},
                delta={'reference': 50, 'increasing': {'color': '#e74c3c'}, 'decreasing': {'color': '#2ecc71'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickfont': {'color': '#5a8aa8', 'size': 10}},
                    'bar': {'color': '#e74c3c' if proba > 0.5 else '#2ecc71', 'thickness': 0.3},
                    'bgcolor': 'rgba(30,45,61,0.8)', 'borderwidth': 0,
                    'steps': [
                        {'range': [0,  30],  'color': 'rgba(46,204,113,0.15)'},
                        {'range': [30, 60],  'color': 'rgba(243,156,18,0.15)'},
                        {'range': [60, 100], 'color': 'rgba(231,76,60,0.15)'},
                    ],
                    'threshold': {'line': {'color': '#f39c12', 'width': 2}, 'thickness': 0.75, 'value': threshold * 100}
                }
            ))
            plotly_dark_layout(fig_gauge, height=280)
            st.plotly_chart(fig_gauge, width="stretch")

        st.markdown("<div class='section-title'>Conditions actuelles à Paris</div>", unsafe_allow_html=True)
        if df_today is not None and len(df_today) > 0:
            latest = df_today.iloc[-1]
            m1, m2, m3 = st.columns(3)
            m4, m5, m6 = st.columns(3)
            def metric_card(label, value, unit="", sub=""):
                return f"""<div class="metric-card"><div class="label">{label}</div>
                <div class="value">{value}<span style="font-size:0.9rem;color:#5a8aa8;">{unit}</span></div>
                <div class="sub">{sub}</div></div>"""
            with m1: st.markdown(metric_card("Température", f"{latest.get('temperature_2m','--'):.1f}", "°C"), unsafe_allow_html=True)
            with m2: st.markdown(metric_card("Humidité",    f"{latest.get('relative_humidity_2m','--'):.0f}", "%"), unsafe_allow_html=True)
            with m3: st.markdown(metric_card("Pression",    f"{latest.get('pressure_msl','--'):.0f}", " hPa"), unsafe_allow_html=True)
            with m4: st.markdown(metric_card("Nuages",      f"{latest.get('cloud_cover','--'):.0f}", "%"), unsafe_allow_html=True)
            with m5: st.markdown(metric_card("Vent",        f"{latest.get('wind_speed_10m','--'):.1f}", " km/h"), unsafe_allow_html=True)
            with m6: st.markdown(metric_card("Point rosée", f"{latest.get('dew_point_2m','--'):.1f}", "°C"), unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# PAGE 2 — CONDITIONS MÉTÉO
# ──────────────────────────────────────────────────────────
elif page == "Conditions météo":
    st.markdown("<div class='section-title'>📊 Profil météo d'aujourd'hui</div>", unsafe_allow_html=True)
    df_h, df_d, err = fetch_forecast_data()
    if err: st.error(f"❌ {err}"); st.stop()
    df_today = df_h[df_h.index.date == date.today()]
    if len(df_today) == 0: df_today = df_h.iloc[:24]

    tab1, tab2, tab3 = st.tabs(["🌡️ Température & Humidité", "🌬️ Pression & Vent", "☁️ Nuages & Ensoleillement"])

    with tab1:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=df_today.index, y=df_today['temperature_2m'], name='Température (°C)', line=dict(color='#e74c3c', width=2.5)), secondary_y=False)
        fig.add_trace(go.Scatter(x=df_today.index, y=df_today['dew_point_2m'],   name='Point de rosée (°C)', line=dict(color='#3498db', width=1.5, dash='dot')), secondary_y=False)
        fig.add_trace(go.Bar(    x=df_today.index, y=df_today['relative_humidity_2m'], name='Humidité (%)', opacity=0.25, marker_color='#2ecc71'), secondary_y=True)
        fig.update_yaxes(title_text='°C', secondary_y=False, color='#5a8aa8')
        fig.update_yaxes(title_text='Humidité %', secondary_y=True, color='#2ecc71', range=[0, 120])
        plotly_dark_layout(fig, "Température, Point de rosée et Humidité", height=400)
        st.plotly_chart(fig, width="stretch")

    with tab2:
        fig2 = make_subplots(specs=[[{"secondary_y": True}]])
        fig2.add_trace(go.Scatter(x=df_today.index, y=df_today['pressure_msl'],   name='Pression MSL (hPa)', line=dict(color='#9b59b6', width=2.5), fill='tozeroy', fillcolor='rgba(155,89,182,0.07)'), secondary_y=False)
        fig2.add_trace(go.Bar(    x=df_today.index, y=df_today['wind_speed_10m'], name='Vent (km/h)', opacity=0.5, marker_color='#f39c12'), secondary_y=True)
        fig2.add_trace(go.Scatter(x=df_today.index, y=df_today['wind_gusts_10m'], name='Rafales (km/h)', line=dict(color='#e67e22', width=1.5, dash='dash')), secondary_y=True)
        fig2.update_yaxes(title_text='Pression (hPa)', secondary_y=False, color='#9b59b6')
        fig2.update_yaxes(title_text='Vent (km/h)', secondary_y=True, color='#f39c12')
        plotly_dark_layout(fig2, "Pression atmosphérique et Vent", height=400)
        st.plotly_chart(fig2, width="stretch")

    with tab3:
        fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
        colors_cloud = ['rgba(149,165,166,0.8)', 'rgba(52,152,219,0.6)', 'rgba(155,89,182,0.6)', 'rgba(236,240,241,0.4)']
        for i, (col, label) in enumerate([('cloud_cover','Total'),('cloud_cover_low','Basse'),('cloud_cover_mid','Moyenne'),('cloud_cover_high','Haute')]):
            if col in df_today.columns:
                fig3.add_trace(go.Scatter(x=df_today.index, y=df_today[col], name=f'Nébulosité {label} (%)', line=dict(color=colors_cloud[i], width=1.8)), row=1, col=1)
        if 'sunshine_duration' in df_today.columns:
            fig3.add_trace(go.Bar(x=df_today.index, y=df_today['sunshine_duration']/60, name='Ensoleillement (min/h)', marker_color='#f1c40f', opacity=0.7), row=2, col=1)
        fig3.update_yaxes(title_text='Nébulosité %', row=1, col=1, color='#5a8aa8')
        fig3.update_yaxes(title_text='min/h', row=2, col=1, color='#f1c40f')
        plotly_dark_layout(fig3, "Couverture nuageuse et ensoleillement", height=450)
        st.plotly_chart(fig3, width="stretch")

# ──────────────────────────────────────────────────────────
# PAGE 3 — HISTORIQUE 30 JOURS
# ──────────────────────────────────────────────────────────
elif page == "Historique (30 jours)":
    st.markdown("<div class='section-title'>📈 Données historiques — 30 derniers jours</div>", unsafe_allow_html=True)
    df_arch, err = fetch_archive_recent(30)
    if err: st.error(f"❌ {err}"); st.stop()

    daily = pd.DataFrame()
    daily['temp_max'] = df_arch['temperature_2m'].resample('D').max()
    daily['temp_min'] = df_arch['temperature_2m'].resample('D').min()
    daily['precip']   = df_arch['precipitation'].resample('D').sum() if 'precipitation' in df_arch.columns else 0
    daily['humidity'] = df_arch['relative_humidity_2m'].resample('D').mean()
    daily['pressure'] = df_arch['pressure_msl'].resample('D').mean()
    daily['cloud']    = df_arch['cloud_cover'].resample('D').mean()
    daily['rain_day'] = (daily['precip'] > 0.15).astype(int)
    daily = daily.dropna()

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("☔ Jours de pluie",    f"{daily['rain_day'].sum()} / {len(daily)}")
    with c2: st.metric("🌡️ Temp. moy.",        f"{((daily['temp_max']+daily['temp_min'])/2).mean():.1f}°C")
    with c3: st.metric("💧 Précip. totale",    f"{daily['precip'].sum():.1f} mm")
    with c4: st.metric("🌬️ Pression moy.",     f"{daily['pressure'].mean():.0f} hPa")
    st.markdown("<br>", unsafe_allow_html=True)

    tab_h1, tab_h2, tab_h3 = st.tabs(["🌡️ Températures", "💧 Précipitations", "📉 Pression & Humidité"])

    with tab_h1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily.index, y=daily['temp_max'], name='Temp Max', line=dict(color='#e74c3c', width=2), fill='tonexty'))
        fig.add_trace(go.Scatter(x=daily.index, y=daily['temp_min'], name='Temp Min', line=dict(color='#3498db', width=2), fill='tozeroy', fillcolor='rgba(52,152,219,0.05)'))
        fig.add_trace(go.Scatter(x=daily.index, y=(daily['temp_max']+daily['temp_min'])/2, name='Moy', line=dict(color='#f39c12', width=1.5, dash='dash')))
        plotly_dark_layout(fig, "Températures journalières — 30 derniers jours", 380)
        st.plotly_chart(fig, width="stretch")

    with tab_h2:
        colors_bar = ['#e74c3c' if r else '#3498db' for r in daily['rain_day']]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=daily.index, y=daily['precip'], marker_color=colors_bar, name='Précipitations (mm)', opacity=0.85))
        fig.add_hline(y=daily['precip'].mean(), line_dash='dash', line_color='#f39c12', annotation_text=f"Moy: {daily['precip'].mean():.1f} mm")
        plotly_dark_layout(fig, "Précipitations journalières (rouge = jour de pluie)", 380)
        st.plotly_chart(fig, width="stretch")

    with tab_h3:
        fig3 = make_subplots(specs=[[{"secondary_y": True}]])
        fig3.add_trace(go.Scatter(x=daily.index, y=daily['pressure'], name='Pression (hPa)', line=dict(color='#9b59b6', width=2.5), fill='tozeroy', fillcolor='rgba(155,89,182,0.06)'), secondary_y=False)
        fig3.add_trace(go.Bar(x=daily.index, y=daily['humidity'], name='Humidité (%)', opacity=0.35, marker_color='#2ecc71'), secondary_y=True)
        rain_days = daily[daily['rain_day'] == 1]
        fig3.add_trace(go.Scatter(x=rain_days.index, y=[daily['pressure'].min()-2]*len(rain_days), mode='markers', name='Jour de pluie', marker=dict(color='#e74c3c', size=8, symbol='triangle-up')), secondary_y=False)
        fig3.update_yaxes(title_text='Pression (hPa)', secondary_y=False, color='#9b59b6')
        fig3.update_yaxes(title_text='Humidité (%)', secondary_y=True, color='#2ecc71', range=[0, 120])
        plotly_dark_layout(fig3, "Pression atmosphérique et humidité (▲ = jour de pluie)", 400)
        st.plotly_chart(fig3, width="stretch")

    st.markdown("<div class='section-title'>🔗 Corrélations — Variables météo</div>", unsafe_allow_html=True)
    corr_data = daily[['temp_max','temp_min','precip','humidity','pressure','cloud']].corr()
    fig_corr = go.Figure(go.Heatmap(z=corr_data.values, x=corr_data.columns, y=corr_data.columns, colorscale='RdBu', zmid=0, text=corr_data.round(2).values, texttemplate='%{text}', showscale=True))
    plotly_dark_layout(fig_corr, "Matrice de corrélation (30 derniers jours)", 400)
    st.plotly_chart(fig_corr, width="stretch")

# ──────────────────────────────────────────────────────────
# PAGE 4 — ANALYSE DES ERREURS (nouvelle page)
# ──────────────────────────────────────────────────────────
elif page == "Performances des modèles":
    st.markdown("<div class='section-title'>🤖 Comparaison des modèles ML</div>", unsafe_allow_html=True)

    metrics_file = 'model_metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file) as f:
            metrics_raw = json.load(f)
        perf_data = {
            'Modèle':   list(metrics_raw.keys()),
            'Accuracy': [v['Accuracy'] for v in metrics_raw.values()],
            'F1-Score': [v['F1-Score'] for v in metrics_raw.values()],
            'ROC-AUC':  [v['ROC-AUC']  for v in metrics_raw.values()],
            'Brier':    [v['Brier']    for v in metrics_raw.values()],
            'Type':     [v['Type']     for v in metrics_raw.values()],
        }
        df_perf = pd.DataFrame(perf_data)
        st.markdown("""<div class="info-box">✅ Métriques <strong>réelles</strong> chargées depuis <code>model_metrics.json</code> — Split chronologique (train ≤ 2024, test 2025–2026).</div>""", unsafe_allow_html=True)
    else:
        perf_data = {
            'Modèle':   ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost', 'XGBoost (Optuna)', 'RF (Optuna)', 'XGBoost (Optuna+Cal)'],
            'Accuracy': [0.7621, 0.7048, 0.7555, 0.7489, 0.7599, 0.7577, 0.7577],
            'F1-Score': [0.7741, 0.7197, 0.7748, 0.7711, 0.7780, 0.7718, 0.7773],
            'ROC-AUC':  [0.8345, 0.6917, 0.8345, 0.8312, 0.8414, 0.8355, 0.8435],
            'Brier':    [0.1680, 0.2630, 0.1674, 0.1862, 0.1643, 0.1652, 0.1631],
            'Type':     ['Linéaire', 'Arbre', 'Ensemble', 'Boosting', 'Boosting+Optuna', 'Ensemble+Optuna', 'Boosting+Optuna'],
        }
        df_perf = pd.DataFrame(perf_data)
        st.markdown("""<div class="warning-box">⚠️ Métriques <strong>indicatives</strong> — Exécutez le notebook pour générer <code>model_metrics.json</code> avec les valeurs réelles.</div>""", unsafe_allow_html=True)

    st.dataframe(
        df_perf.set_index('Modèle').style
            .background_gradient(subset=['ROC-AUC', 'F1-Score', 'Accuracy'], cmap='YlGn')
            .background_gradient(subset=['Brier'], cmap='YlOrRd_r')
            .format({'Accuracy': '{:.3f}', 'F1-Score': '{:.3f}', 'ROC-AUC': '{:.3f}', 'Brier': '{:.3f}'}),
        width="stretch"
    )

    fig_bar = go.Figure()
    colors_m = ['#3498db', '#2ecc71', '#f39c12']
    for metric, color in zip(['Accuracy', 'F1-Score', 'ROC-AUC'], colors_m):
        fig_bar.add_trace(go.Bar(name=metric, x=df_perf['Modèle'], y=df_perf[metric], marker_color=color, opacity=0.85, text=df_perf[metric].round(3), textposition='outside', textfont=dict(size=8)))
    fig_bar.update_layout(barmode='group', xaxis_tickangle=-30)
    plotly_dark_layout(fig_bar, "Comparaison des performances — Tous modèles", 480)
    st.plotly_chart(fig_bar, width="stretch")

    c_r1, c_r2 = st.columns(2)
    with c_r1:
        st.markdown("<div class='section-title'>🕸️ Radar des performances</div>", unsafe_allow_html=True)
        categories = ['Accuracy', 'F1-Score', 'ROC-AUC', 'Calibration (1-Brier)']
        colors_r = ['#3498db','#e74c3c','#2ecc71','#f39c12','#9b59b6','#1abc9c','#e67e22']
        fig_r = go.Figure()
        for i, row in df_perf.iterrows():
            vals = [row['Accuracy'], row['F1-Score'], row['ROC-AUC'], 1-row['Brier']]
            color = colors_r[i % len(colors_r)]
            fig_r.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=categories+[categories[0]], name=row['Modèle'], line_color=color, fill='toself', fillcolor=hex_to_rgba(color, 0.08)))
        fig_r.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0.5,1.0], color='#5a8aa8', gridcolor='rgba(100,180,255,0.1)'), angularaxis=dict(color='#5a8aa8', gridcolor='rgba(100,180,255,0.1)')))
        plotly_dark_layout(fig_r, height=400)
        st.plotly_chart(fig_r, width="stretch")

    with c_r2:
        st.markdown("<div class='section-title'>📊 ROC-AUC vs Brier Score</div>", unsafe_allow_html=True)
        type_colors = {'Baseline':'#95a5a6','Linéaire':'#3498db','Arbre':'#e74c3c','Ensemble':'#2ecc71','Boosting':'#f39c12','Boosting+Optuna':'#e67e22','Ensemble+Optuna':'#1abc9c'}
        fig_s = go.Figure()
        for _, row in df_perf.iterrows():
            fig_s.add_trace(go.Scatter(x=[row['Brier']], y=[row['ROC-AUC']], mode='markers+text', name=row['Modèle'], text=[row['Modèle'].replace(' ','<br>')], textposition='top center', textfont=dict(size=8), marker=dict(size=18, color=type_colors.get(row['Type'], '#7fb3d3'), line=dict(color='white', width=1))))
        fig_s.update_xaxes(title_text='Brier Score (↓ mieux)', color='#5a8aa8', gridcolor='rgba(100,180,255,0.1)')
        fig_s.update_yaxes(title_text='ROC-AUC (↑ mieux)',    color='#5a8aa8', gridcolor='rgba(100,180,255,0.1)')
        plotly_dark_layout(fig_s, height=400)
        st.plotly_chart(fig_s, width="stretch")

    if os.path.exists('mlruns'):
        st.markdown("<div class='section-title'>🏭 Runs MLflow</div>", unsafe_allow_html=True)
        st.info("💡 Pour ouvrir MLflow UI : lancez `mlflow ui` dans le terminal, puis ouvrez http://localhost:5000")
    else:
        st.markdown("""<div class="warning-box">⚠️ Dossier <code>mlruns/</code> non trouvé. Exécutez la section MLOps du notebook pour activer le tracking.</div>""", unsafe_allow_html=True)

    if MODEL_LOADED:
        st.markdown("<div class='section-title'>🔍 Importance des features (XGBoost)</div>", unsafe_allow_html=True)
        try:
            feat_cols   = artifacts['features']
            importances = artifacts['model'].feature_importances_
            feat_imp    = pd.Series(importances, index=feat_cols).sort_values(ascending=False).head(20)
            fig_fi = go.Figure(go.Bar(x=feat_imp.values[::-1], y=feat_imp.index[::-1], orientation='h', marker=dict(color=feat_imp.values[::-1], colorscale='Viridis', showscale=True, colorbar=dict(title='Importance'))))
            plotly_dark_layout(fig_fi, "Top 20 features — XGBoost (Optuna)", 600)
            st.plotly_chart(fig_fi, width="stretch")
        except Exception:
            st.caption("Feature importance non disponible.")

# ──────────────────────────────────────────────────────────
# PAGE 6 — À PROPOS
# ──────────────────────────────────────────────────────────
elif page == "À propos":
    st.markdown("<div class='section-title'>📋 Architecture du projet</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div style='background:rgba(26,35,50,0.8); border-radius:12px; padding:1.5rem; border:1px solid rgba(100,180,255,0.1);'>
        <div style='font-family:IBM Plex Mono; color:#7fb3d3; font-size:0.8rem; margin-bottom:1rem; text-transform:uppercase; letter-spacing:0.1em;'>🗂️ Sources de données</div>
        <ul style='color:#a8c8e0; font-size:0.88rem; line-height:1.8;'>
            <li><strong>API Archive</strong> : Open-Meteo (2016–2026, Paris)</li>
            <li><strong>API Forecast</strong> : Open-Meteo (7 jours)</li>
            <li><strong>Fréquence</strong> : Données horaires agrégées en journalier</li>
            <li><strong>Variables</strong> : Temp, Humidité, Pression, Vent, Nuages, Rosée…</li>
            <li><strong>Cible</strong> : RainTomorrow (précipitations > 0.15 mm le lendemain)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div style='background:rgba(26,35,50,0.8); border-radius:12px; padding:1.5rem; border:1px solid rgba(100,180,255,0.1);'>
        <div style='font-family:IBM Plex Mono; color:#7fb3d3; font-size:0.8rem; margin-bottom:1rem; text-transform:uppercase; letter-spacing:0.1em;'>🤖 Modèles implémentés</div>
        <ul style='color:#a8c8e0; font-size:0.88rem; line-height:1.8;'>
            <li>✅ Régression Logistique (baseline linéaire)</li>
            <li>✅ Arbre de Décision (max_depth=10)</li>
            <li>✅ Forêt Aléatoire (+ Optuna, 60 trials)</li>
            <li>✅ XGBoost (+ Optuna 100 trials, + Calibration isotonique)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("""
        <div style='background:rgba(26,35,50,0.8); border-radius:12px; padding:1.5rem; margin-top:1rem; border:1px solid rgba(100,180,255,0.1);'>
        <div style='font-family:IBM Plex Mono; color:#7fb3d3; font-size:0.8rem; margin-bottom:1rem; text-transform:uppercase; letter-spacing:0.1em;'>⚙️ Validation & Optimisation</div>
        <ul style='color:#a8c8e0; font-size:0.88rem; line-height:1.8;'>
            <li>🔹 <strong>Optuna</strong> : 100 trials (XGBoost), 60 trials (RF)</li>
            <li>🔹 <strong>TimeSeriesSplit</strong> 5-fold dans l'objectif Optuna</li>
            <li>🔹 <strong>Split chronologique</strong> : train ≤ 2024 / test 2025–2026</li>
            <li>🔹 <strong>Sélection de variables</strong> : suppression des features avec corrélation dans [-0.1, 0.1]</li>
            <li>🔹 Seuil de décision optimisé (F1 max)</li>
            <li>🔹 Calibration isotonique sur XGBoost</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div style='background:rgba(26,35,50,0.8); border-radius:12px; padding:1.5rem; margin-top:1rem; border:1px solid rgba(100,180,255,0.1);'>
        <div style='font-family:IBM Plex Mono; color:#7fb3d3; font-size:0.8rem; margin-bottom:1rem; text-transform:uppercase; letter-spacing:0.1em;'>🏭 MLOps</div>
        <ul style='color:#a8c8e0; font-size:0.88rem; line-height:1.8;'>
            <li>📦 <strong>MLflow</strong> : tracking des runs, métriques, params, artefacts</li>
            <li>💾 <strong>joblib</strong> : sérialisation modèle + scaler + médianes</li>
            <li>📊 <strong>model_metrics.json</strong> : export pour Streamlit</li>
            <li>🔌 <strong>API Forecast</strong> : pipeline de prédiction live</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-title' style='margin-top:2rem;'>🚀 Installation & Lancement</div>", unsafe_allow_html=True)
    st.code("""# 1. Installer les dépendances
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap optuna \\
            mlflow requests joblib plotly streamlit

# 2. Exécuter le notebook complet (génère les artefacts .pkl + model_metrics.json)
jupyter notebook Rain_Prediction_Paris_COMPLET.ipynb

# 3. Lancer l'application Streamlit
streamlit run app_streamlit.py

# 4. Ouvrir MLflow UI (optionnel)
mlflow ui  # → http://localhost:5000
""", language="bash")

    st.markdown("<div class='section-title'>🏆 Features clés</div>", unsafe_allow_html=True)
    features_info = [
        ("pressure_msl_10am / _5pm",    "Pression atmosphérique — feature #1 prédictive (SHAP)"),
        ("relative_humidity_2m_*",       "Humidité relative à 10h et 17h"),
        ("cloud_cover_*",                "Couverture nuageuse totale, basse, moyenne, haute"),
        ("dew_point_2m_*",               "Point de rosée — indique la saturation de l'air"),
        ("PressureChange_10to17",        "Évolution intra-journalière de la pression"),
        ("Month_sin / _cos",             "Encodage cyclique du mois pour la saisonnalité"),
    ]
    for feat, desc in features_info:
        st.markdown(f'<span class="feature-pill">{feat}</span> <span style="color:#7fb3d3; font-size:0.82rem;">→ {desc}</span>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#3d5a72; font-size:0.75rem; font-family:IBM Plex Mono; padding:1rem;'>
    Prédiction des précipitations à Paris &nbsp;·&nbsp; XGBoost + Optuna + MLflow &nbsp;·&nbsp;
    Data: <a href='https://open-meteo.com' style='color:#5a8aa8;'>Open-Meteo</a> &nbsp;·&nbsp;
    Built with <a href='https://streamlit.io' style='color:#5a8aa8;'>Streamlit</a>
</div>
""", unsafe_allow_html=True)
