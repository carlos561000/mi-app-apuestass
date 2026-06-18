import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Configuración de la App
st.title("⚽ Sniper Betting App")
st.write("Ingresa las cuotas para recibir la predicción.")

# 1. CARGA (Caché para no recargar datos cada vez)
@st.cache_data
def load_model():
    url_datos = "https://www.football-data.co.uk/mmz4281/2324/SP1.csv"
    df = pd.read_csv(url_datos)
    df['Target'] = ((df['FTHG'] + df['FTAG']) > 2.5).astype(int)
    features = ['B365>2.5', 'B365<2.5']
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(df[features], df['Target'])
    return modelo, features

modelo, features = load_model()

# 2. INTERFAZ EN EL TELÉFONO
col1, col2 = st.columns(2)
with col1:
    over_odds = st.number_input("Cuota Over 2.5", min_value=1.0, value=1.85, step=0.01)
with col2:
    under_odds = st.number_input("Cuota Under 2.5", min_value=1.0, value=1.95, step=0.01)

if st.button("Calcular Predicción"):
    input_data = pd.DataFrame([[over_odds, under_odds]], columns=features)
    prob = modelo.predict_proba(input_data)[0][1]
    
    st.write(f"### Probabilidad Over: {prob*100:.1f}%")
    
    if prob > 0.60:
        b = over_odds - 1
        kelly = ((b * prob - (1 - prob)) / b) / 4
        st.success(f"🚀 SUGERENCIA: OVER 2.5 | Apuesta (Kelly): {kelly*100:.2f}%")
    elif prob < 0.40:
        prob_under = 1 - prob
        b = under_odds - 1
        kelly = ((b * prob_under - (1 - prob_under)) / b) / 4
        st.error(f"📉 SUGERENCIA: UNDER 2.5 | Apuesta (Kelly): {kelly*100:.2f}%")
    else:
        st.warning("🚫 Mercado Eficiente (No apostar).")