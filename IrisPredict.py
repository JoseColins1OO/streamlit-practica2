import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# Configuración básica de la página
st.set_page_config(
    page_title="Clasificador de Flores Iris",
    layout="wide"
)

# --- 1. CARGA Y ENTRENAMIENTO DEL MODELO (CON CACHÉ) ---
@st.cache_resource
def get_trained_model():
    irisData = load_iris()
    X = irisData.data
    y = irisData.target
    
    dtree = DecisionTreeClassifier(
        max_depth=3,
        criterion='gini',
        min_samples_split=5,
        max_features=4,  # Cambiado a 4 para tomar en cuenta todas las variables
        random_state=10
    )
    dtree.fit(X, y)
    return dtree, irisData

dtree, irisData = get_trained_model()

# --- 2. ENCABEZADO ---
st.title("Clasificador de Flores Iris - José Manuel Colín Aguilar")
st.markdown("""
Ajusta las medidas del sépalo y pétalo en la barra lateral para identificar si la flor pertenece a la especie **Setosa**, **Versicolor** o **Virginica**.
""")

st.divider()

# --- 3. ENTRADA DE DATOS (BARRA LATERAL) ---
st.sidebar.header("Medidas de la Flor (cm)")

def user_input_features():
    # Usamos sliders y float para mayor precisión dimensional
    SepalLength = st.sidebar.slider('Largo del sépalo:', 4.0, 8.0, 5.8, 0.1)
    SepalWidth = st.sidebar.slider('Ancho del sépalo:', 2.0, 4.5, 3.0, 0.1)
    PetalLength = st.sidebar.slider('Largo del pétalo:', 1.0, 7.0, 3.7, 0.1)
    PetalWidth = st.sidebar.slider('Ancho del pétalo:', 0.1, 2.5, 1.2, 0.1)
    
    user_data = {
        'sepal length (cm)': SepalLength,
        'sepal width (cm)': SepalWidth,
        'petal length (cm)': PetalLength,
        'petal width (cm)': PetalWidth
    }
    return pd.DataFrame(user_data, index=[0])

df_input = user_input_features()

# --- 4. PANEL PRINCIPAL ---
col_img, col_data = st.columns([1, 1])

with col_img:
    try:
        st.image("Iris.webp", caption="Especies: Setosa, Versicolor y Virginica", use_container_width=True)
    except Exception:
        st.info("Imagen 'Iris.webp' no encontrada.")

with col_data:
    st.subheader("Valores Ingresados")
    st.dataframe(df_input, hide_index=True, use_container_width=True)

st.divider()

# --- 5. PREDICCIÓN Y RESULTADOS ---
st.subheader("Resultado de la Clasificación")

# Realizar la predicción
prediction_idx = dtree.predict(df_input)[0]
probabilities = dtree.predict_proba(df_input)[0]
predicted_species = irisData.target_names[prediction_idx].capitalize()

col_res1, col_res2 = st.columns(2)

with col_res1:
    st.success(f"### Especie Predicha: **{predicted_species}**")

with col_res2:
    prob_max = probabilities[prediction_idx] * 100
    st.metric(label="Confianza del Modelo", value=f"{prob_max:.1f}%")

# Muestra la probabilidad detallada para cada especie
st.markdown("#### Probabilidades por especie:")
cols_prob = st.columns(3)
for i, name in enumerate(irisData.target_names):
    with cols_prob[i]:
        st.write(f"**{name.capitalize()}**")
        st.progress(float(probabilities[i]))
        st.caption(f"{probabilities[i]*100:.1f}%")
