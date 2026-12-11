import os, json, joblib
import pandas as pd
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title='Riesgo actuarial', layout='centered')
st.title('Predicción de riesgo actuarial-Erick Obec Lainez-UTH-Computación en la nube')

@st.cache_resource
def cargar_modelo():
    from sklearn.cluster import KMeans
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pkl = "kmeans_riesgo_actuarial.pkl" if os.path.exists("kmeans_riesgo_actuarial.pkl") else "kmeans_riesgo_actuarial(2).pkl"
    meta = "model_metadata.json" if os.path.exists("model_metadata.json") else "model_metadata(2).json"

    with open(meta, encoding="utf-8") as f:
        metadata = json.load(f)

    try:
        modelo = joblib.load(pkl)
    except Exception:
        df_base = cargar_base()
        num_cols = ["age", "bmi", "children", "charges"]
        cat_cols = ["sex", "smoker", "region"]
        prep = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])
        modelo = Pipeline([
            ("preprocessor", prep),
            ("kmeans", KMeans(n_clusters=3, n_init=10, random_state=42)),
        ])
        modelo.fit(df_base[num_cols + cat_cols])

    return modelo, metadata

@st.cache_data
def cargar_base():
    csv = 'insurance.csv' if os.path.exists('insurance.csv') else 'insurance(2).csv'
    return pd.read_csv(csv)

modelo, metadata = cargar_modelo()
df = cargar_base()

mapa_raw = metadata.get("mapa_riesgo") or metadata.get("kmeans", {}).get("mapa_riesgo", {})
if mapa_raw:
    mapa = {int(k): v for k, v in mapa_raw.items()}
else:
    resumen_tmp = df.groupby(modelo.predict(df[["age", "bmi", "children", "charges", "sex", "smoker", "region"]]))["charges"].mean().sort_values()
    mapa = dict(zip([int(c) for c in resumen_tmp.index], ["Bajo", "Medio", "Alto"]))

st.caption(metadata['nombre_modelo'])

with st.form('datos'):

    col1, col2 = st.columns(2)

    age = col1.number_input('Edad', 18, 100, 35)
    sex = col2.selectbox('Sexo', sorted(df['sex'].unique()))

    bmi = col1.number_input('BMI', 10.0, 60.0, 28.0)
    children = col2.number_input('Hijos', 0, 10, 1)

    smoker = col1.selectbox('Fumador', sorted(df['smoker'].unique()))
    region = col2.selectbox('Región', sorted(df['region'].unique()))

    charges = st.number_input(
        'Cargos médicos estimados',
        0.0,
        100000.0,
        12000.0
    )

    enviar = st.form_submit_button('Evaluar')

if enviar:

    cliente = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region,
        'charges': charges
    }])

    cluster = int(modelo.predict(cliente)[0])

    riesgo = mapa.get(cluster, 'No definido')

    st.subheader(f'Riesgo actuarial: {riesgo}')
    st.write(f'Cluster asignado: {cluster}')

    api_key = st.secrets.get(
        'GROQ_API_KEY',
        os.getenv('GROQ_API_KEY', '')
    )

    if api_key:

        prompt = f'''
        Actúa como analista actuarial.

        Explica brevemente el resultado y brinda
        3 recomendaciones prudentes.

        Datos:
        edad={age}
        sexo={sex}
        bmi={bmi}
        hijos={children}
        fumador={smoker}
        región={region}
        cargos={charges}

        Resultado:
        cluster={cluster}
        riesgo={riesgo}
        '''

        try:

            client = OpenAI(
                api_key=api_key,
                base_url="https://api.groq.com/openai/v1"
            )

            respuesta = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {
                        "role": "system",
                        "content": "Eres un asesor actuarial profesional."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            texto = respuesta.choices[0].message.content

            st.info(texto)

        except Exception as e:

            st.warning(f'Error con Groq: {e}')

    else:

        st.warning(
            'Agregue GROQ_API_KEY en los secretos de Streamlit.'
        )

st.divider()

st.write('Vista rápida de la base principal')

st.dataframe(
    df.head(20),
    use_container_width=True
)
