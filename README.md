# Predicción de Riesgo Actuarial (K-Means + SVM + Groq)

Aplicación web desarrollada con **Streamlit** para segmentar y estimar el riesgo actuarial de clientes a partir de variables demográficas, de salud y cargos médicos (`insurance.csv`), incorporando explicaciones y recomendaciones asistidas por LLM mediante la API de **Groq**.

**Autor:** Erick Obed Lainez  
**Curso:** Computación en la Nube — UTH

---

## Metodología y modelos

* **Exploración de datos (EDA):** análisis de `insurance.csv` (1,338 registros y 7 variables: `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`).
* **Segmentación no supervisada (K-Means, `k=3`):** agrupamiento con `StandardScaler` + `OneHotEncoder`, asignación de niveles (`Bajo`, `Medio`, `Alto`) según cargos promedio y visualización 2D con `PCA`.
* **Clasificación supervisada (SVM / `SVC`):** predicción de `riesgo_costo` (terciles de `charges`) optimizada con `GridSearchCV` (`kernel='rbf'`, `C=10`, `gamma='auto'`, `0.9075` de accuracy en prueba).
* **Asistente actuarial (Groq):** generación de explicación breve y 3 recomendaciones prudentes a partir de la evaluación del cliente (`GROQ_API_KEY` configurada en *Secrets*).

---

## Estructura del repositorio

* `app.py` — Aplicación web interactiva en Streamlit.
* `requirements.txt` — Dependencias del entorno de ejecución.
* `insurance.csv` — Dataset base del proyecto.
* `kmeans_riesgo_actuarial.pkl` — Pipeline entrenado de K-Means.
* `svm_riesgo_actuarial.pkl` — Pipeline entrenado de SVM.
* `model_metadata.json` — Métricas, características y mapa de riesgo.
* `insurance_con_clusters.csv` y `svm_resultados_kernels.csv` — Resultados exportados del entrenamiento.
* `riesgo_actuarial_kmeans_svm.ipynb` — Cuaderno de entrenamiento y análisis en Google Colab.

---

## Enlaces del proyecto

* **Aplicación en Streamlit Community Cloud:** *(pega aquí tu URL pública de Streamlit)*
* **Cuaderno en Google Colab:** *(pega aquí tu enlace de Colab si lo compartes)*
