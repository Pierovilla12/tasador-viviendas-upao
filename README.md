# 🏠 Tasador de Viviendas

**Modelo predictivo de precios de viviendas mediante técnicas de regresión estadística y algoritmos de Machine Learning**

Proyecto del curso de Aprendizaje Estadístico · Universidad Privada Antenor Orrego (UPAO), Trujillo – Perú.

## Qué hace la app

- **Tasación individual:** estima el precio de una vivienda a partir de 10 características clave.
- **Predicción por lote:** sube un `.csv` con el formato del dataset y descarga las predicciones.
- **Rendimiento del modelo:** resultados de validación cruzada, evaluación en prueba e importancia de variables.

## Modelo

- **Random Forest** (300 árboles, profundidad máxima 20), elegido por validación cruzada de 5 folds.
- Preprocesamiento dentro de un Pipeline de scikit-learn: imputación (mediana / «Sin_Dato»), escalado estándar y One-Hot.
- Entrenado con viviendas de hasta $327,300 (percentil 95 del precio).

| Métrica en prueba (278 casas) | Valor |
|---|---|
| RMSE | $20,645 |
| MAE | $14,513 |
| R² | 0.884 |

## Datos

Kaggle, *House Prices: Advanced Regression Techniques*: 1,460 viviendas de Ames, Iowa, con 79 variables predictoras.

## Estructura

```
app.py                          # aplicación Streamlit
requirements.txt                # dependencias
.streamlit/config.toml          # tema visual
data/house_prices.csv           # dataset
models/modelo_viviendas.joblib  # Pipeline entrenado (scikit-learn 1.6.1)
```

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```
