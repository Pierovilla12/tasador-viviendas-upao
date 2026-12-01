"""
Tasador de viviendas · Proyecto de Aprendizaje Estadístico (UPAO - Trujillo, Perú)
"Modelo predictivo de precios de viviendas mediante técnicas de regresión
estadística y algoritmos de Machine Learning".

Estructura esperada del repositorio:
    app.py
    requirements.txt
    .streamlit/config.toml           (tema visual, opcional)
    data/house_prices.csv            (dataset de Kaggle, 1,460 filas y 81 columnas)
    models/modelo_viviendas.joblib   (Pipeline completo de scikit-learn 1.6.1)

Ejecutar en local:
    pip install -r requirements.txt
    streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# CONFIGURACIÓN GENERAL
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent


def _primera_que_exista(*rutas: Path) -> Path:
    """Acepta los archivos dentro de su carpeta (models/, data/) o sueltos en la raíz."""
    for ruta in rutas:
        if ruta.exists():
            return ruta
    return rutas[0]


RUTA_MODELO = _primera_que_exista(
    BASE_DIR / "models" / "modelo_viviendas.joblib", BASE_DIR / "modelo_viviendas.joblib"
)
RUTA_DATOS = _primera_que_exista(
    BASE_DIR / "data" / "house_prices.csv", BASE_DIR / "house_prices.csv"
)

OBJETIVO = "SalePrice"
TOPE_P95 = 327_300      # Percentil 95 de SalePrice en entrenamiento (filtro de outliers)
MAE_PRUEBA = 14_512.94  # MAE de Random Forest en las 278 casas de prueba dentro del tope
NOMBRE_MODELO = "Random Forest (300 árboles, profundidad máx. 20)"

# =============================================================================
# RESULTADOS DEL PROYECTO (pestaña "Rendimiento del Modelo")
# Valores del notebook final. Si se vuelve a entrenar, basta con actualizar este bloque.
# =============================================================================
RESULTADOS_CV = [
    # Modelo, RMSE media, RMSE DE, MAE media, MAE DE, R² media, R² DE
    ("Línea Base (Media)", 56508.53, 2878.02, 45167.81, 2282.83, -0.0018, 0.0025),
    ("Regresión Lineal", 30471.70, 9737.26, 15535.06, 1554.06, 0.6752, 0.1915),
    ("Ridge (alpha=10.0)", 25311.01, 5336.21, 15598.91, 1364.13, 0.7863, 0.0999),
    ("Lasso (alpha=250.0)", 25539.24, 4809.37, 15990.59, 1132.85, 0.7852, 0.0912),
    ("Random Forest (300 árboles)", 20716.66, 2154.61, 14745.10, 1241.81, 0.8643, 0.0239),
]

N_PRUEBA = 278  # casas de prueba con precio dentro del tope (de 292 aisladas al inicio)
RESULTADOS_PRUEBA = [
    # Modelo, RMSE, MAE, R²
    ("Línea Base (Media)", 60788.92, 49438.49, -0.0045),
    ("Regresión Lineal", 29686.94, 15435.97, 0.7604),
    ("Ridge (alpha=10.0)", 20212.80, 15041.65, 0.8889),
    ("Lasso (alpha=250.0)", 21035.02, 15921.66, 0.8797),
    ("Random Forest (300 árboles)", 20644.79, 14512.94, 0.8841),
]

IMPORTANCIA_VARIABLES = [
    ("OverallQual", 0.2015),
    ("GrLivArea", 0.1568),
    ("YearBuilt", 0.0879),
    ("TotalBsmtSF", 0.0437),
    ("ExterQual_TA", 0.0435),
    ("GarageArea", 0.0420),
    ("1stFlrSF", 0.0363),
    ("GarageCars", 0.0306),
    ("FullBath", 0.0292),
    ("ExterQual_Gd", 0.0282),
]

MODELO_EN_APP = "Random Forest (300 árboles)"

# Colores (coinciden con .streamlit/config.toml)
AZUL = "#2E6FB0"
NARANJA = "#D9762B"
TINTA = "#14213D"

# =============================================================================
# PÁGINA Y ESTILOS
# =============================================================================
st.set_page_config(
    page_title="Tasador de Viviendas · UPAO",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 2rem; max-width: 1200px; }}
      .tarjeta-precio {{
          background: {TINTA};
          color: #F7F6F2;
          border-radius: 14px;
          padding: 1.6rem 1.8rem;
          margin: 0.5rem 0 1rem 0;
      }}
      .tarjeta-precio .etiqueta {{
          font-size: 0.85rem; letter-spacing: 0.08em; text-transform: uppercase;
          color: #E8914A; margin: 0;
      }}
      .tarjeta-precio .precio {{
          font-size: 2.8rem; font-weight: 700; line-height: 1.1; margin: 0.3rem 0;
      }}
      .tarjeta-precio .rango {{ font-size: 1rem; color: #B9C3D6; margin: 0; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# CARGA DE MODELO Y DATOS (con caché)
# =============================================================================
@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_modelo(ruta: str, version_archivo: float):
    # version_archivo (fecha de modificación) obliga a recargar si se sube un modelo nuevo
    return joblib.load(ruta)


@st.cache_data(show_spinner="Cargando el dataset…")
def cargar_datos(ruta: str, version_archivo: float) -> pd.DataFrame:
    return pd.read_csv(ruta)


@st.cache_data(show_spinner=False)
def construir_fila_base(df: pd.DataFrame) -> pd.DataFrame:
    """Una vivienda 'típica': mediana en columnas numéricas y moda en categóricas.

    La moda se calcula contando también los vacíos (dropna=False). Así, en columnas
    como PoolQC o Alley, donde lo más común es que la casa NO tenga ese elemento
    (celda vacía), la fila base también queda vacía y el Pipeline la imputa como
    'Sin_Dato', igual que en el entrenamiento, en lugar de inventarle una piscina.
    """
    X = df.drop(columns=[OBJETIVO], errors="ignore")
    valores = {}
    for col in X.columns:
        serie = X[col]
        if pd.api.types.is_numeric_dtype(serie):
            valores[col] = float(serie.median())
        else:
            valores[col] = serie.value_counts(dropna=False).index[0]
    base = pd.DataFrame([valores], columns=X.columns)
    return base


def columnas_esperadas(modelo, fila_base: pd.DataFrame) -> list:
    """Columnas que el Pipeline recibió al entrenarse (o, si no las guarda, las del CSV)."""
    nombres = getattr(modelo, "feature_names_in_", None)
    if nombres is not None:
        return list(nombres)
    return list(fila_base.columns)


def preparar_entrada(df: pd.DataFrame, columnas: list, cols_categoricas: set) -> pd.DataFrame:
    """Ordena las columnas y fija los tipos de dato que espera el Pipeline."""
    X = df[columnas].copy()
    for col in columnas:
        if col in cols_categoricas:
            # Una columna categórica completamente vacía se leería como número;
            # se fuerza a texto para que el imputador 'Sin_Dato' funcione.
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X


def formato_usd(valor: float) -> str:
    return f"${valor:,.0f}"


# -----------------------------------------------------------------------------
# Carga con mensajes amigables
# -----------------------------------------------------------------------------
modelo, error_modelo = None, None
datos, error_datos = None, None

if RUTA_MODELO.exists():
    try:
        modelo = cargar_modelo(str(RUTA_MODELO), RUTA_MODELO.stat().st_mtime)
    except Exception as exc:  # versión de scikit-learn distinta, archivo dañado, etc.
        error_modelo = (
            "No se pudo abrir `models/modelo_viviendas.joblib`. Suele pasar cuando la "
            "versión de scikit-learn instalada no coincide con la del entrenamiento "
            f"(1.6.1). Detalle técnico: {exc}"
        )
else:
    error_modelo = (
        "Aún no está el modelo. Guarden el Pipeline entrenado en Colab como "
        "`models/modelo_viviendas.joblib` y súbanlo al repositorio."
    )

if RUTA_DATOS.exists():
    try:
        datos = cargar_datos(str(RUTA_DATOS), RUTA_DATOS.stat().st_mtime)
        if OBJETIVO not in datos.columns:
            error_datos = f"`data/house_prices.csv` no tiene la columna `{OBJETIVO}`."
            datos = None
    except Exception as exc:
        error_datos = f"No se pudo leer `data/house_prices.csv`. Detalle técnico: {exc}"
else:
    error_datos = "Falta el dataset `data/house_prices.csv` en el repositorio."

fila_base, columnas, cols_categoricas = None, None, set()
if datos is not None:
    fila_base = construir_fila_base(datos)
    cols_categoricas = {
        c for c in fila_base.columns if not pd.api.types.is_numeric_dtype(datos[c])
    }
    columnas = columnas_esperadas(modelo, fila_base) if modelo is not None else list(fila_base.columns)
    faltan_en_base = [c for c in columnas if c not in fila_base.columns]
    if faltan_en_base:
        error_datos = (
            "El dataset no tiene todas las columnas con las que se entrenó el modelo: "
            + ", ".join(faltan_en_base)
        )
        fila_base = None

listo_para_predecir = modelo is not None and fila_base is not None

# =============================================================================
# ENCABEZADO
# =============================================================================
st.title("🏠 Tasador de Viviendas")
st.markdown(
    "**Modelo predictivo de precios de viviendas mediante técnicas de regresión "
    "estadística y algoritmos de Machine Learning**  \n"
    "Proyecto de Aprendizaje Estadístico · Universidad Privada Antenor Orrego (UPAO), Trujillo – Perú"
)

with st.sidebar:
    st.header("Sobre el modelo")
    st.markdown(
        f"""
- **Modelo:** {NOMBRE_MODELO}
- **Datos:** Kaggle *House Prices: Advanced Regression Techniques* (1,460 viviendas de Ames, Iowa)
- **Preprocesamiento:** imputación, escalado estándar y One-Hot dentro de un Pipeline
- **Rango de mayor precisión:** hasta {formato_usd(TOPE_P95)} (percentil 95)
        """
    )
    st.divider()
    st.caption("Estado de los archivos")
    st.write(("✅" if modelo is not None else "❌") + " Modelo")
    st.write(("✅" if datos is not None else "❌") + " Dataset")

for mensaje in (error_modelo, error_datos):
    if mensaje:
        st.error(mensaje, icon="⚠️")

tab_individual, tab_lote, tab_rendimiento = st.tabs(
    ["🏡 Tasación individual", "📄 Predicción por lote (.csv)", "📊 Rendimiento del modelo"]
)

# =============================================================================
# PESTAÑA 1: TASACIÓN INDIVIDUAL
# =============================================================================
with tab_individual:
    st.subheader("Estima el precio de una vivienda")
    st.caption(
        "Completa 10 características clave de la vivienda. El resto de los 79 atributos "
        "toma el valor típico del dataset (mediana o moda)."
    )

    with st.form("form_tasacion"):
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            overall_qual = st.slider(
                "Calidad general de materiales y acabados (OverallQual)",
                min_value=1, max_value=10, value=6,
                help="1 = muy pobre · 10 = excelente",
            )
            gr_liv_area = st.number_input(
                "Área habitable sobre el nivel del suelo, pies² (GrLivArea)",
                min_value=0, max_value=10_000, value=1500, step=50,
            )
            total_bsmt_sf = st.number_input(
                "Área total del sótano, pies² (TotalBsmtSF)",
                min_value=0, max_value=10_000, value=1000, step=50,
            )
            garage_area = st.number_input(
                "Área del garaje, pies² (GarageArea)",
                min_value=0, max_value=2_000, value=480, step=20,
            )
            bsmt_fin_sf1 = st.number_input(
                "Área terminada del sótano tipo 1, pies² (BsmtFinSF1)",
                min_value=0, max_value=10_000, value=400, step=50,
            )
        with col_b:
            garage_cars = st.selectbox(
                "Capacidad del garaje en vehículos (GarageCars)",
                options=[0, 1, 2, 3, 4], index=2,
            )
            lot_area = st.number_input(
                "Área total del terreno, pies² (LotArea)",
                min_value=0, max_value=300_000, value=9500, step=100,
            )
            first_flr_sf = st.number_input(
                "Área del primer piso, pies² (1stFlrSF)",
                min_value=0, max_value=10_000, value=1100, step=50,
            )
            year_built = st.number_input(
                "Año de construcción (YearBuilt)",
                min_value=1880, max_value=2026, value=2000, step=1,
            )
            year_remod = st.number_input(
                "Año de remodelación (YearRemodAdd)",
                min_value=1950, max_value=2026, value=2005, step=1,
                help="Si nunca se remodeló, usa el mismo año de construcción.",
            )

        estimar = st.form_submit_button(
            "Estimar Precio de Venta", type="primary", width="stretch",
            disabled=not listo_para_predecir,
        )

    st.info(
        f"El modelo se entrenó con viviendas de hasta **{formato_usd(TOPE_P95)}** "
        "(percentil 95 del precio). Su mayor precisión se da en ese rango; para casas "
        "más caras las estimaciones son poco confiables.",
        icon="ℹ️",
    )

    if estimar and listo_para_predecir:
        entrada = fila_base.copy()
        valores_usuario = {
            "OverallQual": overall_qual,
            "GrLivArea": gr_liv_area,
            "TotalBsmtSF": total_bsmt_sf,
            "GarageArea": garage_area,
            "BsmtFinSF1": bsmt_fin_sf1,
            "GarageCars": garage_cars,
            "LotArea": lot_area,
            "1stFlrSF": first_flr_sf,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
        }
        for col, valor in valores_usuario.items():
            entrada[col] = float(valor)

        # Avisos de coherencia (no bloquean la estimación)
        if year_remod < year_built:
            st.warning("El año de remodelación es anterior al de construcción. Revisa los datos.")
        if first_flr_sf > gr_liv_area:
            st.warning("El primer piso no puede ser mayor que el área habitable total (GrLivArea).")
        if bsmt_fin_sf1 > total_bsmt_sf:
            st.warning("El área terminada del sótano supera al área total del sótano.")

        try:
            X_entrada = preparar_entrada(entrada, columnas, cols_categoricas)
            precio = float(modelo.predict(X_entrada)[0])
        except Exception as exc:
            st.error("No se pudo calcular la estimación con estos datos.", icon="⚠️")
            with st.expander("Detalle técnico"):
                st.code(str(exc))
        else:
            if precio <= 0:
                st.warning(
                    "Con esta combinación de valores el modelo no da un precio válido. "
                    "Prueba con características más cercanas a una vivienda real."
                )
            else:
                minimo = max(precio - MAE_PRUEBA, 0)
                maximo = precio + MAE_PRUEBA
                st.markdown(
                    f"""
                    <div class="tarjeta-precio">
                      <p class="etiqueta">Precio de venta estimado</p>
                      <p class="precio">{formato_usd(precio)} USD</p>
                      <p class="rango">Rango orientativo: {formato_usd(minimo)} – {formato_usd(maximo)}
                      (± {formato_usd(MAE_PRUEBA)}, error absoluto medio en prueba)</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if precio > TOPE_P95:
                    st.warning(
                        f"La estimación supera {formato_usd(TOPE_P95)}: está fuera del rango "
                        "en el que se entrenó el modelo, tómala con cautela."
                    )

            with st.expander("Ver todos los valores enviados al modelo"):
                valores_tabla = pd.DataFrame(
                    {
                        "Variable": entrada.columns,
                        "Valor": [
                            "(vacío)" if pd.isna(v) else str(v)
                            for v in entrada.iloc[0].tolist()
                        ],
                        "Origen": [
                            "Formulario" if c in valores_usuario else "Valor típico del dataset"
                            for c in entrada.columns
                        ],
                    }
                )
                st.dataframe(valores_tabla, width="stretch", hide_index=True)

# =============================================================================
# PESTAÑA 2: PREDICCIÓN POR LOTE
# =============================================================================
with tab_lote:
    st.subheader("Predice el precio de muchas viviendas a la vez")
    st.caption(
        "Sube un archivo .csv con el mismo formato del dataset de Kaggle (por ejemplo "
        "`test.csv`). Si incluye la columna SalePrice, se ignora."
    )

    archivo = st.file_uploader("Archivo .csv", type=["csv"], disabled=not listo_para_predecir)

    if archivo is not None and listo_para_predecir:
        try:
            df_lote = pd.read_csv(archivo)
        except Exception as exc:
            st.error(f"No se pudo leer el archivo. ¿Es un CSV válido? Detalle: {exc}", icon="⚠️")
            df_lote = None

        if df_lote is not None and df_lote.empty:
            st.error("El archivo no tiene filas.", icon="⚠️")
            df_lote = None

        if df_lote is not None:
            df_lote = df_lote.drop(columns=[OBJETIVO], errors="ignore")
            faltantes = [c for c in columnas if c not in df_lote.columns]
            continuar = True

            if faltantes:
                if len(faltantes) == len(columnas):
                    st.error(
                        "Ninguna columna del archivo coincide con las del dataset. "
                        "Revisa que sea el formato de House Prices (Kaggle).",
                        icon="⚠️",
                    )
                    continuar = False
                else:
                    st.warning(
                        f"Al archivo le faltan {len(faltantes)} de las {len(columnas)} "
                        "columnas esperadas: " + ", ".join(faltantes[:15])
                        + (" …" if len(faltantes) > 15 else ""),
                        icon="⚠️",
                    )
                    continuar = st.checkbox(
                        "Completar las columnas faltantes con los valores típicos del "
                        "dataset (mediana/moda) y continuar"
                    )

            if continuar:
                for col in faltantes:
                    df_lote[col] = fila_base[col].iloc[0]
                try:
                    X_lote = preparar_entrada(df_lote, columnas, cols_categoricas)
                    predicciones = modelo.predict(X_lote)
                except Exception as exc:
                    st.error("No se pudieron calcular las predicciones.", icon="⚠️")
                    with st.expander("Detalle técnico"):
                        st.code(str(exc))
                else:
                    resultado = df_lote.copy()
                    resultado["SalePrice_Predicho"] = np.round(predicciones, 2)

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Viviendas", f"{len(resultado):,}")
                    m2.metric("Precio medio predicho", formato_usd(float(np.mean(predicciones))))
                    m3.metric(
                        f"Sobre {formato_usd(TOPE_P95)}",
                        f"{int((predicciones > TOPE_P95).sum()):,}",
                        help="Predicciones fuera del rango de mayor precisión del modelo.",
                    )

                    cols_vista = [
                        c for c in ["Id", "OverallQual", "GrLivArea", "SalePrice_Predicho"]
                        if c in resultado.columns
                    ]
                    st.dataframe(
                        resultado[cols_vista].head(50),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "SalePrice_Predicho": st.column_config.NumberColumn(
                                "SalePrice_Predicho", format="$%.2f"
                            )
                        },
                    )
                    if len(resultado) > 50:
                        st.caption(f"Vista previa de 50 de {len(resultado):,} filas.")

                    st.download_button(
                        "Descargar CSV con predicciones",
                        data=resultado.to_csv(index=False).encode("utf-8"),
                        file_name="predicciones_viviendas.csv",
                        mime="text/csv",
                        type="primary",
                    )

# =============================================================================
# PESTAÑA 3: RENDIMIENTO DEL MODELO
# =============================================================================
with tab_rendimiento:
    st.subheader("Resultados del proyecto")

    st.markdown("##### Validación cruzada (5-Fold CV sobre 1,109 registros)")
    tabla_cv = pd.DataFrame(
        [
            {
                "Modelo": m,
                "RMSE (media ± DE)": f"${rm:,.2f} ± {rs:,.2f}",
                "MAE (media ± DE)": f"${am:,.2f} ± {as_:,.2f}",
                "R² (media ± DE)": f"{r2m:.4f} ± {r2s:.4f}",
            }
            for m, rm, rs, am, as_, r2m, r2s in RESULTADOS_CV
        ]
    )
    st.dataframe(tabla_cv, width="stretch", hide_index=True)

    st.markdown(f"##### Evaluación final en prueba ({N_PRUEBA} casas dentro del tope de {formato_usd(TOPE_P95)})")
    tabla_prueba = pd.DataFrame(
        [
            {
                "Modelo": m + ("  ← modelo de esta app" if m == MODELO_EN_APP else ""),
                "RMSE": f"${rmse:,.2f}",
                "MAE": f"${mae:,.2f}",
                "R²": f"{r2:.4f}",
            }
            for m, rmse, mae, r2 in RESULTADOS_PRUEBA
        ]
    )
    st.dataframe(tabla_prueba, width="stretch", hide_index=True)

    st.markdown("##### Top 10 variables más importantes (Feature Importance)")
    imp = pd.DataFrame(IMPORTANCIA_VARIABLES, columns=["Variable", "Importancia"])
    imp = imp.sort_values("Importancia", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=imp["Importancia"],
            y=imp["Variable"],
            orientation="h",
            marker_color=[NARANJA if v == imp["Importancia"].max() else AZUL for v in imp["Importancia"]],
            text=[f"{v:.4f}" for v in imp["Importancia"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=430,
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis_title="Importancia relativa",
        yaxis_title=None,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TINTA),
        xaxis=dict(range=[0, imp["Importancia"].max() * 1.15], gridcolor="#E2DFD6"),
    )
    st.plotly_chart(fig, width="stretch")

    st.caption(
        "RMSE: raíz del error cuadrático medio · MAE: error absoluto medio · "
        "R²: proporción de la variación del precio explicada por el modelo. "
        "Valores en dólares estadounidenses (USD)."
    )

st.divider()
st.caption("Proyecto académico de Aprendizaje Estadístico · UPAO · Trujillo, Perú")
