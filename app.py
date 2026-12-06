"""
app.py  -  Dashboard interactivo: Series de tiempo de taxis de Nueva York
=========================================================================
Examen Final - Minería de Datos II.

Cómo ejecutarlo (desde la carpeta raíz del repositorio):
    python -m streamlit run app.py

El dashboard lee data/raw/ST_taxis_clean.csv y EJECUTA EN VIVO:
EDA, descomposición, estacionariedad, residuos, ACF/PACF, modelos de
pronóstico (Baseline, Naive estacional, Holt-Winters, Prophet, LightGBM)
y escenarios futuros.

Estructura del archivo:
  1. CONFIGURACIÓN DE LA PORTADA  (aquí se editan los datos de la portada)
  2. Estilo (colores y CSS)
  3. Funciones de datos y modelos
  4. Una función por pestaña
  5. main()  -> arma las pestañas
"""

# ----------------------------------------------------------------------------
# IMPORTACIONES
# ----------------------------------------------------------------------------
import base64
import inspect
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
logging.getLogger("prophet").setLevel(logging.CRITICAL)

# ============================================================================
# 1. CONFIGURACIÓN DE LA PORTADA  ->  EDITEN SOLO ESTA PARTE
# ============================================================================
PORTADA = {
    # Logo de la CUC: pueden poner la ruta de un archivo (ej. "assets/logo_cuc.png")
    # o la dirección (URL) directa de una imagen. Si lo dejan vacío, el dashboard
    # busca automáticamente el archivo  assets/logo_cuc.png
    "logo": "",
    "institucion": "Colegio Universitario de Cartago (CUC)",
    "materia": "Minería de Datos II (BD-162)",
    "integrantes": [
        "Johel Josue Barquero Carvajal",
        "Fabián Brenes Loria",
        "Edward Steven Vindas Rivera",
        "Marisol Víquez Rivera",
        "Sharon Valeria Obando Gómez",
    ],
    "profesor": "Ronald Córdoba Vega",
    "tema": "Análisis y pronóstico de series de tiempo: demanda de taxis en Nueva York",
    "fecha_entrega": "08 de diciembre de 2026",
    "anio": "2026",  # sale centrado al final de la portada
}

NOMBRE_CSV = "ST_taxis_clean.csv"
PERIODO = 24  # el patrón se repite cada 24 horas (un día)

# ============================================================================
# 2. ESTILO: colores del tema (taxi amarillo de NY + azul noche)
# ============================================================================
AMARILLO = "#F5B700"
FONDO = "#0B1220"
TARJETA = "#131C2E"
BORDE = "#24304A"
TEXTO = "#E8ECF4"
GRIS = "#94A3B8"
AZUL = "#38BDF8"
MORADO = "#A78BFA"
VERDE = "#34D399"
ROJO = "#F87171"

COLOR_MODELO = {
    "Baseline": GRIS,
    "Naive estacional": MORADO,
    "Holt-Winters": AZUL,
    "Prophet": AMARILLO,
    "Rezagos (LightGBM)": VERDE,
}
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]

CSS = """
<style>
.stApp {background: radial-gradient(1200px 600px at 15% -10%, #16233f 0%, #0B1220 55%);}
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 3.6rem; max-width: 1280px;}
h1, h2, h3, h4 {letter-spacing: -0.3px;}
section[data-testid="stSidebar"] {background: #0E1627; border-right: 1px solid #24304A;}

/* ---- pestañas (sirve para distintas versiones de Streamlit) ---- */
.stTabs [role="tablist"] {gap: 6px; flex-wrap: wrap; border-bottom: none;}
.stTabs [role="tab"] {
    background: #131C2E; border: 1px solid #24304A; border-radius: 10px;
    padding: 6px 11px; height: auto;}
.stTabs [role="tab"] p {font-size: 0.84rem; font-weight: 600; color: #C7D0E0;}
.stTabs [role="tab"][aria-selected="true"] {background: #F5B700; border-color: #F5B700;}
.stTabs [role="tab"][aria-selected="true"] p {color: #0B1220 !important; font-weight: 800;}
.stTabs .react-aria-SelectionIndicator,
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---- tarjetas ---- */
.card {background: #131C2E; border: 1px solid #24304A; border-radius: 14px;
       padding: 18px 22px; margin-bottom: 12px;}
.kpi {background: linear-gradient(160deg, #16233f, #131C2E); border: 1px solid #24304A;
      border-left: 5px solid #F5B700; border-radius: 12px; padding: 14px 18px;}
.kpi-t {font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 1px;}
.kpi-v {font-size: 1.9rem; font-weight: 800; color: #FFFFFF; line-height: 1.15;}
.kpi-d {font-size: 0.8rem; color: #94A3B8;}
.nota {border-left: 5px solid #38BDF8; background: rgba(56,189,248,0.10);
       border-radius: 8px; padding: 12px 18px; margin: 10px 0 16px 0; color: #E8ECF4;}
.nota.ok {border-left-color: #34D399; background: rgba(52,211,153,0.10);}
.nota.alerta {border-left-color: #F5B700; background: rgba(245,183,0,0.10);}
.nota.mal {border-left-color: #F87171; background: rgba(248,113,113,0.10);}
.titulo-seccion {border-left: 6px solid #F5B700; background: rgba(245,183,0,0.08);
       padding: 8px 16px; border-radius: 6px; margin: 6px 0 14px 0;}
.ts-t {font-size: 1.3rem; font-weight: 800; color: #FFFFFF; line-height: 1.3;}
.ts-d {font-size: 0.88rem; color: #94A3B8; margin-top: 2px;}

/* ---- portada ---- */
.checker {height: 16px; border-radius: 4px;
    background: repeating-conic-gradient(#F5B700 0 25%, #0B1220 0 50%) 0 0 / 32px 32px;}
.portada {background: linear-gradient(160deg, #16233f 0%, #101a30 100%);
    border: 1px solid #24304A; border-radius: 18px; padding: 34px 46px 26px 46px;
    text-align: center; margin-top: 6px;}
.portada img {max-height: 96px; margin-bottom: 8px;}
.logo-vacio {display: inline-block; border: 2px dashed #F5B700; color: #F5B700;
    border-radius: 12px; padding: 18px 34px; font-weight: 800; letter-spacing: 3px;}
.inst {color: #94A3B8; letter-spacing: 3px; font-size: 0.85rem; text-transform: uppercase; margin-top: 10px;}
.portada h1 {font-size: 2.3rem; margin: 14px 0 4px 0; color: #FFFFFF;}
.portada .sub {color: #F5B700; font-size: 1.05rem; font-weight: 600; margin-bottom: 22px;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px;
    text-align: left; margin-top: 12px;}
.dato {background: #0F1829; border: 1px solid #24304A; border-radius: 12px; padding: 14px 18px;}
.dato .e {font-size: 0.72rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 1.5px;}
.dato .v {font-size: 1.08rem; color: #FFFFFF; font-weight: 600; margin-top: 2px;}
.dato.ancho {grid-column: 1 / -1;}
.anio {font-size: 2.6rem; font-weight: 800; color: #F5B700; margin-top: 26px; letter-spacing: 6px;}
</style>
"""

# ---- compatibilidad con distintas versiones de Streamlit ----
_PLOTLY_USA_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DF_USA_WIDTH = "width" in inspect.signature(st.dataframe).parameters


def mostrar(fig):
    """Muestra un gráfico de Plotly ocupando todo el ancho."""
    if _PLOTLY_USA_WIDTH:
        st.plotly_chart(fig, width="stretch", theme=None)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None)


def tabla(df, **kw):
    """Muestra una tabla ocupando todo el ancho."""
    if _DF_USA_WIDTH:
        st.dataframe(df, width="stretch", **kw)
    else:
        st.dataframe(df, use_container_width=True, **kw)


def estilo(fig, titulo="", alto=420):
    """Aplica el mismo estilo (oscuro y transparente) a todos los gráficos."""
    fig.update_layout(
        template="plotly_dark", height=alto,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXTO), hovermode="x unified",
        title=dict(text=titulo, x=0.01, y=0.97, yanchor="top", font=dict(size=17)),
        margin=dict(l=10, r=10, t=85 if titulo else 30, b=10),
        legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0),
    )
    fig.update_xaxes(gridcolor="#1F2A44", zerolinecolor="#24304A")
    fig.update_yaxes(gridcolor="#1F2A44", zerolinecolor="#24304A")
    return fig


def kpi(titulo, valor, detalle=""):
    return (f'<div class="kpi"><div class="kpi-t">{titulo}</div>'
            f'<div class="kpi-v">{valor}</div><div class="kpi-d">{detalle}</div></div>')


def fila_kpis(items):
    """Dibuja una fila de tarjetas KPI. items = [(titulo, valor, detalle), ...]"""
    cols = st.columns(len(items))
    for col, (t, v, d) in zip(cols, items):
        col.markdown(kpi(t, v, d), unsafe_allow_html=True)


def nota(texto, tipo=""):
    """Caja de interpretación. tipo: '', 'ok', 'alerta' o 'mal'."""
    st.markdown(f'<div class="nota {tipo}">{texto}</div>', unsafe_allow_html=True)


def seccion(titulo, descripcion=""):
    st.markdown(f'<div class="titulo-seccion"><div class="ts-t">{titulo}</div>'
                f'<div class="ts-d">{descripcion}</div></div>', unsafe_allow_html=True)


# ============================================================================
# 3. DATOS
# ============================================================================
def buscar_csv():
    """Busca ST_taxis_clean.csv en la carpeta del app y en sus carpetas padre."""
    base = Path(__file__).resolve().parent
    for carpeta in (base, *base.parents):
        for sub in (".", "data/raw", "data/processed"):
            candidato = carpeta / sub / NOMBRE_CSV
            if candidato.is_file():
                return candidato
    return None


@st.cache_data(show_spinner=False)
def cargar_viajes(origen):
    """Lee el CSV y crea las variables derivadas que usa el EDA."""
    df = pd.read_csv(origen, parse_dates=["pickup", "dropoff"])
    df["duracion_min"] = (df["dropoff"] - df["pickup"]).dt.total_seconds() / 60
    horas = df["duracion_min"] / 60
    df["velocidad_mph"] = np.where((horas > 0) & (df["distance"] > 0), df["distance"] / horas, np.nan)
    df.loc[df["velocidad_mph"] > 80, "velocidad_mph"] = np.nan
    df["hora"] = df["pickup"].dt.hour
    df["dia_semana"] = df["pickup"].dt.dayofweek
    df["propina_pct"] = np.where(df["fare"] > 0, df["tip"] / df["fare"] * 100, np.nan)
    df["mismo_borough"] = df["pickup_borough"] == df["dropoff_borough"]
    return df



def construir_serie(df, excluir_primer_dia_parcial):
    """Cuenta los viajes por hora (las horas sin viajes quedan en 0)."""
    s = df.set_index("pickup").resample("h").size().astype(float)
    s.name = "viajes"

    if excluir_primer_dia_parcial and s.index[0].hour != 0:
        s = s[s.index >= s.index[0].normalize() + pd.Timedelta(days=1)]

    return s



# ============================================================================
# 3B. MODELOS DE PRONÓSTICO (cada uno recibe la serie de entrenamiento y
#     cuántas horas hay que pronosticar, y devuelve una serie con el pronóstico)
# ============================================================================
MODELOS = ["Baseline", "Naive estacional", "Holt-Winters", "Prophet", "Rezagos (LightGBM)"]


def _indice_futuro(train, h):
    return pd.date_range(train.index[-1] + pd.Timedelta(hours=1), periods=h, freq="h")


def _baseline(train, h):
    """Repite el último valor observado."""
    return np.repeat(train.iloc[-1], h), {}


def _naive_estacional(train, h):
    """Repite las últimas 24 horas una y otra vez."""
    return np.resize(train.values[-PERIODO:], h), {}


def _holt_winters(train, h):
    """Suavizamiento exponencial con tendencia y estacionalidad diaria aditiva."""
    ajuste = ExponentialSmoothing(train, trend="add", seasonal="add",
                                  seasonal_periods=PERIODO,
                                  initialization_method="estimated").fit()
    return ajuste.forecast(h).values, {}


def _prophet(train, h):
    """Prophet con estacionalidad diaria distinta entre semana y fin de semana."""
    from prophet import Prophet
    datos = pd.DataFrame({"ds": train.index, "y": train.values})
    datos["laboral"] = datos["ds"].dt.dayofweek < 5
    datos["finde"] = ~datos["laboral"]
    modelo = Prophet(daily_seasonality=False, weekly_seasonality=True,
                     yearly_seasonality=False, changepoint_prior_scale=0.5)
    modelo.add_seasonality("diaria_laboral", period=1, fourier_order=8, condition_name="laboral")
    modelo.add_seasonality("diaria_finde", period=1, fourier_order=8, condition_name="finde")
    modelo.fit(datos)
    futuro = pd.DataFrame({"ds": _indice_futuro(train, h)})
    futuro["laboral"] = futuro["ds"].dt.dayofweek < 5
    futuro["finde"] = ~futuro["laboral"]
    return modelo.predict(futuro)["yhat"].clip(lower=0).values, {}


def _rezagos(train, h):
    """LightGBM con hora, día de la semana y viajes de hace 1, 2, 3 y 24 horas."""
    import lightgbm as lgb
    rezagos = (1, 2, 3, 24)
    base = pd.DataFrame({"hora": train.index.hour, "dia_semana": train.index.dayofweek},
                        index=train.index)
    for r in rezagos:
        base[f"lag_{r}"] = train.shift(r)
    base = base.dropna()
    modelo = lgb.LGBMRegressor(num_leaves=8, n_estimators=300, learning_rate=0.1,
                               min_child_samples=10, random_state=0, verbose=-1)
    modelo.fit(base, train.loc[base.index])
    historial = list(train.values)
    pred = []
    for t in _indice_futuro(train, h):  # pronóstico recursivo: cada predicción alimenta la siguiente
        fila = [t.hour, t.dayofweek] + [historial[-r] for r in rezagos]
        valor = max(0.0, float(modelo.predict(pd.DataFrame([fila], columns=base.columns))[0]))
        historial.append(valor)
        pred.append(valor)
    imp = pd.Series(modelo.feature_importances_ / modelo.feature_importances_.sum(), index=base.columns)
    return np.array(pred), {"importancias": imp}


_FUNCIONES = {"Baseline": _baseline, "Naive estacional": _naive_estacional,
              "Holt-Winters": _holt_winters, "Prophet": _prophet,
              "Rezagos (LightGBM)": _rezagos}



@st.cache_data(show_spinner=False, hash_funcs={pd.Series: lambda s: pd.util.hash_pandas_object(s).values.tobytes()})
def pronosticar(nombre, train, h):
    """Ajusta el modelo con la serie de entrenamiento y pronostica h horas."""
    valores, extra = _FUNCIONES[nombre](train, h)
    return pd.Series(
        np.asarray(valores, dtype=float),
        index=_indice_futuro(train, h)
    ), extra



def modelo_disponible(nombre):
    """Revisa si la librería del modelo está instalada."""
    try:
        if nombre == "Prophet":
            import prophet  # noqa: F401
        if nombre == "Rezagos (LightGBM)":
            import lightgbm  # noqa: F401
        return True
    except Exception:
        return False


def metricas(real, pred):
    error = real.values - pred.values
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "WAPE_%": np.abs(error).sum() / real.sum() * 100}


def tabla_comparativa(test, preds):
    filas = {n: metricas(test, p) for n, p in preds.items()}
    t = pd.DataFrame(filas).T
    if "Baseline" in t.index:
        t["Mejora_RMSE_vs_Baseline_%"] = (1 - t["RMSE"] / t.loc["Baseline", "RMSE"]) * 100
    return t.sort_values("RMSE").round(2)


def resumen_residuos(test, preds):
    filas = {}
    for n, p in preds.items():
        r = test.values - p.values
        lb = float(acorr_ljungbox(r, lags=[PERIODO], return_df=True)["lb_pvalue"].iloc[0])
        filas[n] = {"Media": r.mean(), "Desv_est": r.std(),
                    "Sesgo_%": r.mean() / test.mean() * 100, "Ljung_Box_p": lb,
                    "Conclusión": "ruido blanco" if lb > 0.05 else "queda patrón"}
    return pd.DataFrame(filas).T


@st.cache_data(show_spinner=False)
def validacion_cruzada(train, nombres, folds=4, horas=72):
    """Validación temporal: entrena con el pasado y valida en las 72 h siguientes (4 veces)."""
    filas = []
    for k in range(folds):
        corte = len(train) - (folds - k) * horas
        tr, va = train.iloc[:corte], train.iloc[corte:corte + horas]
        for n in nombres:
            pred, _ = pronosticar(n, tr, horas)
            m = metricas(va, pred)
            filas.append({"modelo": n, "fold": k + 1, "MAE": m["MAE"], "RMSE": m["RMSE"]})
    return pd.DataFrame(filas)


# ============================================================================
# 4. PESTAÑAS
# ============================================================================
# ---------------------------------------------------------------- PORTADA ---
def _logo_html():
    """Devuelve la etiqueta <img> del logo (archivo local o URL) o un cuadro vacío."""
    logo = PORTADA["logo"].strip()
    if not logo:
        for ext in ("png", "jpg", "jpeg", "svg", "webp"):
            local = Path(__file__).resolve().parent / "assets" / f"logo_cuc.{ext}"
            if local.is_file():
                logo = str(local)
                break
    if not logo:
        return '<div class="logo-vacio">LOGO CUC</div>'
    if logo.startswith("http"):
        return f'<img src="{logo}" alt="Logo CUC">'
    ruta = Path(logo)
    if not ruta.is_absolute():
        ruta = Path(__file__).resolve().parent / ruta
    if ruta.is_file():
        tipo = "svg+xml" if ruta.suffix.lower() == ".svg" else ruta.suffix.lower().strip(".")
        datos = base64.b64encode(ruta.read_bytes()).decode()
        return f'<img src="data:image/{tipo};base64,{datos}" alt="Logo CUC">'
    return '<div class="logo-vacio">LOGO CUC</div>'


def pestana_portada():
    p = PORTADA
    integrantes = "".join(f"<div>{n}</div>" for n in p["integrantes"])
    st.markdown('<div class="checker"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="portada">
        {_logo_html()}
        <div class="inst">{p["institucion"]}</div>
        <h1>🚕 {p["tema"]}</h1>
        <div class="sub">Examen final · CRISP-DM · Pipeline orientado a objetos</div>
        <div class="grid">
            <div class="dato"><div class="e">Materia</div><div class="v">{p["materia"]}</div></div>
            <div class="dato"><div class="e">Profesor</div><div class="v">{p["profesor"]}</div></div>
            <div class="dato"><div class="e">Fecha de entrega</div><div class="v">{p["fecha_entrega"]}</div></div>
            <div class="dato ancho"><div class="e">Integrantes</div><div class="v">{integrantes}</div></div>
        </div>
        <div class="anio">{p["anio"]}</div>
    </div>""", unsafe_allow_html=True)
    st.markdown('<div class="checker" style="margin-top:12px"></div>', unsafe_allow_html=True)
    st.caption("Use las pestañas de arriba para recorrer el análisis. "
               "Todo lo que ve se calcula en vivo con los datos del archivo.")


# ------------------------------------------------------------ DATOS Y SERIE -
def pestana_datos(df, serie):
    seccion("📊 Datos y serie horaria",
            "Cada viaje se convierte en un conteo de viajes por hora.")
    fila_kpis([
        ("Viajes", f"{len(df):,}", "filas del archivo limpio"),
        ("Horas en la serie", f"{len(serie):,}", f"{serie.index.min():%d %b} → {serie.index.max():%d %b %Y}"),
        ("Promedio por hora", f"{serie.mean():.1f}", f"máx. {serie.max():.0f} · mín. {serie.min():.0f}"),
        ("Horas sin viajes", f"{int((serie == 0).sum())}", "valor 0 (sobre todo madrugada)"),
    ])
    st.write("")
    suavizar = st.checkbox("Mostrar promedio móvil de 24 horas (tendencia suave)", value=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=serie.index, y=serie.values, name="Viajes por hora",
                             line=dict(color=AMARILLO, width=1.4)))
    if suavizar:
        fig.add_trace(go.Scatter(x=serie.index, y=serie.rolling(24, center=True).mean(),
                                 name="Promedio móvil 24 h", line=dict(color="#FFFFFF", width=2.4)))
    fig.update_xaxes(rangeslider_visible=True)
    mostrar(estilo(fig, "Viajes de taxi por hora", 430))
    nota("<b>Cómo leerlo:</b> el eje horizontal es el tiempo y el vertical la cantidad de viajes. "
         "No se ve una subida o bajada larga en un solo mes, pero sí altibajos que se repiten "
         "aproximadamente una vez al día: es la <b>estacionalidad diaria</b>. "
         "Puede acercarse con el control deslizante de abajo.")
    c1, c2 = st.columns(2)
    with c1:
        diaria = serie.resample("D").sum()
        fig = go.Figure(go.Bar(x=diaria.index, y=diaria.values, marker_color=AZUL, name="Viajes"))
        mostrar(estilo(fig, "Total de viajes por día", 340))
    with c2:
        st.markdown("**Primeras filas del archivo**")
        cols = ["pickup", "dropoff", "passengers", "distance", "fare", "tip", "total",
                "color", "payment", "pickup_borough"]
        tabla(df[cols].head(12), hide_index=True)


# -------------------------------------------------------------------- EDA ---
def pestana_eda(df):
    seccion("🔎 Análisis exploratorio (EDA)", "Estadística descriptiva, distribuciones, patrones y relaciones.")
    t1, t2, t3, t4, t5 = st.tabs(["Resumen", "Distribuciones", "Patrón por hora y día",
                                  "Relaciones", "Zonas y pagos"])
    numericas = ["distance", "fare", "tip", "tolls", "total", "duracion_min", "velocidad_mph", "passengers"]

    with t1:
        fila_kpis([
            ("Distancia mediana", f"{df['distance'].median():.2f} mi", "el viaje típico es corto"),
            ("Duración mediana", f"{df['duracion_min'].median():.0f} min", ""),
            ("Tarifa mediana", f"${df['fare'].median():.2f}", ""),
            ("Propina media", f"{df['propina_pct'].mean():.1f}%", "sobre la tarifa"),
        ])
        st.write("")
        st.markdown("**Estadísticas descriptivas de las variables numéricas**")
        tabla(df[numericas].describe().T.round(2))
        nota("Las variables de dinero y distancia son <b>asimétricas</b>: muchos viajes cortos y baratos "
             "y unos pocos muy largos o caros (por ejemplo, al aeropuerto). Por eso la mediana describe "
             "mejor al viaje típico que el promedio.")

    with t2:
        var = st.selectbox("Variable a explorar", numericas, index=1, key="eda_var")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Histogram(x=df[var].dropna(), nbinsx=40, marker_color=AMARILLO))
            fig.update_layout(bargap=0.05)
            mostrar(estilo(fig, f"Distribución de {var}", 340))
        with c2:
            fig = go.Figure(go.Box(x=df[var].dropna(), marker_color=AZUL, name=var, boxpoints="outliers"))
            mostrar(estilo(fig, f"Diagrama de caja de {var}", 340))
        q1, q3 = df[var].quantile([0.25, 0.75])
        iqr = q3 - q1
        fuera = ((df[var] < q1 - 1.5 * iqr) | (df[var] > q3 + 1.5 * iqr)).mean() * 100
        nota(f"Con la regla del rango intercuartil (IQR), <b>{fuera:.1f}%</b> de los viajes son valores atípicos en "
             f"<b>{var}</b>. No se eliminan: son viajes reales, solo extremos.")
        c1, c2 = st.columns(2)
        for col, campo, titulo in [(c1, "color", "Color del taxi"), (c2, "pickup_borough", "Distrito de recogida")]:
            cuenta = df[campo].value_counts()
            fig = go.Figure(go.Bar(x=cuenta.index, y=cuenta.values, marker_color=AMARILLO if campo == "color" else VERDE))
            with col:
                mostrar(estilo(fig, titulo, 300))
        c1, c2 = st.columns(2)
        pagos = df["payment"].value_counts()
        with c1:
            mostrar(estilo(go.Figure(go.Bar(x=pagos.index, y=pagos.values, marker_color=AZUL)), "Método de pago", 300))
        with c2:
            pas = df["passengers"].value_counts().sort_index()
            mostrar(estilo(go.Figure(go.Bar(x=pas.index.astype(str), y=pas.values, marker_color=MORADO)),
                           "Pasajeros por viaje", 300))

    with t3:
        c1, c2 = st.columns(2)
        por_hora = df.groupby("hora").size()
        colores = [AMARILLO if v >= por_hora.quantile(0.85) else "#3B4A6B" for v in por_hora.values]
        with c1:
            mostrar(estilo(go.Figure(go.Bar(x=por_hora.index, y=por_hora.values, marker_color=colores)),
                           "Viajes según la hora del día", 340))
        por_dia = df.groupby("dia_semana").size().reindex(range(7), fill_value=0)
        colores_d = [AMARILLO if v == por_dia.max() else "#3B4A6B" for v in por_dia.values]
        with c2:
            mostrar(estilo(go.Figure(go.Bar(x=DIAS, y=por_dia.values, marker_color=colores_d)),
                           "Viajes según el día de la semana", 340))
        mapa = df.groupby(["dia_semana", "hora"]).size().unstack(fill_value=0).reindex(range(7), fill_value=0)
        fig = go.Figure(go.Heatmap(z=mapa.values, x=mapa.columns, y=DIAS,
                                   colorscale=[[0, "#0F1829"], [0.5, "#8a6a00"], [1, AMARILLO]],
                                   colorbar=dict(title="Viajes")))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(hovermode="closest")
        mostrar(estilo(fig, "Mapa de calor: día de la semana × hora", 360))
        pico = por_hora.idxmax()
        nota(f"La demanda es mínima de madrugada y sube durante el día hasta un pico a las "
             f"<b>{pico}:00</b>. El día con más viajes es <b>{DIAS[int(por_dia.idxmax())]}</b>. "
             "Las zonas más claras del mapa de calor son las horas y días de mayor demanda.")
        vel = df.groupby("hora")["velocidad_mph"].mean()
        mostrar(estilo(go.Figure(go.Bar(x=vel.index, y=vel.values.round(1), marker_color=VERDE)),
                       "Velocidad media por hora (mph)", 300))
        nota("En el horario de mayor tráfico la velocidad baja; de madrugada los taxis circulan mucho más rápido.")

    with t4:
        cols_corr = ["distance", "fare", "tip", "tolls", "total", "duracion_min", "velocidad_mph", "passengers"]
        corr = df[cols_corr].corr().round(2)
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1, zmid=0,
                                   colorscale=[[0, AZUL], [0.5, "#131C2E"], [1, AMARILLO]],
                                   text=corr.values, texttemplate="%{text}", colorbar=dict(title="r")))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(hovermode="closest")
        mostrar(estilo(fig, "Matriz de correlación", 460))
        nota("<b>Distancia, tarifa y total</b> están casi perfectamente relacionadas (correlación muy alta): "
             "cuanto más lejos, más caro. El número de pasajeros casi no se relaciona con nada.")
        muestra = df.dropna(subset=["distance", "fare"])
        fig = go.Figure()
        for color, c in [("yellow", AMARILLO), ("green", VERDE)]:
            sub = muestra[muestra["color"] == color]
            fig.add_trace(go.Scattergl(x=sub["distance"], y=sub["fare"], mode="markers", name=color,
                                       marker=dict(color=c, size=5, opacity=0.55)))
        fig.update_layout(hovermode="closest", xaxis_title="Distancia (millas)", yaxis_title="Tarifa (USD)")
        mostrar(estilo(fig, "Distancia vs. tarifa", 400))

    with t5:
        c1, c2 = st.columns(2)
        zonas = df["pickup_zone"].value_counts().head(10).sort_values()
        with c1:
            fig = go.Figure(go.Bar(x=zonas.values, y=zonas.index, orientation="h", marker_color=AMARILLO))
            fig.update_layout(hovermode="closest")
            mostrar(estilo(fig, "Top 10 zonas de recogida", 400))
        with c2:
            prop = df.groupby("payment")["propina_pct"].mean().round(1).sort_values()
            fig = go.Figure(go.Bar(x=prop.values, y=prop.index, orientation="h", marker_color=AZUL))
            fig.update_layout(hovermode="closest")
            mostrar(estilo(fig, "Propina media (%) por método de pago", 400))
        orden = ["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "Unknown"]
        m = pd.crosstab(df["pickup_borough"], df["dropoff_borough"])
        filas = [o for o in orden if o in m.index]
        colus = [o for o in orden if o in m.columns]
        m = m.loc[filas, colus]
        fig = go.Figure(go.Heatmap(z=m.values, x=m.columns, y=m.index, text=m.values, texttemplate="%{text}",
                                   colorscale=[[0, "#0F1829"], [1, AMARILLO]], showscale=False))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(hovermode="closest", xaxis_title="Destino", yaxis_title="Origen")
        mostrar(estilo(fig, "Viajes entre distritos (origen → destino)", 380))
        nota("<b>Hallazgo:</b> los viajes pagados en efectivo casi no registran propina. Lo más probable es que "
             "el sistema solo capture las propinas pagadas con tarjeta, no que los clientes no den propina.", "alerta")


# ------------------------------------------- DESCOMPOSICIÓN / ESTACIONARIEDAD
def figura_descomposicion(res, modelo):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=("Observado", "Tendencia", "Estacionalidad", "Residuo"))
    fig.add_trace(go.Scatter(x=res.observed.index, y=res.observed, line=dict(color=AMARILLO, width=1.3)), 1, 1)
    fig.add_trace(go.Scatter(x=res.trend.index, y=res.trend, line=dict(color=AZUL, width=2)), 2, 1)
    fig.add_trace(go.Scatter(x=res.seasonal.index, y=res.seasonal, line=dict(color=VERDE, width=1.5)), 3, 1)
    fig.add_trace(go.Scatter(x=res.resid.index, y=res.resid, mode="markers",
                             marker=dict(color=MORADO, size=4)), 4, 1)
    fig.add_hline(y=0 if modelo == "additive" else 1, line_dash="dash", line_color=ROJO, row=4, col=1)
    fig.update_layout(showlegend=False)
    return estilo(fig, f"Descomposición ({modelo}) - Viajes por hora", 720)


def prueba_estacionariedad(datos):
    adf = adfuller(datos.dropna())
    kp = kpss(datos.dropna(), regression="c", nlags="auto")
    return {"adf_stat": adf[0], "adf_p": adf[1], "adf_ok": adf[1] < 0.05,
            "kpss_stat": kp[0], "kpss_p": kp[1], "kpss_ok": kp[1] >= 0.05}


def barras_acf(valores, banda, titulo, alto=330, lag_inicio=0):
    """Barras de ACF/PACF: las que salen de la banda azul son relaciones importantes."""
    lags = np.arange(lag_inicio, len(valores))
    vals = valores[lag_inicio:]
    colores = [AMARILLO if abs(v) > banda else "#4B5B7C" for v in vals]
    fig = go.Figure(go.Bar(x=lags, y=vals, marker_color=colores, width=0.35))
    fig.add_hrect(y0=-banda, y1=banda, fillcolor="rgba(56,189,248,0.18)", line_width=0)
    fig.update_layout(hovermode="x", xaxis_title="Rezago (horas)", yaxis_title="Correlación")
    return estilo(fig, titulo, alto)


def pestana_descomposicion(serie):
    seccion("📈 Descomposición, estacionariedad y residuos",
            "Separa la serie en tendencia + estacionalidad + residuo y comprueba si es estable en el tiempo.")
    c1, c2, c3 = st.columns([1, 1, 2])
    modelo = c1.selectbox("Modelo de descomposición", ["additive", "multiplicative"],
                          help="El multiplicativo no funciona si hay horas con 0 viajes.")
    periodo = c2.selectbox("Periodo estacional (horas)", [24, 12, 48, 168], index=0,
                           help="24 = el patrón se repite cada día.")
    sub1, sub2, sub3 = st.tabs(["1 · Descomposición", "2 · Estacionariedad (ADF y KPSS)", "3 · Residuos"])

    try:
        res = seasonal_decompose(serie, model=modelo, period=periodo)
    except ValueError as e:
        st.error("El modelo multiplicativo no admite horas con 0 viajes. Use el modelo aditivo.")
        st.caption(str(e))
        return

    with sub1:
        mostrar(figura_descomposicion(res, modelo))
        nota("<b>Observado:</b> los datos reales. <b>Tendencia:</b> hacia dónde va la demanda en general. "
             "<b>Estacionalidad:</b> el patrón que se repite cada día (pocos viajes de madrugada, muchos en la tarde). "
             "<b>Residuo:</b> lo que no explican las otras dos partes; si son puntos al azar alrededor de 0, es buena señal.")
        rango = res.trend.dropna()
        nota(f"La tendencia se mueve entre <b>{rango.min():.1f}</b> y <b>{rango.max():.1f}</b> viajes por hora, "
             "sin una subida o bajada sostenida en el mes. Con datos de un solo mes no es posible medir "
             "estacionalidad mensual ni anual.", "ok")

    with sub2:
        opcion = st.radio("¿Sobre qué serie se aplican las pruebas?",
                          ["Serie original", "Diferenciada (lag 1)", "Diferenciada estacional (lag 24)"],
                          horizontal=True)
        datos = serie
        if opcion.startswith("Diferenciada (lag 1"):
            datos = serie.diff(1).dropna()
        elif opcion.startswith("Diferenciada estacional"):
            datos = serie.diff(24).dropna()
        r = prueba_estacionariedad(datos)
        c1, c2 = st.columns(2)
        c1.markdown(kpi("Prueba ADF", f"p = {r['adf_p']:.4f}",
                        ("✅ ESTACIONARIA" if r["adf_ok"] else "❌ NO estacionaria") +
                        f" · estadístico {r['adf_stat']:.3f}"), unsafe_allow_html=True)
        c2.markdown(kpi("Prueba KPSS", f"p = {r['kpss_p']:.4f}",
                        ("✅ ESTACIONARIA" if r["kpss_ok"] else "❌ NO estacionaria") +
                        f" · estadístico {r['kpss_stat']:.3f}"), unsafe_allow_html=True)
        st.write("")
        fig = go.Figure(go.Scatter(x=datos.index, y=datos.values, line=dict(color=AZUL, width=1.3)))
        mostrar(estilo(fig, f"Serie analizada: {opcion.lower()}", 320))
        if r["adf_ok"] and r["kpss_ok"]:
            nota("Las dos pruebas <b>coinciden</b>: la serie es estacionaria, su nivel promedio no se mueve en el tiempo. "
                 "Ojo: eso no significa que no haya patrón; el ciclo diario sigue existiendo.", "ok")
        else:
            nota("Las pruebas indican que la serie <b>no es estacionaria</b>. Pruebe una diferenciación (opciones de arriba).", "alerta")
        nota("<b>Cómo leer las pruebas (se leen al revés):</b> en la <b>ADF</b>, un p-valor menor a 0.05 significa estacionaria. "
             "En la <b>KPSS</b>, un p-valor mayor o igual a 0.05 significa estacionaria. Se usan las dos para estar más seguros.")

    with sub3:
        resid = res.resid.dropna()
        lb = float(acorr_ljungbox(resid, lags=[periodo], return_df=True)["lb_pvalue"].iloc[0])
        fila_kpis([("Promedio", f"{resid.mean():.4f}", "ideal: cerca de 0"),
                   ("Desviación estándar", f"{resid.std():.2f}", "viajes por hora"),
                   ("Ljung-Box p", f"{lb:.4f}", "ruido blanco" if lb > 0.05 else "queda patrón")])
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=resid.index, y=resid, mode="lines", line=dict(color=MORADO, width=1.2)))
            fig.add_hline(y=0, line_dash="dash", line_color=ROJO)
            mostrar(estilo(fig, "Residuos en el tiempo", 330))
        with c2:
            fig = go.Figure(go.Histogram(x=resid, nbinsx=30, marker_color=AMARILLO))
            fig.update_layout(bargap=0.05)
            mostrar(estilo(fig, "Distribución de los residuos", 330))
        a = acf(resid, nlags=48, fft=True)
        mostrar(barras_acf(a, 1.96 / np.sqrt(len(resid)), "ACF de los residuos"))
        if lb > 0.05:
            nota("Los residuos parecen <b>ruido puro</b>: la descomposición explicó bien la serie.", "ok")
        else:
            nota("La descomposición explica bien el ciclo diario, pero <b>queda un patrón pequeño</b> sin explicar "
                 "(Ljung-Box con p casi 0). Una posible causa es que el comportamiento cambia entre días de semana "
                 "y fines de semana. Por eso en el modelado se usan modelos con estacionalidad semanal "
                 "(Prophet por tipo de día).", "alerta")


# ------------------------------------------------------------- ACF / PACF ---
def pestana_acf(serie):
    seccion("🔁 Autocorrelación (ACF y PACF)",
            "¿Cuánto se parece cada hora a las horas anteriores? Sirve para elegir y justificar los modelos.")
    lags = st.slider("Cantidad de rezagos (horas hacia atrás)", 24, 96, 48, step=12)
    banda = 1.96 / np.sqrt(len(serie))
    a = acf(serie, nlags=lags, fft=True)
    p = pacf(serie, nlags=lags, method="ywm")
    fila_kpis([("ACF rezago 1", f"{a[1]:.2f}", "una hora se parece a la anterior"),
               ("ACF rezago 24", f"{a[24]:.2f}", "se parece al mismo horario de ayer"),
               ("PACF rezago 1", f"{p[1]:.2f}", "relación directa con la hora anterior"),
               ("PACF rezago 24", f"{p[24]:.2f}", "ciclo diario")])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        mostrar(barras_acf(a, banda, "ACF (autocorrelación)", lag_inicio=1))
    with c2:
        mostrar(barras_acf(p, banda, "PACF (autocorrelación parcial)", lag_inicio=1))
    nota("<b>Cómo leerlo:</b> cada barra indica cuánto se parece la serie a sí misma hace <i>k</i> horas. "
         "Las barras <b style='color:#F5B700'>amarillas</b> salen de la franja azul: son relaciones reales, no casualidad. "
         "Los repuntes cada 24 horas confirman el <b>patrón diario</b>, y por eso tiene sentido usar modelos "
         "con estacionalidad de 24 horas.")


# ------------------------------------------------------------------ MODELOS -
def ejecutar_modelos(serie, frac, nombres):
    """Entrena todos los modelos elegidos (con barra de progreso) y guarda el resultado."""
    n = int(len(serie) * frac)
    train, test = serie.iloc[:n], serie.iloc[n:]
    preds, extras = {}, {}
    barra = st.progress(0.0, text="Preparando…")
    for i, nombre in enumerate(nombres):
        barra.progress(i / len(nombres), text=f"Entrenando {nombre}…")
        preds[nombre], extras[nombre] = pronosticar(nombre, train, len(test))
    barra.progress(1.0, text="Listo ✅")
    st.session_state["res"] = {"clave": (len(serie), frac), "train": train, "test": test,
                               "preds": preds, "extras": extras}


def resultados_actuales(serie, frac):
    res = st.session_state.get("res")
    if res and res["clave"] == (len(serie), frac):
        return res
    return None


def pestana_modelos(serie, frac):
    seccion("🤖 Modelos de pronóstico",
            "Se entrena con el pasado y se evalúa con las últimas horas (nunca se mezclan al azar).")
    disponibles = [m for m in MODELOS if modelo_disponible(m)]
    faltan = [m for m in MODELOS if m not in disponibles]
    if faltan:
        st.warning(f"No se pudo importar: {', '.join(faltan)}. Instálelo con "
                   "`pip install prophet lightgbm` y reinicie el dashboard.")
    elegidos = st.multiselect("Modelos a ejecutar", disponibles, default=disponibles)
    n = int(len(serie) * frac)
    st.caption(f"División temporal {frac:.0%} / {1 - frac:.0%}: entrenamiento = {n} h, prueba = {len(serie) - n} h "
               f"(la prueba empieza el {serie.index[n]:%d-%m-%Y %H:%M}).")
    if st.button("▶ Ejecutar modelos", type="primary", disabled=not elegidos):
        ejecutar_modelos(serie, frac, elegidos)
    res = resultados_actuales(serie, frac)
    if res is None:
        nota("Presione <b>▶ Ejecutar modelos</b> para entrenarlos en vivo. Tarda unos segundos la primera vez.")
        return
    train, test, preds, extras = res["train"], res["test"], res["preds"], res["extras"]
    comp = tabla_comparativa(test, preds)

    m1, m2 = st.tabs(["Comparación", "Residuos y detalle"])
    with m1:
        mejor = comp.index[0]
        fila_kpis([("Mejor modelo", mejor, "menor RMSE en la prueba"),
                   ("MAE del mejor", f"{comp.loc[mejor, 'MAE']:.2f}", "viajes por hora de error promedio"),
                   ("RMSE del mejor", f"{comp.loc[mejor, 'RMSE']:.2f}", "castiga más los errores grandes"),
                   ("Mejora vs Baseline", f"{comp.loc[mejor].get('Mejora_RMSE_vs_Baseline_%', 0):.0f}%",
                    "reducción del RMSE")])
        st.write("")
        c1, c2 = st.columns([3, 2])
        with c1:
            ver = st.multiselect("Modelos a dibujar", list(preds), default=list(preds)[-2:] if len(preds) > 1 else list(preds))
            fig = go.Figure()
            hist = pd.concat([train.iloc[-96:], test])
            fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Real", line=dict(color="#FFFFFF", width=2)))
            for nombre in ver:
                fig.add_trace(go.Scatter(x=preds[nombre].index, y=preds[nombre].values, name=nombre,
                                         line=dict(color=COLOR_MODELO[nombre], width=2.2,
                                                   dash="dot" if nombre == "Baseline" else "solid")))
            fig.add_shape(type="line", x0=test.index[0], x1=test.index[0], y0=0, y1=1, yref="paper",
                          line=dict(color=GRIS, dash="dash"))
            fig.add_annotation(x=test.index[0], y=1, yref="paper", text="inicio de la prueba",
                               showarrow=False, font=dict(color=GRIS), xanchor="left")
            mostrar(estilo(fig, "Real vs. pronóstico en el conjunto de prueba", 420))
        with c2:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=comp.index, y=comp["MAE"], name="MAE",
                                 marker_color=[COLOR_MODELO[i] for i in comp.index]))
            fig.update_layout(hovermode="closest")
            mostrar(estilo(fig, "Error promedio (MAE): menor es mejor", 420))
        tabla(comp.style.format("{:.2f}").background_gradient(subset=["RMSE"], cmap="YlOrBr_r"))
        nota("<b>MAE:</b> error promedio en viajes por hora, fácil de interpretar. <b>RMSE:</b> castiga más los errores grandes. "
             "<b>WAPE:</b> error total como porcentaje de los viajes reales. En todos, <b>menor es mejor</b>. "
             "No se usa MAPE porque hay horas con 0 viajes y el porcentaje no estaría definido.")
        with st.expander("🧪 Validación cruzada temporal (4 folds de 72 horas, solo con el entrenamiento)"):
            st.caption("Se entrena con el pasado y se valida en las 72 h siguientes, cuatro veces seguidas. "
                       "Confirma que el ranking no es casualidad de un solo corte. Tarda un poco.")
            if st.button("Ejecutar validación cruzada"):
                with st.spinner("Entrenando los modelos en cada fold…"):
                    cv = validacion_cruzada(train, tuple(preds))
                resumen = cv.groupby("modelo")[["MAE", "RMSE"]].agg(["mean", "std"]).round(2)
                tabla(resumen)
                medias = cv.groupby("modelo")["MAE"].mean().sort_values()
                fig = go.Figure(go.Bar(x=medias.index, y=medias.values,
                                       marker_color=[COLOR_MODELO[i] for i in medias.index]))
                mostrar(estilo(fig, "MAE promedio de los 4 folds", 320))

    with m2:
        resumen = resumen_residuos(test, preds)
        st.markdown("**Residuo = viajes reales − predicción.** Un buen modelo deja residuos cerca de 0 y sin patrón.")
        tabla(resumen.style.format({"Media": "{:.2f}", "Desv_est": "{:.2f}", "Sesgo_%": "{:.1f}",
                                    "Ljung_Box_p": "{:.4f}"}))
        elegido = st.selectbox("Ver residuos de", list(preds), index=list(preds).index(comp.index[0]))
        r = test - preds[elegido]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=r.index, y=r.values, line=dict(color=COLOR_MODELO[elegido], width=1.5)))
            fig.add_hline(y=0, line_dash="dash", line_color=ROJO)
            mostrar(estilo(fig, f"Residuos de {elegido}", 320))
        with c2:
            fig = go.Figure(go.Histogram(x=r.values, nbinsx=25, marker_color=COLOR_MODELO[elegido]))
            fig.update_layout(bargap=0.05)
            mostrar(estilo(fig, "Distribución de los residuos", 320))
        if "Rezagos (LightGBM)" in extras and "importancias" in extras["Rezagos (LightGBM)"]:
            imp = extras["Rezagos (LightGBM)"]["importancias"].sort_values()
            fig = go.Figure(go.Bar(x=imp.values * 100, y=imp.index, orientation="h", marker_color=VERDE))
            fig.update_layout(hovermode="closest", xaxis_title="Importancia (%)")
            mostrar(estilo(fig, "¿En qué se fija el modelo con rezagos (LightGBM)?", 300))
            nota("El modelo se apoya sobre todo en la <b>hora del día</b> y en lo ocurrido hace pocas horas y hace 24 horas, "
                 "lo que coincide con el patrón diario que mostró la ACF.")
        nota("<b>Ljung-Box con p > 0.05</b> significa que los residuos son ruido blanco (el modelo ya capturó el patrón). "
             "Si el p-valor es casi 0, todavía queda un patrón sin aprovechar.")


# --------------------------------------------------------------- ESCENARIOS -
def pestana_escenarios(serie, frac):
    seccion("🔮 Escenarios futuros",
            "Se reentrena el modelo con toda la serie y se proyectan los próximos días (base, pesimista y optimista).")
    res = resultados_actuales(serie, frac)
    if res is None:
        nota("Primero ejecute los modelos en la pestaña <b>🤖 Modelos</b>.", "alerta")
        return
    comp = tabla_comparativa(res["test"], res["preds"])
    c1, c2 = st.columns([2, 1])
    modelo = c1.selectbox("Modelo para proyectar", list(comp.index), index=0,
                          help="Por defecto, el mejor modelo (menor RMSE).")
    dias = c2.slider("Días a proyectar", 1, 7, 7)
    horas = dias * 24
    with st.spinner(f"Reentrenando {modelo} con toda la serie…"):
        base, _ = pronosticar(modelo, serie, horas)
    err = res["test"].values - res["preds"][modelo].values
    p10, p90 = np.percentile(err, [10, 90])
    pes = (base + p10).clip(lower=0)
    opt = (base + p90).clip(lower=0)

    fig = go.Figure()
    hist = serie.iloc[-168:]
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Histórico (última semana)",
                             line=dict(color="#FFFFFF", width=1.8)))
    fig.add_trace(go.Scatter(x=opt.index, y=opt.values, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=pes.index, y=pes.values, fill="tonexty", fillcolor="rgba(245,183,0,0.18)",
                             line=dict(width=0), name="Rango pesimista–optimista"))
    fig.add_trace(go.Scatter(x=pes.index, y=pes.values, name="Pesimista", line=dict(color=ROJO, width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=opt.index, y=opt.values, name="Optimista", line=dict(color=VERDE, width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=base.index, y=base.values, name="Base (pronóstico)", line=dict(color=AMARILLO, width=2.8)))
    mostrar(estilo(fig, f"Pronóstico a {dias} día(s) con {modelo}", 450))
    nota(f"<b>Escenario base</b> = pronóstico del modelo. <b>Pesimista y optimista</b> = pronóstico + el percentil 10 "
         f"({p10:+.1f}) y el percentil 90 ({p90:+.1f}) de los errores observados en la prueba (rango del 80%). "
         "Los totales diarios pesimista/optimista suman las bandas de cada hora, por lo que son un rango amplio y conservador.")

    resumen = pd.DataFrame({"pesimista": pes, "base": base, "optimista": opt})
    diario = resumen.resample("D").sum().round(0).astype(int)
    diario.insert(0, "dia", [DIAS[d.dayofweek] for d in diario.index])
    diario["hora_pico"] = [f"{base[base.index.date == d.date()].idxmax().hour:02d}:00" for d in diario.index]
    diario.index = diario.index.strftime("%Y-%m-%d")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Resumen diario (viajes por día)**")
        tabla(diario)
    with c2:
        por_hora = base.groupby(base.index.hour).mean()
        top = set(por_hora.nlargest(3).index)
        fig = go.Figure(go.Bar(x=por_hora.index, y=por_hora.values.round(1),
                               marker_color=[AMARILLO if h in top else "#3B4A6B" for h in por_hora.index]))
        mostrar(estilo(fig, "Demanda esperada por hora del día (promedio)", 340))
    picos = ", ".join(f"{h:02d}:00 ({por_hora[h]:.1f})" for h in por_hora.nlargest(3).index)
    valles = ", ".join(f"{h:02d}:00" for h in por_hora.nsmallest(3).index)
    nota(f"<b>Hallazgos para el negocio:</b> las horas de mayor demanda esperada son {picos} viajes por hora; "
         f"las de menor demanda, {valles}. <b>Recomendación:</b> reforzar la disponibilidad de taxis en las horas pico "
         "y reducirla en la madrugada.", "ok")

    st.markdown("---")
    seccion("🕒 Consulta rápida", "Elija una fecha y una hora y vea la demanda esperada.")
    c1, c2 = st.columns(2)
    fecha = c1.date_input("Fecha", value=base.index[0].date(), min_value=base.index[0].date(),
                          max_value=base.index[-1].date())
    hora = c2.slider("Hora del día", 0, 23, 18)
    momento = pd.Timestamp(fecha) + pd.Timedelta(hours=hora)
    if momento in base.index:
        v = base[momento]
        q1, q2 = serie.quantile([0.33, 0.66])
        nivel = "BAJA" if v <= q1 else ("MEDIA" if v <= q2 else "ALTA")
        fila_kpis([("Momento", f"{momento:%a %d %b · %H:00}", ""),
                   ("Pronóstico base", f"{v:.1f}", "viajes en esa hora"),
                   ("Rango (80%)", f"{pes[momento]:.1f} – {opt[momento]:.1f}", "pesimista – optimista"),
                   ("Demanda", nivel, "comparada con todo el mes")])
    else:
        nota("Ese momento está fuera del horizonte proyectado. Aumente los días a proyectar.", "alerta")


# ------------------------------------------------------------- CONCLUSIONES -
def pestana_conclusiones(serie, frac):
    seccion("💡 Hallazgos y conclusiones")
    res = resultados_actuales(serie, frac)
    comp = tabla_comparativa(res["test"], res["preds"]) if res else None
    if comp is not None:
        mejor = comp.index[0]
        base_mae = comp.loc["Baseline", "MAE"] if "Baseline" in comp.index else None
        extra = f" (MAE {comp.loc[mejor, 'MAE']:.2f}" + (
            f", {(1 - comp.loc[mejor, 'MAE'] / base_mae) * 100:.0f}% menos error que el Baseline)" if base_mae else ")")
        resultado_modelo = f"El mejor modelo en la prueba fue <b>{mejor}</b>{extra}."
    else:
        resultado_modelo = "Ejecute los modelos en la pestaña 🤖 para ver aquí el mejor resultado."
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class="card"><h4>📌 Sobre los datos y la serie</h4>
        <ul>
        <li>La demanda tiene un <b>ciclo diario muy marcado</b>: mínimo de madrugada y máximo en la tarde-noche.</li>
        <li>No hay tendencia sostenida durante el mes analizado.</li>
        <li>La serie es <b>estacionaria</b> según ADF y KPSS.</li>
        <li>La ACF y la PACF confirman la estacionalidad de 24 horas.</li>
        <li>La descomposición diaria deja un patrón pequeño en los residuos, probablemente por la diferencia entre días de semana y fines de semana.</li>
        </ul></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="card"><h4>🤖 Sobre los modelos</h4>
        <ul>
        <li>{resultado_modelo}</li>
        <li>Los modelos que aprovechan la estacionalidad (Holt-Winters, Prophet, LightGBM) superan claramente al Baseline.</li>
        <li>Prophet y el modelo con rezagos dejan residuos sin patrón; los más simples todavía dejan estructura sin explicar.</li>
        <li>Ningún modelo anticipa bien los picos extremos de una sola hora.</li>
        </ul></div>""", unsafe_allow_html=True)
    st.markdown("""<div class="card"><h4>🚕 Recomendaciones de negocio</h4>
    <ul>
    <li>Reforzar la flota entre las <b>17:00 y las 20:00</b>, que es cuando se concentra la demanda.</li>
    <li>Reducir la disponibilidad de <b>03:00 a 05:00</b>, cuando hay muy pocos viajes.</li>
    <li>Usar los escenarios (pesimista, base, optimista) para planificar con un rango y no con un solo número.</li>
    </ul></div>""", unsafe_allow_html=True)
    nota("<b>Limitaciones:</b> el archivo cubre un solo mes (marzo de 2019), así que no se puede medir estacionalidad "
         "mensual ni anual, y la prueba tiene solo unas 149 horas. <b>Trabajo futuro:</b> usar varios meses, añadir "
         "variables externas (clima, feriados) y modelar por zona.", "alerta")


# ============================================================================
# 5. PROGRAMA PRINCIPAL
# ============================================================================
def main():
    st.set_page_config(page_title="Taxis NYC · Series de tiempo", page_icon="🚕", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    # ---- barra lateral ----
    with st.sidebar:
        st.markdown("## 🚕 Taxis NYC")
        st.caption("Series de tiempo · Minería de Datos II")
        st.markdown("---")
        st.markdown("**Opciones globales**")
        excluir = st.toggle("Excluir el 28-feb (hora incompleta)", value=False,
                            help="Activado: la serie empieza el 1-mar (744 h). Desactivado: 745 h, igual que en los notebooks de modelado.")
        frac = st.slider("% de datos para entrenar", 60, 90, 80, step=5) / 100
        st.markdown("---")

    # ---- datos ----
    ruta = buscar_csv()
    if ruta is None:
        st.warning(f"No se encontró {NOMBRE_CSV}. Súbalo aquí:")
        archivo = st.file_uploader("Archivo CSV", type="csv")
        if archivo is None:
            st.stop()
        origen = archivo
    else:
        origen = str(ruta)
    df = cargar_viajes(origen)
    serie = construir_serie(df, excluir)
    with st.sidebar:
        st.caption(f"📄 {NOMBRE_CSV}\n\n{len(df):,} viajes · {len(serie)} horas")

    # ---- pestañas ----
    pestanas = st.tabs(["🏠 Portada", "📊 Datos", "🔎 EDA", "📈 Descomposición",
                        "🔁 ACF / PACF", "🤖 Modelos", "🔮 Escenarios", "💡 Conclusiones"])
    with pestanas[0]:
        pestana_portada()
    with pestanas[1]:
        pestana_datos(df, serie)
    with pestanas[2]:
        pestana_eda(df)
    with pestanas[3]:
        pestana_descomposicion(serie)
    with pestanas[4]:
        pestana_acf(serie)
    with pestanas[5]:
        pestana_modelos(serie, frac)
    with pestanas[6]:
        pestana_escenarios(serie, frac)
    with pestanas[7]:
        pestana_conclusiones(serie, frac)


main()
