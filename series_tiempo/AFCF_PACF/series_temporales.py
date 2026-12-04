"""
Módulo series_temporales (Integrante: Johel).
 
Hace seis cosas con la serie de viajes de taxi por hora:
  1. Modelos      -> Prophet y un modelo con rezagos (LightGBM) para pronosticar.
  2. Validación   -> prueba cada modelo en varios tramos del tiempo, siempre hacia adelante.
  3. Comparación  -> tabla con MAE, RMSE y WAPE frente al baseline y Holt-Winters.
  4. Escenarios   -> pronóstico a 7 días: pesimista, base y optimista.
  5. Pipeline     -> encadena todo de principio a fin.
 
 
"""

import functools
import logging
import sys
import warnings
from itertools import product
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.diagnostic import acorr_ljungbox

# Para encontrar ACF_PACF.py, tanto al correr el .py como desde un notebook
try:
    _CARPETA = Path(__file__).resolve().parent
except NameError:
    _CARPETA = Path.cwd()
sys.path.insert(0, str(_CARPETA))

from ACF_PACF import (  # noqa: E402  (clases de Fabian)
    CargadorDatos,
    PreparadorSerie,
    ModeloBase,
    ModeloHoltWinters,
    EvaluadorModelos,
    FRACCION_ENTRENAMIENTO,
    PERIODO_ESTACIONAL,
)

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

HORAS_FUTURO = 24 * 7          # horizonte de los escenarios (7 días)
SEMILLA = 42
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
COLORES = {"Baseline": "#7F7F7F", "Naive estacional": "#B0A8B9", "Holt-Winters": "#1F4E78",
           "Prophet": "#2E8B57", "Rezagos (LightGBM)": "#E67E22"}

# ---------------------------------------------------------------------------
# ESTILO SIMPLE PARA LOS GRÁFICOS (letra grande, pocos elementos, el mejor en verde)
# ---------------------------------------------------------------------------
MODELOS_GRAFICO = ["Baseline", "Holt-Winters", "Prophet", "Rezagos (LightGBM)"]
NOMBRE_CORTO = {"Rezagos (LightGBM)": "Rezagos"}
NOMBRES_VARIABLES = {
    "lag_1h": "Viajes hace 1 hora", "lag_2h": "Viajes hace 2 horas",
    "lag_24h": "Viajes hace 24 h (ayer a esta hora)", "lag_48h": "Viajes hace 48 horas",
    "media_24h": "Promedio de las últimas 24 h", "hora": "Hora del día",
    "dia_semana": "Día de la semana", "fin_de_semana": "Es fin de semana",
}
VERDE, GRIS, ROJO = "#2E8B57", "#B8B8B8", "#C0392B"
ESTILO = {"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "legend.fontsize": 12,
          "axes.spines.top": False, "axes.spines.right": False,
          "axes.grid": True, "grid.alpha": 0.25}


def _grafico_simple(funcion):
    """Dibuja el gráfico con el estilo simple (letra grande, sin bordes)."""
    @functools.wraps(funcion)
    def envoltura(*args, **kwargs):
        with plt.rc_context(ESTILO):
            return funcion(*args, **kwargs)
    return envoltura


def _num(valor, decimales=1):
    """Número con coma decimal, como en el informe."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def _barras_error(ax, errores, titulo):
    """Barras de error de menor a mayor; el mejor modelo en verde."""
    errores = errores.sort_values()
    colores = [VERDE if i == 0 else GRIS for i in range(len(errores))]
    ax.bar([NOMBRE_CORTO.get(n, n) for n in errores.index], errores.values, color=colores)
    for i, v in enumerate(errores.values):
        ax.text(i, v, _num(v, 2), ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.set_ylim(0, errores.max() * 1.2)
    ax.set_ylabel("Error promedio (viajes por hora)")
    ax.set_title(titulo)
    ax.grid(axis="x", visible=False)


def _mostrar(figura, archivo=None):
    """Guarda el gráfico (si se pide) y lo muestra."""
    figura.tight_layout()
    if archivo:
        Path(archivo).parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(archivo, dpi=150, bbox_inches="tight")
    plt.show()


def _horas_futuras(ultima_fecha, cantidad):
    """Las próximas `cantidad` horas después de `ultima_fecha`."""
    return pd.date_range(ultima_fecha + pd.Timedelta(hours=1), periods=cantidad, freq="h")


# ===========================================================================
# MODELOS
# ===========================================================================
class ModeloNaiveEstacional:
    """Referencia estacional: predice cada hora con el valor de la misma hora de ayer."""

    def __init__(self):
        self.ultimo_dia = None
        self.ultima_fecha = None

    def ajustar(self, serie):
        self.ultimo_dia = serie.iloc[-PERIODO_ESTACIONAL:].to_numpy()
        self.ultima_fecha = serie.index[-1]

    def predecir(self, cantidad):
        valores = np.resize(self.ultimo_dia, cantidad)
        return pd.Series(valores, index=_horas_futuras(self.ultima_fecha, cantidad))


class ModeloProphet:
    """Prophet con estacionalidad diaria y semanal.

    por_tipo_dia=True aprende un patrón horario para días de semana y otro para
    fines de semana (el patrón de un sábado no se parece al de un lunes).
    """

    def __init__(self, changepoint_prior_scale=0.05, orden_diario=6,
                 orden_semanal=3, por_tipo_dia=True):
        self.changepoint_prior_scale = changepoint_prior_scale
        self.orden_diario = orden_diario
        self.orden_semanal = orden_semanal
        self.por_tipo_dia = por_tipo_dia
        self.modelo = None
        self.ultima_fecha = None

    @staticmethod
    def _marcar_tipo_dia(df):
        df["finde"] = df["ds"].dt.dayofweek >= 5
        df["semana"] = ~df["finde"]
        return df

    def ajustar(self, serie):
        df = pd.DataFrame({"ds": serie.index, "y": serie.to_numpy(dtype=float)})
        self.modelo = Prophet(
            daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False,
            changepoint_prior_scale=self.changepoint_prior_scale,
        )
        if self.por_tipo_dia:
            df = self._marcar_tipo_dia(df)
            self.modelo.add_seasonality("diaria_semana", period=1, fourier_order=self.orden_diario,
                                        condition_name="semana")
            self.modelo.add_seasonality("diaria_finde", period=1, fourier_order=self.orden_diario,
                                        condition_name="finde")
        else:
            self.modelo.add_seasonality("diaria", period=1, fourier_order=self.orden_diario)
        self.modelo.add_seasonality("semanal", period=7, fourier_order=self.orden_semanal)
        self.modelo.fit(df)
        self.ultima_fecha = serie.index[-1]

    def _predecir_fechas(self, fechas):
        futuro = pd.DataFrame({"ds": fechas})
        if self.por_tipo_dia:
            futuro = self._marcar_tipo_dia(futuro)
        return self.modelo.predict(futuro)

    def predecir(self, cantidad, con_intervalo=False):
        fechas = _horas_futuras(self.ultima_fecha, cantidad)
        pron = self._predecir_fechas(fechas)
        yhat = pd.Series(pron["yhat"].clip(lower=0).to_numpy(), index=fechas)
        if not con_intervalo:
            return yhat
        return yhat, pron["yhat_lower"].clip(lower=0).to_numpy(), pron["yhat_upper"].to_numpy()

    def patron_diario(self):
        """Efecto de cada hora del día aprendido por el modelo (semana vs. fin de semana)."""
        lunes = pd.date_range("2019-03-04", periods=24 * 7, freq="h")   # una semana completa
        pron = self._predecir_fechas(lunes)
        pron["hora"] = pron["ds"].dt.hour
        pron["finde"] = pron["ds"].dt.dayofweek >= 5
        if self.por_tipo_dia:
            pron["efecto"] = pron["diaria_semana"] + pron["diaria_finde"]
        else:
            pron["efecto"] = pron["diaria"]
        tabla = pron.groupby(["finde", "hora"])["efecto"].mean().unstack(0)
        tabla.columns = ["Día de semana", "Fin de semana"]
        return tabla


class ModeloRezagos:
    """LightGBM con rezagos de la serie como variables.

    Variables: viajes de hace 1, 2, 24 y 48 horas, promedio de las últimas 24 horas,
    hora, día de la semana y fin de semana. Para pronosticar varias horas adelante usa
    sus propias predicciones como rezagos (pronóstico recursivo).
    """

    NOMBRES = ["lag_1h", "lag_2h", "lag_24h", "lag_48h", "media_24h",
               "hora", "dia_semana", "fin_de_semana"]
    LAGS = (1, 2, 24, 48)

    def __init__(self, n_estimators=300, num_leaves=8, learning_rate=0.03):
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.modelo = None
        self.historial = None
        self.ultima_fecha = None

    def _variables(self, historial, fecha):
        rezagos = [historial[-lag] for lag in self.LAGS]
        return rezagos + [float(np.mean(historial[-24:])), fecha.hour,
                          fecha.dayofweek, int(fecha.dayofweek >= 5)]

    def ajustar(self, serie):
        y = serie.to_numpy(dtype=float)
        inicio = max(self.LAGS)
        X = [self._variables(y[:i], serie.index[i]) for i in range(inicio, len(y))]
        self.modelo = lgb.LGBMRegressor(
            n_estimators=self.n_estimators, num_leaves=self.num_leaves,
            learning_rate=self.learning_rate, min_child_samples=10,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=SEMILLA, verbose=-1,
        ).fit(np.array(X), y[inicio:])
        self.historial = list(y)
        self.ultima_fecha = serie.index[-1]

    def predecir(self, cantidad):
        historial = list(self.historial)
        fechas = _horas_futuras(self.ultima_fecha, cantidad)
        predicciones = []
        for fecha in fechas:
            valor = max(float(self.modelo.predict(np.array([self._variables(historial, fecha)]))[0]), 0.0)
            predicciones.append(valor)
            historial.append(valor)          # la predicción pasa a ser el siguiente rezago
        return pd.Series(predicciones, index=fechas)

    def importancia(self):
        """Importancia de cada variable (porcentaje de la ganancia total)."""
        ganancia = self.modelo.booster_.feature_importance(importance_type="gain")
        return pd.Series(ganancia / ganancia.sum() * 100, index=self.NOMBRES).sort_values()


# ===========================================================================
# VALIDACIÓN TEMPORAL
# ===========================================================================
class ValidacionTemporal:
    """Validación cronológica (rolling origin): siempre se entrena con el pasado
    y se valida con las horas siguientes. Nunca se mezclan fechas."""

    def __init__(self, n_folds=4, horas_validacion=72):
        self.n_folds = n_folds
        self.horas_validacion = horas_validacion

    def _divisor(self):
        return TimeSeriesSplit(n_splits=self.n_folds, test_size=self.horas_validacion)

    def folds(self, serie):
        return list(self._divisor().split(serie))

    def evaluar(self, fabrica, serie):
        """MAE y RMSE de un modelo en cada fold. `fabrica` crea un modelo nuevo."""
        filas = []
        for k, (ent, val) in enumerate(self.folds(serie), start=1):
            modelo = fabrica()
            modelo.ajustar(serie.iloc[ent])
            pred = np.asarray(modelo.predecir(len(val)), dtype=float)
            error = serie.iloc[val].to_numpy() - pred
            filas.append({"fold": k, "MAE": np.abs(error).mean(),
                          "RMSE": np.sqrt((error ** 2).mean())})
        return pd.DataFrame(filas)

    def comparar(self, fabricas, serie):
        """Evalúa varios modelos con los mismos folds. Devuelve tabla fold x modelo."""
        partes = []
        for nombre, fabrica in fabricas.items():
            res = self.evaluar(fabrica, serie)
            res["modelo"] = nombre
            partes.append(res)
        return pd.concat(partes, ignore_index=True)

    def buscar_hiperparametros(self, clase, rejilla, serie):
        """Prueba todas las combinaciones de `rejilla` y elige la de menor RMSE medio."""
        claves = list(rejilla)
        filas = []
        for valores in product(*rejilla.values()):
            params = dict(zip(claves, valores))
            res = self.evaluar(lambda p=params: clase(**p), serie)
            filas.append({**params, "RMSE_medio": res["RMSE"].mean(), "MAE_medio": res["MAE"].mean()})
        tabla = pd.DataFrame(filas).sort_values("RMSE_medio").reset_index(drop=True)
        mejores = {k: tabla.loc[0, k] for k in claves}
        for k, v in mejores.items():                      # tipos nativos de Python
            mejores[k] = v.item() if hasattr(v, "item") else v
        return mejores, tabla

    @_grafico_simple
    def graficar(self, serie, resultados, archivo=None):
        """Error promedio de cada modelo en la validación temporal (el mejor en verde)."""
        mae = resultados[resultados["modelo"].isin(MODELOS_GRAFICO)].groupby("modelo")["MAE"].mean()
        fig, ax = plt.subplots(figsize=(9, 6))
        _barras_error(ax, mae, "¿Qué modelo se equivoca menos?\n(validación temporal)")
        _mostrar(fig, archivo)


# ===========================================================================
# COMPARACIÓN
# ===========================================================================
class ComparadorModelos:
    """Entrena todos los modelos con el mismo conjunto de entrenamiento y los
    compara en el mismo conjunto de prueba (el corte 80/20 del equipo)."""

    def __init__(self):
        self.evaluador = EvaluadorModelos()      # clase de Fabian (MAE y RMSE)
        self.predicciones = {}
        self.modelos = {}
        self.tabla = None

    def evaluar(self, modelos, entrenamiento, prueba):
        for nombre, modelo in modelos.items():
            modelo.ajustar(entrenamiento)
            pred = pd.Series(np.asarray(modelo.predecir(len(prueba)), dtype=float), index=prueba.index)
            self.modelos[nombre] = modelo
            self.predicciones[nombre] = pred
            self.evaluador.evaluar(nombre, prueba, pred)
        tabla = pd.DataFrame(self.evaluador.resultados).T
        # WAPE: error total / viajes totales. Se usa en lugar de MAPE porque hay horas con 0 viajes.
        tabla["WAPE_%"] = [np.abs(prueba - p).sum() / prueba.sum() * 100 for p in self.predicciones.values()]
        base = tabla.loc["Baseline", "RMSE"]
        tabla["Mejora_RMSE_vs_Baseline_%"] = (base - tabla["RMSE"]) / base * 100
        self.tabla = tabla.round(2)
        return self.tabla

    def mejor(self):
        return self.tabla["RMSE"].idxmin()

    @_grafico_simple
    def graficar_tabla(self, archivo=None):
        """Un solo gráfico: error promedio de cada modelo en la prueba (el mejor en verde)."""
        mae = self.tabla.loc[[m for m in MODELOS_GRAFICO if m in self.tabla.index], "MAE"]
        fig, ax = plt.subplots(figsize=(9, 6))
        _barras_error(ax, mae, "¿Qué modelo se equivoca menos?\n(conjunto de prueba)")
        mejor = mae.idxmin()
        mejora = (mae["Baseline"] - mae[mejor]) / mae["Baseline"] * 100
        ax.text(0.02, 0.97, f"{NOMBRE_CORTO.get(mejor, mejor)}: {_num(mejora, 0)}% menos error que el baseline",
                transform=ax.transAxes, ha="left", va="top", fontsize=13, color=VERDE, fontweight="bold")
        _mostrar(fig, archivo)

    @_grafico_simple
    def graficar_prophet(self, prueba, archivo=None):
        """Prophet contra lo que realmente pasó en el conjunto de prueba."""
        pred = self.predicciones["Prophet"]
        fig, ax = plt.subplots(figsize=(13, 5.5))
        ax.plot(prueba.index, prueba.values, color="black", lw=2, label="Lo que realmente pasó")
        ax.plot(pred.index, pred.values, color=VERDE, lw=2.5, label="Lo que predijo Prophet")
        ax.set_ylabel("Viajes por hora")
        ax.set_title("Prophet vs. la realidad (149 horas que el modelo no vio)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.legend(loc="upper left")
        _mostrar(fig, archivo)

    @_grafico_simple
    def graficar_rezagos(self, prueba=None, archivo=None):
        """¿En qué variables se fija el modelo con rezagos? (la más importante, en naranja)."""
        imp = self.modelos["Rezagos (LightGBM)"].importancia()
        etiquetas = [NOMBRES_VARIABLES.get(n, n) for n in imp.index]
        colores = [COLORES["Rezagos (LightGBM)"] if i == len(imp) - 1 else GRIS for i in range(len(imp))]
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.barh(etiquetas, imp.values, color=colores)
        for i, v in enumerate(imp.values):
            ax.text(v, i, f" {_num(v, 0)}%", va="center", fontsize=13, fontweight="bold")
        ax.set_xlim(0, imp.max() * 1.15)
        ax.set_xlabel("Importancia (% del total)")
        ax.set_title("¿En qué se fija el modelo con rezagos para predecir?")
        ax.grid(axis="y", visible=False)
        _mostrar(fig, archivo)


# ===========================================================================
# RESIDUOS
# ===========================================================================
class AnalisisResiduos:
    """Residuo = real - predicción. Un buen modelo deja residuos centrados en 0
    y sin patrón (la prueba de Ljung-Box con p > 0.05 indica ruido blanco)."""

    def __init__(self, prueba, predicciones):
        self.prueba = prueba
        self.residuos = {n: prueba - p for n, p in predicciones.items()}

    def resumen(self):
        filas = {}
        for nombre, r in self.residuos.items():
            p_lb = float(acorr_ljungbox(r, lags=[PERIODO_ESTACIONAL], return_df=True)["lb_pvalue"].iloc[0])
            filas[nombre] = {"Media": r.mean(), "Desv_est": r.std(),
                             "Sesgo_%": r.mean() / self.prueba.mean() * 100,
                             "Ljung_Box_p": p_lb,
                             "Conclusión": "ruido blanco" if p_lb > 0.05 else "queda patrón"}
        return pd.DataFrame(filas).T.round({"Media": 2, "Desv_est": 2, "Sesgo_%": 1, "Ljung_Box_p": 4})


# ===========================================================================
# ESCENARIOS FUTUROS
# ===========================================================================
class EscenariosFuturos:
    """Pronóstico de los próximos 7 días con el mejor modelo, reentrenado con toda la serie.

    Escenarios (por hora): base = pronóstico; pesimista y optimista = pronóstico + percentil
    10 y 90 de los errores observados en el conjunto de prueba (banda del 80%).
    """

    def __init__(self, fabrica, residuos_prueba, horas=HORAS_FUTURO):
        self.fabrica = fabrica
        self.residuos = residuos_prueba
        self.horas = horas
        self.por_hora = None

    def generar(self, serie):
        modelo = self.fabrica()
        modelo.ajustar(serie)
        base = np.asarray(modelo.predecir(self.horas), dtype=float)
        p10, p90 = np.percentile(self.residuos, [10, 90])
        fechas = _horas_futuras(serie.index[-1], self.horas)
        self.por_hora = pd.DataFrame({
            "pesimista": np.clip(base + p10, 0, None),
            "base": np.clip(base, 0, None),
            "optimista": np.clip(base + p90, 0, None)}, index=fechas)
        return self.por_hora

    def resumen_diario(self):
        d = self.por_hora
        diario = d.groupby(d.index.date).sum().round(0).astype(int)
        diario.index = pd.to_datetime(diario.index)
        diario.insert(0, "dia", [DIAS[i] for i in diario.index.dayofweek])
        pico = d["base"].groupby(d.index.date).idxmax()
        diario["hora_pico"] = [f"{t.hour:02d}:00" for t in pico]
        return diario

    def horas_pico(self, top=3):
        """Las horas del día con más viajes esperados en promedio (escenario base)."""
        return self.por_hora["base"].groupby(self.por_hora.index.hour).mean().nlargest(top).round(1)

    @_grafico_simple
    def graficar(self, serie, nombre_modelo, archivo=None):
        """Viajes por día de la próxima semana: lo esperado y el rango probable."""
        diario = self.resumen_diario()
        real = serie.resample("D").sum().iloc[-7:]
        fig, ax = plt.subplots(figsize=(13, 5.8))
        ax.plot(real.index, real.values, color="#1F4E78", lw=2.5, marker="o", label="Últimos 7 días (real)")
        ax.fill_between(diario.index, diario["pesimista"], diario["optimista"], color=VERDE, alpha=.2,
                        label="Rango probable (pesimista a optimista)")
        ax.plot(diario.index, diario["base"], color=VERDE, lw=2.5, marker="o", label="Lo esperado (escenario base)")
        ax.axvline(real.index[-1] + pd.Timedelta(hours=12), color="black", ls=":", lw=1.5)
        ax.set_ylim(0, max(diario["optimista"].max(), real.max()) * 1.4)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.set_ylabel("Cantidad de viajes por día")
        ax.set_title(f"¿Cuántos viajes se esperan por día la próxima semana? (modelo: {nombre_modelo})")
        ax.legend(loc="upper left")
        _mostrar(fig, archivo)

    @_grafico_simple
    def graficar_horas_pico(self, archivo=None, top=3):
        """Promedio de viajes esperados por hora del día; las horas pico en verde."""
        por_hora = self.por_hora["base"].groupby(self.por_hora.index.hour).mean()
        picos = list(por_hora.nlargest(top).index)
        colores = [VERDE if h in picos else GRIS for h in por_hora.index]
        fig, ax = plt.subplots(figsize=(14, 5.5))
        ax.bar(por_hora.index, por_hora.values, color=colores)
        for h in picos:
            ax.text(h, por_hora[h], _num(por_hora[h]), ha="center", va="bottom",
                    fontsize=13, fontweight="bold")
        ax.set_xticks(range(24))
        ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=11)
        ax.set_xlabel("Hora del día")
        ax.set_ylabel("Viajes esperados por hora (promedio)")
        ax.set_title("¿A qué hora se esperan más viajes? (las 3 horas pico, en verde)")
        ax.grid(axis="x", visible=False)
        _mostrar(fig, archivo)


# ===========================================================================
# PIPELINE
# ===========================================================================
class PipelineModelado:
    """Encadena: carga -> serie horaria -> validación temporal -> comparación ->
    residuos -> escenarios futuros."""

    REJILLA_PROPHET = {"changepoint_prior_scale": [0.05, 0.5], "por_tipo_dia": [False, True]}
    REJILLA_REZAGOS = {"num_leaves": [4, 8], "n_estimators": [150, 300]}

    def __init__(self, ruta, carpeta_resultados="resultados"):
        self.ruta = ruta
        self.salida = Path(carpeta_resultados)
        self.validacion = ValidacionTemporal()
        self.comparador = ComparadorModelos()
        self.r = {}                                   # guarda los resultados

    def dividir(self, serie):
        """Mismo corte que el resto del equipo: 80% entrenamiento, 20% prueba."""
        corte = int(len(serie) * FRACCION_ENTRENAMIENTO)
        return serie.iloc[:corte], serie.iloc[corte:]

    def ejecutar(self):
        self.salida.mkdir(parents=True, exist_ok=True)
        datos = CargadorDatos().cargar(self.ruta)
        serie = PreparadorSerie().preparar(datos)
        entrenamiento, prueba = self.dividir(serie)
        print(f"Horas: {len(serie)} | entrenamiento: {len(entrenamiento)} | prueba: {len(prueba)}")

        # 1. Hiperparámetros elegidos SOLO con el entrenamiento (la prueba no se toca)
        mej_p, tab_p = self.validacion.buscar_hiperparametros(ModeloProphet, self.REJILLA_PROPHET, entrenamiento)
        mej_r, tab_r = self.validacion.buscar_hiperparametros(ModeloRezagos, self.REJILLA_REZAGOS, entrenamiento)
        print("Mejores parámetros Prophet:", mej_p)
        print("Mejores parámetros Rezagos:", mej_r)

        fabricas = {
            "Baseline": ModeloBase,
            "Naive estacional": ModeloNaiveEstacional,
            "Holt-Winters": ModeloHoltWinters,
            "Prophet": lambda: ModeloProphet(**mej_p),
            "Rezagos (LightGBM)": lambda: ModeloRezagos(**mej_r),
        }

        # 2. Validación temporal sobre el entrenamiento
        cv = self.validacion.comparar(fabricas, entrenamiento)
        resumen_cv = cv.groupby("modelo")[["MAE", "RMSE"]].agg(["mean", "std"]).round(2)
        print("\nValidación temporal (media y desv. de los folds):\n", resumen_cv)
        self.validacion.graficar(entrenamiento, cv, self.salida / "1_validacion_temporal.png")

        # 3. Comparación final en la prueba
        tabla = self.comparador.evaluar({n: f() for n, f in fabricas.items()}, entrenamiento, prueba)
        print("\nTabla comparativa (conjunto de prueba):\n", tabla)
        print("Mejor modelo (menor RMSE):", self.comparador.mejor())
        tabla.to_csv(self.salida / "tabla_comparativa.csv")
        self.comparador.graficar_prophet(prueba, self.salida / "2_prophet.png")
        self.comparador.graficar_rezagos(prueba, self.salida / "3_modelo_rezagos.png")
        self.comparador.graficar_tabla(self.salida / "4_tabla_comparativa.png")

        # 4. Residuos
        residuos = AnalisisResiduos(prueba, self.comparador.predicciones)
        resumen_res = residuos.resumen()
        print("\nResiduos:\n", resumen_res)
        resumen_res.to_csv(self.salida / "residuos_resumen.csv")

        # 5. Escenarios futuros con el mejor modelo (reentrenado con toda la serie)
        ganador = self.comparador.mejor()
        esc = EscenariosFuturos(fabricas[ganador], residuos.residuos[ganador])
        esc.generar(serie)
        diario = esc.resumen_diario()
        print(f"\nEscenarios próximos 7 días ({ganador}):\n", diario)
        print("Horas con más viajes esperados:\n", esc.horas_pico())
        esc.por_hora.round(1).to_csv(self.salida / "escenarios_por_hora.csv")
        diario.to_csv(self.salida / "escenarios_por_dia.csv")
        esc.graficar(serie, ganador, self.salida / "5_escenarios_futuros.png")
        esc.graficar_horas_pico(self.salida / "6_horas_pico.png")

        self.r = {"serie": serie, "entrenamiento": entrenamiento, "prueba": prueba, "cv": cv,
                  "tabla": tabla, "residuos": resumen_res, "escenarios": esc, "ganador": ganador,
                  "params_prophet": mej_p, "params_rezagos": mej_r}
        return self.r
