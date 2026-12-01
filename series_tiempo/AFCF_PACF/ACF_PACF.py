"""Pipeline de series de tiempo: pronóstico de viajes de taxi por hora."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.holtwinters import ExponentialSmoothing

RUTA_CSV = Path(__file__).resolve().parents[2] / "data" / "raw" / "ST_taxis_clean.csv"
PERIODO_ESTACIONAL = 24
FRACCION_ENTRENAMIENTO = 0.8


class CargadorDatos:
    """Lee el CSV y entrega los viajes con la fecha de recogida lista."""

    def cargar(self, ruta):
        """Lee el archivo, convierte 'pickup' a fecha y ordena los viajes."""
        datos = pd.read_csv(ruta)
        datos["pickup"] = pd.to_datetime(datos["pickup"], errors="coerce")
        datos = datos.dropna(subset=["pickup"]).sort_values("pickup")
        return datos


class PreparadorSerie:
    """Convierte los viajes en una serie horaria completa de conteos."""

    def preparar(self, datos):
        """Cuenta viajes por hora y rellena con cero las horas sin viajes."""
        if "pickup" not in datos.columns:
            raise ValueError("El CSV debe contener la columna 'pickup'.")
        serie = datos.set_index("pickup").resample("h").size()
        return serie.asfreq("h", fill_value=0)


class AnalizadorAutocorrelacion:
    """Grafica la autocorrelación simple y parcial de la serie."""

    def graficar_acf(self, serie):
        """Muestra la ACF para identificar los rezagos relacionados."""
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_acf(serie, lags=PERIODO_ESTACIONAL * 2, ax=ax)
        ax.set_title("ACF - Viajes por hora")
        plt.tight_layout()
        plt.show()

    def graficar_pacf(self, serie):
        """Muestra la PACF para identificar los rezagos directos."""
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_pacf(serie, lags=PERIODO_ESTACIONAL * 2, method="ywm", ax=ax)
        ax.set_title("PACF - Viajes por hora")
        plt.tight_layout()
        plt.show()


class ModeloBase:
    """Predice repitiendo el último valor observado (modelo naive)."""

    def __init__(self):
        self.ultimo_valor = None

    def ajustar(self, serie_entrenamiento):
        """Guarda el último valor de la serie de entrenamiento."""
        self.ultimo_valor = serie_entrenamiento.iloc[-1]

    def predecir(self, cantidad):
        """Devuelve tantas predicciones como horas se soliciten."""
        return pd.Series([self.ultimo_valor] * cantidad)


class ModeloHoltWinters:
    """Ajusta suavizamiento exponencial con tendencia y estacionalidad diaria."""

    def __init__(self):
        self.modelo = None

    def ajustar(self, serie_entrenamiento):
        """Entrena el modelo con un periodo estacional de 24 horas."""
        self.modelo = ExponentialSmoothing(
            serie_entrenamiento,
            trend="add",
            seasonal="add",
            seasonal_periods=PERIODO_ESTACIONAL,
        ).fit()

    def predecir(self, cantidad):
        """Genera el pronóstico para las siguientes horas."""
        return self.modelo.forecast(cantidad)


class EvaluadorModelos:
    """Calcula y compara el error de los modelos en el conjunto de prueba."""

    def __init__(self):
        self.resultados = {}

    def evaluar(self, nombre, real, prediccion):
        """Guarda el MAE y el RMSE de un modelo contra los valores reales."""
        error = real.to_numpy() - prediccion.to_numpy()
        self.resultados[nombre] = {
            "MAE": float(abs(error).mean()),
            "RMSE": float(math.sqrt((error ** 2).mean())),
        }

    def mostrar_comparacion(self):
        """Imprime las métricas y señala el modelo con menor RMSE."""
        for nombre, metricas in self.resultados.items():
            print(f"{nombre}: MAE = {metricas['MAE']:.2f}, RMSE = {metricas['RMSE']:.2f}")
        ganador = min(self.resultados, key=lambda nombre: self.resultados[nombre]["RMSE"])
        print(f"Mejor modelo (menor RMSE): {ganador}")


class VisualizadorResultados:
    """Muestra la serie y compara visualmente las predicciones."""

    def graficar(self, serie, entrenamiento, prueba, predicciones):
        """Dibuja la serie completa y los pronósticos sobre el periodo de prueba."""
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(serie.index, serie.values, color="gray", alpha=0.6, label="Serie real")
        ax.axvline(entrenamiento.index[-1], color="black", linestyle="--", label="Inicio prueba")
        ax.plot(prueba.index, predicciones["Baseline"].values, label="Baseline")
        ax.plot(prueba.index, predicciones["Holt-Winters"].values, label="Holt-Winters")
        ax.set_title("Viajes de taxi por hora: real vs. predicción")
        ax.set_xlabel("Fecha")
        ax.set_ylabel("Viajes por hora")
        ax.legend()
        plt.tight_layout()
        plt.show()


class Pipeline:
    """Encadena todas las fases del análisis y el pronóstico."""

    def __init__(self, ruta=RUTA_CSV):
        self.ruta = ruta
        self.cargador = CargadorDatos()
        self.preparador = PreparadorSerie()
        self.analizador = AnalizadorAutocorrelacion()
        self.base = ModeloBase()
        self.holt_winters = ModeloHoltWinters()
        self.evaluador = EvaluadorModelos()
        self.visualizador = VisualizadorResultados()

    def dividir(self, serie):
        """Separa la serie en entrenamiento (80%) y prueba (20%)."""
        corte = int(len(serie) * FRACCION_ENTRENAMIENTO)
        return serie.iloc[:corte], serie.iloc[corte:]

    def ejecutar(self):
        """Ejecuta carga, preparación, ACF/PACF, modelos, evaluación y gráficos."""
        datos = self.cargador.cargar(self.ruta)
        serie = self.preparador.preparar(datos)
        print(f"Horas analizadas: {len(serie)}")

        self.analizador.graficar_acf(serie)
        self.analizador.graficar_pacf(serie)

        entrenamiento, prueba = self.dividir(serie)
        self.base.ajustar(entrenamiento)
        self.holt_winters.ajustar(entrenamiento)
        predicciones = {
            "Baseline": self.base.predecir(len(prueba)),
            "Holt-Winters": self.holt_winters.predecir(len(prueba)),
        }

        for nombre, prediccion in predicciones.items():
            self.evaluador.evaluar(nombre, prueba, prediccion)
        self.evaluador.mostrar_comparacion()
        self.visualizador.graficar(serie, entrenamiento, prueba, predicciones)


if __name__ == "__main__":
    Pipeline().ejecutar()
