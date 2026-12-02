"""
Clase SerieTiempo_DER (Integrante 4: Sharon).
 
Hace tres cosas con una serie de tiempo:
  1. Descomposición  -> separa la serie en tendencia, estacionalidad y residuo.
  2. Estacionariedad -> pruebas ADF y KPSS, y diferenciación si hace falta.
  3. Residuos        -> revisa si lo que "sobró" de la descomposición es solo ruido.
 
"""
 
# ---------------------------------------------------------------------------
# IMPORTACIONES
# ---------------------------------------------------------------------------
import warnings                                   # para ocultar avisos molestos
import matplotlib.pyplot as plt                   # para hacer los gráficos
from statsmodels.tsa.seasonal import seasonal_decompose      # descomposición
from statsmodels.tsa.stattools import adfuller, kpss         # pruebas de estacionariedad
from statsmodels.graphics.tsaplots import plot_acf  # gráfico ACF (para los residuos)
from statsmodels.stats.diagnostic import acorr_ljungbox      # prueba para residuos
 
 
class SerieTiempo_DER:
    """Analiza una serie de tiempo: descomposición, estacionariedad y residuos."""
 
    # -----------------------------------------------------------------------
    # CONSTRUCTOR
    # -----------------------------------------------------------------------
    def __init__(self, serie, periodo=24, nombre="Viajes por hora"):
        # Guardamos la serie como números decimales (float) para evitar errores
        self.serie = serie.astype(float)
        # periodo = cuántos datos tarda en repetirse el patrón.
        # Con datos por hora, el patrón se repite cada 24 horas (un día).
        self.periodo = periodo
        # nombre = texto que aparece en los títulos de los gráficos
        self.nombre = nombre
        # Aquí guardaremos el resultado de la descomposición (aún no existe)
        self.resultado = None
        # Aquí guardaremos la serie diferenciada (aún no existe)
        self.serie_diferenciada = None
 
    # -----------------------------------------------------------------------
    # MÉTODO AUXILIAR: guarda el gráfico (si se pide) y lo muestra
    # El guion bajo al inicio indica que es de uso interno de la clase
    # -----------------------------------------------------------------------
    def _mostrar(self, figura, archivo=None):
        figura.tight_layout()                     # acomoda para que nada se tape
        if archivo:                               # si nos dieron un nombre de archivo...
            figura.savefig(archivo, dpi=150, bbox_inches="tight")  # ...guardamos el gráfico como imagen
        plt.show()                                # mostramos el gráfico en pantalla
 
    # -----------------------------------------------------------------------
    # 1. DESCOMPOSICIÓN
    # -----------------------------------------------------------------------
    def decomponer(self, modelo="additive", archivo=None):
        """
        Separa la serie en 3 partes:
          - Tendencia:      hacia dónde va la serie a largo plazo (sube, baja, estable).
          - Estacionalidad: el patrón que se repite (ej. más viajes a las 6 pm cada día).
          - Residuo:        lo que sobra, el "ruido" que no explican las otras dos.
 
        modelo = "additive"       -> serie = tendencia + estacionalidad + residuo
                                     (úsalo cuando la variación es de tamaño parecido siempre)
        modelo = "multiplicative" -> serie = tendencia x estacionalidad x residuo
                                     (NO sirve si la serie tiene ceros, como las horas
                                      de madrugada sin viajes)
        """
        # seasonal_decompose hace todo el cálculo y devuelve un objeto con 4 series
        self.resultado = seasonal_decompose(
            self.serie, model=modelo, period=self.periodo
        )
        # .plot() dibuja 4 gráficos apilados: Observado, Tendencia, Estacional, Residuo
        figura = self.resultado.plot()
        figura.set_size_inches(12, 8)             # tamaño del gráfico (ancho, alto)
        figura.suptitle(f"Descomposición ({modelo}) - {self.nombre}", y=1.02)
        self._mostrar(figura, archivo)
        return self.resultado                     # devolvemos por si se quiere usar después
 
    # -----------------------------------------------------------------------
    # 2A. PRUEBAS DE ESTACIONARIEDAD
    # Una serie es ESTACIONARIA si su promedio y su variación no cambian en el
    # tiempo. Los modelos como ARIMA/SARIMA necesitan esto (o diferenciar).
    # -----------------------------------------------------------------------
    def prueba_adf(self, serie=None):
        """
        Prueba ADF (Dickey-Fuller aumentada).
        Hipótesis nula: la serie NO es estacionaria.
          - p-valor < 0.05  -> SÍ es estacionaria.
          - p-valor >= 0.05 -> NO es estacionaria.
        """
        # Si no nos pasan una serie, usamos la original
        datos = self.serie if serie is None else serie
        # adfuller devuelve varios números; el 0 es el estadístico y el 1 es el p-valor
        # (ocultamos un aviso de versión de la librería que no afecta el resultado)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resultado = adfuller(datos.dropna())
        estadistico, p_valor = resultado[0], resultado[1]
        es_estacionaria = p_valor < 0.05          # True si pasa la prueba
        print("--- Prueba ADF ---")
        print(f"Estadístico: {estadistico:.4f}")
        print(f"p-valor:     {p_valor:.4f}")
        print("Conclusión:  " + ("ESTACIONARIA" if es_estacionaria else "NO estacionaria"))
        return {"estadistico": estadistico, "p_valor": p_valor,
                "estacionaria": es_estacionaria}
 
    def prueba_kpss(self, serie=None):
        """
        Prueba KPSS. Funciona AL REVÉS que la ADF.
        Hipótesis nula: la serie SÍ es estacionaria.
          - p-valor >= 0.05 -> SÍ es estacionaria.
          - p-valor < 0.05  -> NO es estacionaria.
        Se usan las dos pruebas juntas para estar más seguros.
        """
        datos = self.serie if serie is None else serie
        # kpss avisa cuando el p-valor se sale de su tabla; ocultamos ese aviso
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resultado = kpss(datos.dropna(), regression="c", nlags="auto")
        estadistico, p_valor = resultado[0], resultado[1]
        es_estacionaria = p_valor >= 0.05
        print("--- Prueba KPSS ---")
        print(f"Estadístico: {estadistico:.4f}")
        print(f"p-valor:     {p_valor:.4f}")
        print("Conclusión:  " + ("ESTACIONARIA" if es_estacionaria else "NO estacionaria"))
        return {"estadistico": estadistico, "p_valor": p_valor,
                "estacionaria": es_estacionaria}
 
    # -----------------------------------------------------------------------
    # 2B. DIFERENCIACIÓN
    # Si la serie NO es estacionaria, se "diferencia": a cada dato se le resta
    # otro anterior. Así se elimina la tendencia o la estacionalidad.
    # -----------------------------------------------------------------------
    def diferenciar(self, lag=1):
        """
        lag = 1                -> resta el dato de la hora anterior (quita la tendencia)
        lag = self.periodo(24) -> resta el dato de la misma hora del día anterior
                                  (quita la estacionalidad diaria)
        """
        # .diff(lag) hace la resta; .dropna() quita los primeros datos que quedan vacíos
        self.serie_diferenciada = self.serie.diff(lag).dropna()
        return self.serie_diferenciada
 
    # -----------------------------------------------------------------------
    # 3. ANÁLISIS DE RESIDUOS
    # -----------------------------------------------------------------------
    def analizar_residuos(self, archivo=None):
        """
        El residuo es lo que NO explicaron la tendencia ni la estacionalidad.
        Si la descomposición es buena, el residuo debe parecer "ruido":
          - oscilar alrededor de 0 sin patrón,
          - tener forma de campana (distribución normal),
          - no tener barras grandes en la ACF.
        """
        # Necesitamos haber descompuesto antes
        if self.resultado is None:
            raise ValueError("Primero ejecuta decomponer().")
 
        # .resid trae NaN en los bordes de la serie; los quitamos
        residuos = self.resultado.resid.dropna()
 
        # Creamos una figura con 3 gráficos
        figura, ejes = plt.subplots(1, 3, figsize=(16, 4))
 
        # Gráfico 1: residuos en el tiempo. Debe verse como puntos al azar
        # alrededor de la línea roja en 0, sin ondas ni tendencias.
        ejes[0].plot(residuos)
        ejes[0].axhline(0, color="red", linestyle="--")    # línea de referencia en 0
        ejes[0].set_title("Residuos en el tiempo")
 
        # Gráfico 2: histograma. Cuenta cuántos residuos caen en cada rango.
        # Si tiene forma de campana centrada en 0, los errores son normales.
        ejes[1].hist(residuos, bins=30, edgecolor="black")
        ejes[1].set_title("Distribución de residuos")
 
        # Gráfico 3: ACF de los residuos. Idealmente todas las barras
        # quedan dentro de la franja azul (no queda patrón por explicar).
        plot_acf(residuos, lags=48, ax=ejes[2])
        ejes[2].set_title("ACF de residuos")
        self._mostrar(figura, archivo)
 
        # Prueba de Ljung-Box: ¿los residuos son ruido blanco (puro azar)?
        # Hipótesis nula: no hay autocorrelación en los residuos.
        #   p-valor > 0.05 -> parecen ruido (BUENO).
        #   p-valor <= 0.05 -> aún queda patrón sin explicar.
        ljung = acorr_ljungbox(residuos, lags=[self.periodo], return_df=True)
        p_ljung = float(ljung["lb_pvalue"].iloc[0])
 
        # Resumen en números
        print("--- Análisis de residuos ---")
        print(f"Promedio:           {residuos.mean():.4f}  (ideal: cerca de 0)")
        print(f"Desviación estándar:{residuos.std():.4f}")
        print(f"Ljung-Box p-valor:  {p_ljung:.4f}")
        print("Conclusión: " + ("residuos parecen ruido blanco"
                                if p_ljung > 0.05 else "queda patrón en los residuos"))
        return {"media": residuos.mean(), "desviacion": residuos.std(),
                "ljung_box_p": p_ljung}
 
    # -----------------------------------------------------------------------
    # Ejecuta todo el análisis de una vez
    # -----------------------------------------------------------------------
    def run(self):
        """Ejecuta descomposición, estacionariedad y residuos en orden."""
        self.decomponer()
        adf = self.prueba_adf()
        kpss_res = self.prueba_kpss()
        # Si alguna de las dos pruebas dice "no estacionaria", diferenciamos
        # y volvemos a probar para ver si se arregló.
        if not (adf["estacionaria"] and kpss_res["estacionaria"]):
            print("\nLa serie no es estacionaria. Diferenciamos con lag = periodo.")
            diferenciada = self.diferenciar(lag=self.periodo)
            self.prueba_adf(diferenciada)
            self.prueba_kpss(diferenciada)
        self.analizar_residuos()