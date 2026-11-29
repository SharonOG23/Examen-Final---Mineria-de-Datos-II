import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class EDATaxis:
    """Análisis exploratorio (EDA) del dataset ST_taxis ya limpio (taxis NYC, marzo 2019)."""

    COLUMNAS_NUMERICAS = ["passengers", "distance", "fare", "tip", "tolls", "total"]
    COLUMNAS_CATEGORICAS = ["color", "payment", "pickup_borough", "dropoff_borough"]
    DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

    def __init__(self, ruta, columna_fecha="pickup"):
        self.ruta = ruta
        self.columna_fecha = columna_fecha
        self.df = None
        sns.set_theme(style="whitegrid", palette="viridis")

    # ---------- carga y preparación ----------
    def cargar_datos(self):
        self.df = pd.read_csv(self.ruta, parse_dates=[self.columna_fecha, "dropoff"])
        return self.df.head()

    def crear_variables(self):
        """Variables derivadas que ayudan a explicar los viajes."""
        df = self.df
        df["duracion_min"] = (df["dropoff"] - df[self.columna_fecha]).dt.total_seconds() / 60
        df["velocidad_mph"] = df["distance"] / (df["duracion_min"] / 60)
        df["hora"] = df[self.columna_fecha].dt.hour
        df["dia_semana"] = df[self.columna_fecha].dt.dayofweek
        df["nombre_dia"] = df["dia_semana"].map(dict(enumerate(self.DIAS)))
        df["fin_de_semana"] = df["dia_semana"] >= 5
        df["fecha"] = df[self.columna_fecha].dt.date
        df["propina_pct"] = np.where(df["fare"] > 0, df["tip"] / df["fare"] * 100, np.nan)
        df["mismo_borough"] = df["pickup_borough"] == df["dropoff_borough"]
        return df[["duracion_min", "velocidad_mph", "hora", "nombre_dia", "propina_pct"]].head()

    # ---------- descripción general ----------
    def resumen_general(self):
        print("Dimensiones:", self.df.shape)
        print("Nulos:", self.df.isna().sum().sum(), "| Duplicados:", self.df.duplicated().sum())
        print(f"Periodo: {self.df[self.columna_fecha].min()}  →  {self.df[self.columna_fecha].max()}")
        return self.df.dtypes.to_frame("tipo")

    def estadisticas_numericas(self):
        cols = self.COLUMNAS_NUMERICAS + ["duracion_min", "velocidad_mph", "propina_pct"]
        est = self.df[cols].describe().T
        est["asimetria"] = self.df[cols].skew()
        return est.round(2)

    def frecuencias_categoricas(self):
        tablas = {}
        for col in self.COLUMNAS_CATEGORICAS:
            tablas[col] = (self.df[col].value_counts(normalize=True) * 100).round(2).to_frame("%")
        return tablas

    # ---------- univariado ----------
    def graficar_numericas(self):
        cols = ["distance", "fare", "tip", "total", "duracion_min", "velocidad_mph"]
        fig, ejes = plt.subplots(2, 3, figsize=(16, 8))
        for ax, col in zip(ejes.ravel(), cols):
            sns.histplot(self.df[col], bins=40, kde=True, ax=ax)
            ax.set_title(f"Distribución de {col}")
        plt.tight_layout()
        plt.show()

    def graficar_categoricas(self):
        fig, ejes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, col in zip(ejes, self.COLUMNAS_CATEGORICAS):
            orden = self.df[col].value_counts().index
            sns.countplot(data=self.df, x=col, order=orden, ax=ax)
            ax.set_title(col)
            ax.tick_params(axis="x", rotation=30)
        plt.tight_layout()
        plt.show()

    # ---------- outliers ----------
    def detectar_outliers(self, columnas=None):
        """Cuenta outliers por regla IQR (1.5 × IQR). Solo se detectan, no se eliminan."""
        columnas = columnas or ["distance", "fare", "tip", "tolls", "total", "duracion_min", "velocidad_mph"]
        filas = []
        for col in columnas:
            q1, q3 = self.df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n = int(((self.df[col] < lim_inf) | (self.df[col] > lim_sup)).sum())
            filas.append({"variable": col, "lim_inf": round(lim_inf, 2), "lim_sup": round(lim_sup, 2),
                          "outliers": n, "%": round(n / len(self.df) * 100, 2)})
        return pd.DataFrame(filas).set_index("variable")

    def graficar_boxplots(self):
        cols = ["distance", "fare", "tip", "duracion_min", "velocidad_mph"]
        fig, ejes = plt.subplots(1, len(cols), figsize=(18, 4))
        for ax, col in zip(ejes, cols):
            sns.boxplot(y=self.df[col], ax=ax)
            ax.set_title(col)
        plt.tight_layout()
        plt.show()

    # ---------- temporal ----------
    def analisis_temporal(self):
        fig, ejes = plt.subplots(1, 3, figsize=(18, 4.5))
        self.df.groupby("hora").size().plot(kind="bar", ax=ejes[0])
        ejes[0].set_title("Viajes por hora del día")
        (self.df.groupby("nombre_dia").size().reindex(self.DIAS)).plot(kind="bar", ax=ejes[1])
        ejes[1].set_title("Viajes por día de la semana")
        self.df.groupby("fecha").size().plot(ax=ejes[2])
        ejes[2].set_title("Viajes por día (marzo 2019)")
        plt.tight_layout()
        plt.show()

    def mapa_calor_hora_dia(self):
        tabla = self.df.pivot_table(index="nombre_dia", columns="hora", values="total",
                                    aggfunc="count", fill_value=0).reindex(self.DIAS)
        plt.figure(figsize=(14, 4))
        sns.heatmap(tabla, cmap="YlGnBu")
        plt.title("Número de viajes por día y hora")
        plt.show()

    # ---------- bivariado / multivariado ----------
    def matriz_correlacion(self):
        cols = self.COLUMNAS_NUMERICAS + ["duracion_min", "velocidad_mph"]
        corr = self.df[cols].corr()
        plt.figure(figsize=(9, 7))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title("Matriz de correlación")
        plt.show()
        return corr.round(2)

    def relaciones_clave(self):
        fig, ejes = plt.subplots(1, 3, figsize=(18, 5))
        sns.scatterplot(data=self.df, x="distance", y="fare", hue="color", alpha=0.5, ax=ejes[0])
        ejes[0].set_title("Distancia vs tarifa")
        sns.scatterplot(data=self.df, x="duracion_min", y="distance", alpha=0.4, ax=ejes[1])
        ejes[1].set_title("Duración vs distancia")
        sns.scatterplot(data=self.df, x="fare", y="tip", hue="payment", alpha=0.5, ax=ejes[2])
        ejes[2].set_title("Tarifa vs propina")
        plt.tight_layout()
        plt.show()

    def comparar_por_categoria(self, categoria, variable):
        """Resumen de una variable numérica según una categoría, más su boxplot."""
        resumen = self.df.groupby(categoria)[variable].agg(["count", "mean", "median", "std"]).round(2)
        plt.figure(figsize=(8, 4))
        sns.boxplot(data=self.df, x=categoria, y=variable)
        plt.title(f"{variable} según {categoria}")
        plt.show()
        return resumen

    def propinas_por_pago(self):
        return self.df.groupby("payment").agg(
            viajes=("tip", "size"), propina_media=("tip", "mean"),
            propina_pct_media=("propina_pct", "mean"),
            sin_propina_pct=("tip", lambda s: (s == 0).mean() * 100)).round(2)

    # ---------- geográfico ----------
    def top_zonas(self, n=10):
        fig, ejes = plt.subplots(1, 2, figsize=(16, 5))
        for ax, col, titulo in zip(ejes, ["pickup_zone", "dropoff_zone"], ["origen", "destino"]):
            self.df[col].value_counts().head(n).sort_values().plot(kind="barh", ax=ax)
            ax.set_title(f"Top {n} zonas de {titulo}")
        plt.tight_layout()
        plt.show()

    def matriz_boroughs(self):
        tabla = pd.crosstab(self.df["pickup_borough"], self.df["dropoff_borough"])
        plt.figure(figsize=(8, 5))
        sns.heatmap(tabla, annot=True, fmt="d", cmap="Blues")
        plt.title("Origen (filas) vs destino (columnas) por borough")
        plt.show()
        return tabla

    # ---------- ejecución ----------
    def ejecutar_eda(self):
        """Corre todo el EDA de punta a punta (útil para pruebas rápidas)."""
        self.cargar_datos()
        self.crear_variables()
        self.resumen_general()
        self.graficar_numericas()
        self.graficar_categoricas()
        self.graficar_boxplots()
        self.analisis_temporal()
        self.mapa_calor_hora_dia()
        self.matriz_correlacion()
        self.relaciones_clave()
        self.top_zonas()
        self.matriz_boroughs()

    def obtener_datos(self):
        return self.df.copy()
