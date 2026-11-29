import pandas as pd


class LimpiezaDatos:
    """Pipeline de limpieza para el dataset ST_taxis (viajes de taxi NYC, marzo 2019)."""

    COLUMNAS_TEXTO_DESCONOCIDO = {
        "payment": "unknown",
        "pickup_zone": "Unknown",
        "dropoff_zone": "Unknown",
        "pickup_borough": "Unknown",
        "dropoff_borough": "Unknown",
    }

    def __init__(self, ruta, columna_fecha="pickup",
                 velocidad_max_mph=80, duracion_min_seg=60):
        self.ruta = ruta
        self.columna_fecha = columna_fecha
        self.velocidad_max_mph = velocidad_max_mph
        self.duracion_min_seg = duracion_min_seg
        self.df = None
        self.eliminados = []   # filas descartadas, con su motivo
        self.resumen = {}      # conteo por regla

    # ---------- utilidades ----------
    def _descartar(self, mascara_invalidos, motivo):
        """Quita las filas marcadas y guarda cuáles fueron y por qué."""
        malos = self.df[mascara_invalidos].copy()
        malos["motivo"] = motivo
        self.eliminados.append(malos)
        self.resumen[motivo] = int(len(malos))
        self.df = self.df[~mascara_invalidos]

    # ---------- pasos ----------
    def cargar_datos(self):
        self.df = pd.read_csv(self.ruta)
        self.resumen["filas_originales"] = len(self.df)

    def limpiar_columnas(self):
        self.df.columns = (
            self.df.columns.str.strip().str.lower().str.replace(" ", "_")
        )

    def limpiar_texto(self):
        """Quita espacios sobrantes en columnas de texto."""
        for col in self.df.select_dtypes(include=["object", "string"]).columns:
            self.df[col] = self.df[col].str.strip()

    def convertir_fechas(self):
        for col in (self.columna_fecha, "dropoff"):
            if col in self.df.columns:
                self.df[col] = pd.to_datetime(self.df[col], errors="coerce")

    def eliminar_duplicados(self):
        self._descartar(self.df.duplicated(), "fila duplicada")

    def limpiar_nulos(self):
        # Fechas son imprescindibles: sin ellas la fila no sirve
        self._descartar(
            self.df[[self.columna_fecha, "dropoff"]].isna().any(axis=1),
            "fecha de inicio/fin vacía o inválida",
        )
        # Texto vacío = dato desconocido, pero el viaje sí es válido: se conserva
        for col, valor in self.COLUMNAS_TEXTO_DESCONOCIDO.items():
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna(valor)

    def validar_datos(self):
        df = self.df
        self._descartar(df["dropoff"] < df[self.columna_fecha],
                        "dropoff anterior a pickup")

        df = self.df
        dur = (df["dropoff"] - df[self.columna_fecha]).dt.total_seconds()
        self._descartar(dur < self.duracion_min_seg,
                        f"viaje de menos de {self.duracion_min_seg} segundos")

        df = self.df
        self._descartar(df["passengers"] <= 0, "0 pasajeros")

        df = self.df
        self._descartar(df["distance"] <= 0, "distancia 0")

        df = self.df
        dur_h = (df["dropoff"] - df[self.columna_fecha]).dt.total_seconds() / 3600
        self._descartar((df["distance"] / dur_h) > self.velocidad_max_mph,
                        f"velocidad imposible (> {self.velocidad_max_mph} mph)")

        df = self.df
        self._descartar((df[["fare", "tip", "tolls", "total"]] < 0).any(axis=1),
                        "montos negativos")

    def ordenar_datos(self):
        self.df = self.df.sort_values(by=self.columna_fecha).reset_index(drop=True)

    # ---------- ejecución ----------
    def ejecutar_pipeline(self):
        self.cargar_datos()
        self.limpiar_columnas()
        self.limpiar_texto()
        self.convertir_fechas()
        self.eliminar_duplicados()
        self.limpiar_nulos()
        self.validar_datos()
        self.ordenar_datos()
        self.resumen["filas_finales"] = len(self.df)
        return self.df.copy()

    def obtener_datos(self):
        return self.df.copy()

    def obtener_eliminados(self):
        if not self.eliminados:
            return pd.DataFrame()
        return pd.concat(self.eliminados)
