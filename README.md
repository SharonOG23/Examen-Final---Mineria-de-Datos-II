<h1 align="center">Examen Final · Minería de Datos II 🚕📈⏳</h1>

<p align="center">
  <b>Aplicación de técnicas de minería de datos y arquitectura de pipelines para el análisis de negocio</b><br>
  <b>Análisis y Pronóstico de Series de Tiempo</b><br>
  Colegio Universitario de Cartago · Big Data · BD-162 · IIIC-2026
</p>

<p align="center">
  <a href="#"><img alt="CRISP-DM" src="https://img.shields.io/badge/Metodolog%C3%ADa-CRISP--DM-FF5722?style=for-the-badge&logo=readthedocs&logoColor=white"></a>
  <a href="#"><img alt="POO" src="https://img.shields.io/badge/Arquitectura-POO-1B2A49?style=for-the-badge&logo=python&logoColor=white"></a>
  <a href="#"><img alt="Series de tiempo" src="https://img.shields.io/badge/Series%20de%20Tiempo-Descomposici%C3%B3n%20%7C%20Forecasting-3776AB?style=for-the-badge&logo=python&logoColor=white"></a>
  <a href="#"><img alt="Modelos" src="https://img.shields.io/badge/Modelos-ARIMA%20%7C%20SARIMA%20%7C%20Holt--Winters-2A9D8F?style=for-the-badge&logo=scikitlearn&logoColor=white"></a>
  <a href="#"><img alt="Informe HTML" src="https://img.shields.io/badge/Informe-HTML-E34F26?style=for-the-badge&logo=html5&logoColor=white"></a>
  <a href="#"><img alt="Informe Word" src="https://img.shields.io/badge/Informe-Word-2B579A?style=for-the-badge&logo=microsoftword&logoColor=white"></a>
</p>

---

## 📌 Descripción

Para este **Examen Final** se diseña e implementa un **flujo de trabajo automatizado (pipeline) basado en Programación Orientada a Objetos (POO)** que integra las fases del ciclo de vida de un proyecto de minería de datos siguiendo la metodología estándar **CRISP-DM**.

El objetivo es procesar, transformar y modelar los datos para **tomar decisiones de negocio fundamentadas en ellos**. En el caso del **Grupo #1**, el tema asignado es el **Análisis y Pronóstico de Series de Tiempo** sobre el dataset `ST_taxis.csv`: se modela el comportamiento temporal de las variables clave mediante técnicas de **descomposición** y algoritmos de **predicción (forecasting)**, evaluando el desempeño de los modelos para proyectar **tendencias, estacionalidades y escenarios futuros**.

---

## 🎯 Objetivos específicos

| Objetivo | Cómo se cubre en el proyecto |
|----------|------------------------------|
| **Desarrollo de arquitectura POO** | Pipeline modular y reutilizable que automatiza la limpieza, transformación y preprocesamiento de los datos, con una clase por responsabilidad. |
| **Análisis exploratorio y estadístico** | Exploración exhaustiva de estadísticas descriptivas para identificar comportamientos, distribuciones y anomalías (valores atípicos, faltantes, picos y caídas). |
| **Análisis y pronóstico de series de tiempo** | Descomposición de la serie (tendencia, estacionalidad y residuo), pruebas de estacionariedad, modelos de forecasting y evaluación del desempeño para proyectar tendencias, estacionalidades y escenarios futuros. |

---

## 📄 Dataset

Dataset asignado al **Grupo #1** en el enunciado del examen:

| Dataset | Formato | Tema |
|---------|---------|------|
| `ST_taxis.csv` | CSV | Análisis de series de tiempo y predicción |

---

## 🧭 Metodología CRISP-DM

| Fase | Qué se hizo | Dónde verlo |
|------|-------------|-------------|
| 1. Comprensión del negocio | Problema, objetivos de negocio y de minería, criterios de éxito y restricciones | Informe Word · `docs/` |
| 2. Comprensión de los datos | Descripción, calidad inicial, exploración y hallazgos | Informe HTML · `notebooks/` |

---

## 🧱 Arquitectura del pipeline (POO)

Cada etapa del flujo de trabajo es una clase independiente, de modo que el pipeline sea **modular y reutilizable**:

| Clase | Responsabilidad |
|-------|-----------------|
| `CargaDatos` | Lectura del CSV, conversión de fechas y definición del índice temporal. |
| `LimpiezaDatos` | Duplicados, valores faltantes, tratamiento de atípicos y validación de tipos. |
| `ExploracionEDA` | Estadísticas descriptivas, distribuciones y gráficos exploratorios. |
| `PreprocesamientoSerie` | Remuestreo a la frecuencia deseada, imputación de huecos y transformaciones (log, diferenciación). |
| `DescomposicionSerie` | Descomposición en tendencia, estacionalidad y residuo. |
| `PruebasEstacionariedad` | Prueba ADF/KPSS y gráficos ACF/PACF. |
| `ModeloForecast` | Ajuste de los modelos de predicción y generación de pronósticos. |
| `EvaluacionModelo` | Métricas de desempeño (MAE, RMSE, MAPE) y validación sobre datos de prueba. |
| `Pipeline` | Orquestador que encadena todas las etapas de principio a fin. |

---

## 📈 Análisis y pronóstico de series de tiempo

| Componente | Técnica |
|------------|---------|
| **Exploración temporal** | Gráficos de la serie por hora, día, semana y mes; detección de picos, caídas y valores atípicos. |
| **Descomposición** | Descomposición clásica / STL en tendencia, estacionalidad y residuo (modelo aditivo). |
| **Estacionariedad** | Pruebas ADF y KPSS, diferenciación y análisis de autocorrelación (ACF / PACF). |
| **Forecasting** | Prophet y Holt-Winters. |
| **Evaluación** | División temporal entrenamiento/prueba, métricas MAE, RMSE y MAPE. |
| **Escenarios futuros** | Proyección de tendencias y estacionalidades con intervalos de confianza y escenarios (optimista, base y pesimista). |

---

## 📁 Estructura del repositorio

```
Examen_Final_MineriaDeDatosII/
├── data/
│   ├── raw/
│   │   └── ST_taxis.csv         # Dataset original
│   └── processed/               # Series procesadas        
├── eda/
│   └── limpieza_EDA.py          # Estadística descriptiva y gráficos
├── series_tiempo/               # Modelado temporal
│   ├── descomposicion.py
│   ├── estacionariedad.py
│   ├── modelos_forecast.py
│   └── evaluacion.py
├── notebooks/
│   └── examen_final.ipynb       # Ejecución completa e interpretación
├── reporte_final/
│   ├── informe_tecnico.docx     # Informe técnico en Word (CRISP-DM)
├── docs/
│   └── CRISP-DM_Online_Taxis.md
└── README.md
```

---

---

## 📦 Entregables y rúbrica

**Fecha de entrega:** 08 de diciembre de 2026.

| Peso | Criterio | Entregable |
|------|----------|------------|
| 10% | Repositorio | Repositorio versionado con la arquitectura completa, código fuente modular, estructura de directorios y documentación técnica (este README). |
| 10% | Informe y HTML | Informe técnico en **Word** (metodología CRISP-DM) y en **HTML** (código fuente, ejecución completa e interpretación de resultados). |
| 10% | Defensa | Presentación del uso de lo realizado en el proyecto; la expone el integrante definido para el grupo. |
| **30%** | **TOTAL** | |

### Énfasis del informe HTML

- El diseño y funcionamiento del **pipeline orientado a objetos**.
- La fase de **exploración y preprocesamiento** de los datos.
- El **modelado de la serie de tiempo** y la **discusión de los hallazgos de negocio**.

---

## 🤝 Equipo (Grupo #1)

| Integrante | 
|------------|
| Johel Josue Barquero Carvajal|
| Fabián Brenes Loria |
| Edward Steven Vindas Rivera |
| Marisol Víquez Rivera |
| Sharon Valeria Obando Gómez |

**Profesor:** Ronald Córdoba Vega  
**Curso:** Minería de Datos II (BD-162) · IIIC-2026

---

## 📜 Licencia

Proyecto de uso académico.

---

<p align="center"><sub>Proyecto académico del Colegio Universitario de Cartago (CUC) · Curso de Minería de Datos II</sub></p>

