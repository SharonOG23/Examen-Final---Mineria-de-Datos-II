# Metodología CRISP-DM

**Examen Final – Minería de Datos II (BD-162)**  
Colegio Universitario de Cartago · Grupo 1 · III Cuatrimestre 2026  
**Tema:** Análisis y pronóstico de series de tiempo – ST_taxis

# 1. Fase 1: Comprensión del negocio

## 1.1 Contexto del problema

El servicio de taxis de Nueva York presenta cambios en su actividad según la hora, el día y la zona de la ciudad. Conocer estos cambios puede ayudar a planificar la disponibilidad de vehículos y aprovechar mejor los recursos. El dataset ST_taxis contiene 6 433 registros de viajes, principalmente de marzo de 2019, con información sobre horarios, pasajeros, distancias, tarifas y ubicaciones.

Después de la limpieza se conservan 6 255 viajes. Manhattan concentra 5 152 registros de origen (82,37 %), mientras que las 18:00 representan la hora con mayor cantidad de viajes registrados (410). Estos datos permiten plantear un análisis temporal de la actividad observada, sin asumir que la muestra representa todos los taxis de la ciudad.

## 1.2 Descripción del dominio de aplicación

| Elemento | Descripción |
|---|---|
| Dominio | Transporte urbano mediante taxis |
| Unidad de análisis | Un viaje registrado |
| Cobertura | Nueva York, principalmente marzo de 2019 |
| Dimensión temporal | Fecha y hora de inicio y finalización |
| Dimensión geográfica | Zonas y distritos de origen y destino |
| Dimensión económica | Tarifas, propinas, peajes y monto total |
| Técnica de minería | Análisis y pronóstico de series temporales |

## 1.3 Problema de negocio

La actividad de los taxis no es uniforme durante el día. Una planificación que ignore las diferencias entre horarios podría generar periodos con vehículos insuficientes o recursos ociosos. Se plantea estudiar los registros históricos para identificar patrones temporales y estimar la actividad futura de la muestra.

La diferencia entre los 410 viajes registrados a las 18:00 y los 49 registrados a las 05:00 evidencia la importancia de considerar el horario. No obstante, los viajes realizados no permiten medir directamente solicitudes no atendidas ni disponibilidad de vehículos.

## 1.4 Objetivos de negocio

**Objetivo general:** Analizar el comportamiento temporal de los viajes de taxi para generar información que apoye la planificación del servicio de transporte.

**Objetivos específicos:**

- Identificar horarios y días con mayor y menor actividad registrada.
- Reconocer las zonas con mayor concentración de viajes.
- Facilitar la planificación de recursos mediante estimaciones de actividad futura.
- Generar recomendaciones basadas en los resultados del análisis.

## 1.5 Objetivos de minería de datos

- Comprender la estructura, distribución y calidad de los registros.
- Preparar una serie temporal a partir de las fechas de inicio de los viajes.
- Identificar posibles tendencias, patrones estacionales y variaciones irregulares.
- Comparar los modelos de pronóstico definidos por el equipo mediante una validación cronológica.
- Interpretar los resultados en términos de actividad del servicio.

Se propone como variable objetivo el número de viajes registrados por intervalo horario. La frecuencia definitiva deberá coincidir con la empleada por el equipo de modelado.

## 1.6 Criterios de éxito

### Criterios de éxito del negocio

| Criterio | Evidencia esperada |
|---|---|
| Identificación de horarios relevantes | Horarios de mayor y menor actividad claramente identificados |
| Interpretación comprensible | Resultados explicados en términos del servicio de taxis |
| Utilidad de las recomendaciones | Propuestas relacionadas con los patrones observados |

### Criterios de éxito de minería de datos

| Criterio | Evidencia esperada |
|---|---|
| Calidad de los datos | Fechas válidas y tratamiento documentado de inconsistencias |
| Coherencia temporal | Serie ordenada con frecuencia definida y revisión de intervalos sin registros |
| Validación | Separación cronológica entre entrenamiento y prueba |
| Desempeño | Comparación de MAE y RMSE frente a un modelo base; MAPE solo cuando sea aplicable |
| Reproducibilidad | Resultados obtenidos mediante el pipeline del equipo |

No se establece un porcentaje de precisión arbitrario antes de conocer el desempeño real de los modelos.

## 1.7 Beneficios esperados

El análisis podría ayudar a reconocer horarios de mayor actividad, orientar la distribución de vehículos, reducir periodos de inactividad y facilitar la toma de decisiones. Estos beneficios son potenciales: el dataset no permite demostrar una reducción real de costos ni de tiempos de espera.

## 1.8 Restricciones y supuestos

### Restricciones

- La cobertura temporal es corta y no permite establecer estacionalidad anual.
- No se dispone de información sobre clima, eventos, tráfico, solicitudes rechazadas ni cantidad de taxis disponibles.
- No se conoce el mecanismo de selección de la muestra ni su representatividad respecto de toda Nueva York.
- Los resultados corresponden a 2019 y no deben interpretarse como una descripción actual del servicio.
- Los intervalos incompletos de los extremos del periodo requieren revisión antes del modelado.

### Supuestos

- Cada fila válida representa un viaje registrado.
- La fecha de inicio permite asignar el viaje a un intervalo temporal.
- La actividad histórica puede aportar información para pronósticos de corto plazo dentro del contexto de la muestra.
- Un intervalo sin registros solo debe interpretarse como cero viajes observados si se confirma la cobertura de la fuente; de otro modo puede representar falta de información.

## 1.9 Preguntas de investigación

1. ¿En qué horarios se concentra la mayor cantidad de viajes registrados?
2. ¿Existen diferencias entre los días de la semana?
3. ¿Cuáles distritos concentran la actividad de origen?
4. ¿Qué inconsistencias afectan la calidad de los registros?
5. ¿Se observan patrones temporales útiles para pronosticar la actividad?
6. ¿Qué modelo ofrece menor error frente a una referencia sencilla?

# 2. Fase 2: Comprensión de los datos

## 2.1 Descripción general del conjunto de datos

ST_taxis es un archivo CSV con información individual de viajes de taxis amarillos y verdes. Incluye 14 atributos relacionados con el tiempo, los pasajeros, las distancias, los montos y la ubicación. La fecha de inicio (`pickup`) es especialmente importante para el análisis temporal.

## 2.2 Origen de los datos

El archivo fue asignado al Grupo 1 para el examen final. Sus variables y contenido corresponden a viajes de taxis de Nueva York en 2019. La fuente primaria exacta y el procedimiento de muestreo no están documentados en el repositorio revisado; por tanto, no se atribuye una procedencia específica sin confirmación.

## 2.3 Descripción detallada de cada atributo

| Atributo | Tipo conceptual | Descripción |
|---|---|---|
| pickup | Fecha y hora | Inicio del viaje |
| dropoff | Fecha y hora | Finalización del viaje |
| passengers | Numérica discreta | Cantidad de pasajeros |
| distance | Numérica continua | Distancia recorrida en millas |
| fare | Numérica continua | Tarifa del viaje |
| tip | Numérica continua | Propina registrada |
| tolls | Numérica continua | Peajes registrados |
| total | Numérica continua | Monto total registrado |
| color | Categórica nominal | Tipo de taxi según color |
| payment | Categórica nominal | Método de pago |
| pickup_zone | Categórica nominal | Zona de origen |
| dropoff_zone | Categórica nominal | Zona de destino |
| pickup_borough | Categórica nominal | Distrito de origen |
| dropoff_borough | Categórica nominal | Distrito de destino |

### Tipos de variables (resumen)

Se identifican dos atributos temporales, seis numéricos y seis categóricos. Los montos se interpretan como dólares estadounidenses por el contexto geográfico, aunque el CSV no declara explícitamente la moneda. El monto total puede incluir cargos adicionales no detallados en las columnas disponibles.

## 2.4 Cantidad de registros y atributos

| Indicador | Valor |
|---|---:|
| Registros originales | 6 433 |
| Atributos originales | 14 |
| Registros limpios | 6 255 |
| Registros eliminados | 178 |
| Porcentaje conservado | 97,23 % |
| Primera fecha de inicio | 28/02/2019 23:29:03 |
| Última fecha de inicio | 31/03/2019 23:43:45 |

Los registros tienen horarios irregulares, pues cada fila corresponde a un viaje. La frecuencia regular de la serie se definirá durante la preparación temporal. Aunque el periodo corresponde principalmente a marzo, existe actividad registrada desde el 28 de febrero.

## 2.5 Calidad inicial de los datos

No se identificaron filas completamente duplicadas en el CSV original. Sí se encontraron valores faltantes en atributos categóricos y registros con pasajeros o distancias iguales a cero, duraciones muy cortas y una velocidad superior al límite definido por el equipo. Estos casos requieren tratamiento antes del modelado.

## 2.6 Identificación de valores faltantes

| Atributo | Faltantes originales | Porcentaje |
|---|---:|---:|
| payment | 44 | 0,68 % |
| pickup_zone | 26 | 0,40 % |
| dropoff_zone | 45 | 0,70 % |
| pickup_borough | 26 | 0,40 % |
| dropoff_borough | 45 | 0,70 % |
| Demás atributos | 0 | 0,00 % |

Los faltantes suman 186 celdas, no necesariamente 186 viajes distintos. El pipeline sustituye los valores categóricos faltantes por `unknown` o `Unknown` para conservar viajes que cumplen las demás reglas. El CSV limpio no presenta campos vacíos.

## 2.7 Identificación de posibles inconsistencias

| Motivo registrado en el archivo de eliminados | Registros |
|---|---:|
| Cero pasajeros | 94 |
| Duración inferior a 60 segundos | 72 |
| Distancia igual a cero | 11 |
| Velocidad superior a 80 mph | 1 |
| **Total** | **178** |

Los conteos corresponden al motivo asignado por el pipeline, que aplica las reglas de manera secuencial. Un viaje descartado podría incumplir más de una regla. Los límites de duración y velocidad son criterios operativos definidos por el equipo, no una prueba de que todos los viajes descartados sean falsos.

## 2.8 Análisis exploratorio inicial

### 2.8.1 Criterios de depuración aplicados para el análisis

Se utiliza el archivo limpio generado por la clase `LimpiezaDatos` existente. Esta clase normaliza columnas, convierte fechas, elimina duplicados, trata faltantes, valida duraciones, pasajeros, distancias, velocidades y montos negativos, y ordena los registros cronológicamente. No se desarrolla una limpieza adicional en esta fase.

### 2.8.2 Distribución temporal

| Hora | Viajes limpios | Hora | Viajes limpios |
|---|---:|---|---:|
| 00:00 | 197 | 12:00 | 320 |
| 01:00 | 107 | 13:00 | 305 |
| 02:00 | 100 | 14:00 | 347 |
| 03:00 | 64 | 15:00 | 322 |
| 04:00 | 56 | 16:00 | 326 |
| 05:00 | 49 | 17:00 | 372 |
| 06:00 | 134 | 18:00 | 410 |
| 07:00 | 211 | 19:00 | 394 |
| 08:00 | 309 | 20:00 | 358 |
| 09:00 | 311 | 21:00 | 347 |
| 10:00 | 323 | 22:00 | 316 |
| 11:00 | 288 | 23:00 | 289 |

La mayor actividad acumulada se observa a las 18:00, seguida de las 19:00. La menor corresponde a las 05:00. Esto sugiere un patrón intradiario que deberá verificarse mediante el análisis de la serie cronológica. Los conteos agregados por hora no constituyen por sí solos una serie temporal ni demuestran estacionalidad.

### 2.8.3 Distribución geográfica

| Distrito de origen | Viajes | Porcentaje |
|---|---:|---:|
| Manhattan | 5 152 | 82,37 % |
| Queens | 624 | 9,98 % |
| Brooklyn | 372 | 5,95 % |
| Bronx | 93 | 1,49 % |
| Desconocido | 14 | 0,22 % |

Manhattan domina la muestra. Un pronóstico general podría reflejar principalmente el comportamiento de este distrito, por lo que no debe generalizarse automáticamente a otras zonas.

### 2.8.4 Pasajeros, distancias y montos

Estadísticas descriptivas del archivo limpio:

| Variable | Mínimo | Mediana | Media | Máximo |
|---|---:|---:|---:|---:|
| Pasajeros | 1 | 1 | 1,57 | 6 |
| Distancia | 0,09 | 1,67 | 3,06 | 36,70 |
| Tarifa | 1,00 | 9,50 | 13,04 | 150,00 |
| Propina | 0,00 | 1,70 | 1,97 | 23,19 |
| Peajes | 0,00 | 0,00 | 0,32 | 24,02 |
| Total | 1,30 | 14,16 | 18,47 | 174,82 |

La distancia y el monto total presentan medias superiores a sus medianas, lo que sugiere la influencia de viajes de mayor distancia o costo. Los máximos no deben eliminarse automáticamente: pueden corresponder a viajes válidos. El EDA del equipo utiliza la regla IQR para detectar posibles valores atípicos.

### 2.8.5 Métodos de pago

| Método | Viajes | Porcentaje |
|---|---:|---:|
| Tarjeta de crédito | 4 462 | 71,33 % |
| Efectivo | 1 767 | 28,25 % |
| Desconocido | 26 | 0,42 % |

Predomina el pago con tarjeta de crédito. Esta información aporta contexto económico, aunque no es indispensable para un pronóstico univariado de viajes. Una propina registrada como cero no necesariamente implica que no se haya entregado una propina en efectivo.

### 2.8.6 Variables derivadas del EDA

La clase `EDATaxis` del equipo genera variables como duración en minutos, velocidad en millas por hora, hora, día de la semana, fecha, indicador de fin de semana, porcentaje de propina e indicador de coincidencia entre distritos de origen y destino. Estas variables facilitan la interpretación de la actividad y complementan los atributos originales.

### 2.8.7 Visualizaciones disponibles

El EDA existente incluye histogramas, diagramas de caja, gráficos de viajes por hora y día, mapa de calor por día y hora, matriz de correlación y gráficos de zonas de origen y destino. Estas visualizaciones permiten complementar las tablas anteriores sin duplicar el código de los compañeros. No se atribuyen resultados específicos a gráficos que no se han ejecutado en esta revisión.

## 2.9 Hallazgos preliminares

- La limpieza conserva la mayor parte de la información (97,23 %).
- La actividad registrada varía notablemente según la hora, con un máximo a las 18:00 y un mínimo a las 05:00.
- Manhattan concentra más de cuatro quintas partes de los viajes de origen.
- La tarjeta de crédito es el método de pago más frecuente.
- La distancia y el costo presentan diferencias entre media y mediana que justifican revisar sus distribuciones.
- La cobertura temporal limitada restringe la capacidad de generalizar los resultados y de estudiar ciclos largos.


