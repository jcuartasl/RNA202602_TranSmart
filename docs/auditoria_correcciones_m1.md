# Seguimiento de la auditoría P1-P2

Aplicación de cambios sobre el código entregado. El ZIP actualizado contiene resultados en `reports/m1_ops/demo/` y `reports/m1_ops/full/`; esas salidas se generaron antes de la actualización de C01-C03 descrita aquí y deben regenerarse para reflejarla. `reports/demo/` no forma parte del ZIP actual.

## Cambios incorporados

- **Etiqueta del escenario:** `configs/operations.yaml` declara `SUPUESTO_DOCUMENTADO`. El manifiesto y las tablas propagan esa etiqueta, por separado del alcance real de los datos P1. La salida advierte que capacidad y costos no están verificados.
- **Disponibilidad de flota:** se retiraron los topes 12/5/4 porque no tienen fuente. La comparación no marca como recomendación empresarial la opción de menor costo mientras el escenario no sea `REAL`; reporta `cost_rank` y `lowest_cost_assumption` para poder revisar el cálculo.
- **Jornada:** se creó `docs/legal_basis_m1.md`. Ocho horas efectivas quedan como supuesto operativo, no como consecuencia del artículo 36 de la Ley 336. Se documentan el máximo de jornada, la regla del segundo conductor y los límites del modelo.
- **Colisión de reportes:** P2 escribe por defecto en `reports/m1_ops/demo/` o `reports/m1_ops/full/`, separada de las tablas de P1.
- **MASE:** P2 permite fijar denominador del período de entrenamiento; el CLI y la selección de modelos usan `2021-07-01` a `2022-12-31`. La métrica principal agregada ahora es `ALL_MACRO` (peso igual por ruta); `ALL_POOLED` queda como diagnóstico. Esto unifica la definición de P1/P2 en código, pero los valores aún deben regenerarse.
- **τ*:** se calcula por circuito usando sus vueltas y capacidad diaria, se guarda en `m1_newsvendor_tau_by_circuit.csv`. El CLI calcula pinball/cobertura, negocio y punto de equilibrio para P95 cuando el marco de P1 incluye `upper_q95`; se documenta esa condición.
- **Temporada alta:** se retiró la ventana de vacaciones de mitad de año, porque H6 no confirmó un aumento consistente.
- **Conteos/documentación:** se actualizaron conteos de rutas a 1 860 totales y 181 aptas, se distinguieron los 106 498 registros de 2024 del portal de las 0 filas locales, y se cambió el comentario de cobertura local de 2025-2026.
- **Pruebas de configuración:** el test dejó de leer el YAML vivo para comprobar el rótulo; la integración usa un YAML sintético con valores fijos.

## Pendientes que requieren evidencia que no viene en el ZIP

1. **Ciclos de los 17 circuitos:** actualizados con distancias de ida y regreso de Google Maps para C01-C03, y regreso supuesto de igual distancia para C04-C17. El cálculo usa 45 km/h y 1 h total de terminales; las fuentes, distancias y fórmulas están en `data/processed/forecasting/p2_route_cycles.csv`. Son supuestos de escenario, no mediciones empresariales. Las salidas existentes en `reports/m1_ops/` anteceden esta actualización y deben regenerarse.
2. **Costos y plazos de flota:** los costos del YAML son ilustrativos; `lead_time_days` sigue nulo. Las tablas comparan supuestos y muestran el orden de costos, no una recomendación definitiva. Se necesitan cotizaciones/registros y tiempos de disponibilidad de la empresa ficticia elegida.
3. **P95:** el marco empacado trae `upper_q90`, no `upper_q95`. El CLI calcula calibración y decisión de negocio para P95 si se incluye esa columna; para un contraste real hace falta exportarla desde P1 en los mismos orígenes.
4. **Regeneración:** no se reemplazaron los CSV/figuras previos. Este entorno no tiene `pyarrow` ni `torch`, requeridos para leer los parquet y cargar los modelos de P1. Después de esta actualización de ciclos, hay que regenerar las tablas y figuras en un entorno con `pyarrow` y `torch`. El contraste P95 sigue pendiente porque el marco incluido de P1 solo exporta `upper_q90`.
5. **Horas del equipo y bitácora de IA:** no se inventaron las horas/personas ni prompts de una interacción que no están presentes. `docs/worklog.csv` y `reports/hallucination_log.md` requieren registros auténticos del equipo.

## Límite de uso

El pronóstico usa datos reales del paquete; la planeación operativa sigue siendo una simulación con supuestos. Los 20 sentidos de P1 ya quedan cubiertos por 3 circuitos bidireccionales y 14 circuitos de sentido único con retorno supuesto. El fallback global de 4 h solo aplica a rutas externas a esa selección. Los vehículos y conductores siguen siendo resultados de escenario, no una dotación defendible para una empresa.


