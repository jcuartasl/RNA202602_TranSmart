# M1/P2 — De demanda a decisión operativa

> **Borrador de trabajo.** Las tablas que acompañan al ZIP se generaron antes de esta corrección. No publicar ni citar los costos o la flota de esa corrida como resultados actuales: los ciclos, las etiquetas y el método de MASE se actualizaron y falta volver a ejecutar el CLI.

## Qué decide el módulo

P2 convierte cada pronóstico por ruta y día en salidas, vehículos y conductores. Para cada sentido calcula las salidas necesarias con los asientos y la ocupación objetivo. Cuando ida y regreso comparten vehículo, el número de viajes del circuito es el máximo de las dos direcciones. Los vehículos se obtienen con las vueltas que caben en el día; los conductores dependen de horas de servicio, simultaneidad y ausentismo.

La política se evalúa con el punto y con P90. El punto resume la demanda esperada; P90 representa una decisión más prudente ante el costo de dejar pasajeros sin atender. La cobertura observada del cuantil no es una garantía: debe reportarse junto con pinball y faltantes. P95 se debe incluir si el marco de P1 exporta `upper_q95` en los mismos orígenes; el archivo incluido solo permite recalcular P90.

## Cómo se compara el pronóstico

El backtesting conserva la división temporal de P1 y selecciona la mejor red y referencia solo con validación. El MASE principal usa un denominador estacional fijo calculado en entrenamiento (2021-07-01 a 2022-12-31) y promedia las rutas con peso igual. La tabla mantiene el MASE agrupado por filas como diagnóstico. Esto evita comparar cifras de MASE calculadas con denominadores o pesos diferentes.

Para estimar el efecto de la decisión, P2 usa ventanas de pronóstico sin solapamiento y compara la capacidad planeada con la demanda observada. La demanda observada está censurada por la oferta: los pasajeros que no pudieron abordar no aparecen en el objetivo, por lo que el faltante real puede ser mayor. La agregación diaria no modela horarios ni reposicionamiento.

## Escenarios de operación y lectura de costos

La configuración se etiqueta `SUPUESTO_DOCUMENTADO`, no `REAL`: 40 plazas por bus, ocupación objetivo, jornada efectiva, ausentismo y costos no representan datos de una empresa identificada. Se retiraron los límites de disponibilidad 12, 5 y 4 porque no tenían evidencia. Las tres opciones se comparan con el requerimiento de flota; `cost_rank` muestra el orden bajo los costos ilustrativos y no se emite una recomendación empresarial hasta tener costos, plazos y capacidad disponibles verificables.

Los 17 circuitos están documentados en `data/processed/forecasting/p2_route_cycles.csv`. Para C01-C03 se midieron en Maps ambos sentidos; para C04-C17 se supone retorno de igual distancia. Todos usan velocidad comercial supuesta de 45 km/h y una hora total en terminales. Los resultados guardados preceden la actualización de C01-C03 y deben regenerarse antes de presentar cifras vigentes. Los tiempos de Maps son informativos; validar los ciclos con itinerarios/GPS de la operación.

La ventana de vacaciones de mitad de año no se considera temporada alta en esta versión, porque la hipótesis correspondiente no mostró un aumento consistente en P1. Se conserva fin de año y Semana Santa. El análisis de flota debe leerse como escenario y no como compra o contratación sugerida.

## Qué debe completarse al regenerar

Insertar las tablas actualizadas de métricas, punto frente a P90, cuantiles por circuito, flota, conductores y sensibilidad de `reports/m1_ops/full/`. Indicar la versión del manifiesto, semillas/modelos comparados, cobertura del cuantil y las fuentes empresariales para ciclos, capacidades, jornada, costos y lead time. No reutilizar como vigentes las figuras de `reports/demo/`.
