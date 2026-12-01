# Base legal y alcance de la jornada (M1/P2)

Consulta de fuentes oficiales: 30 de noviembre de 2026. Este documento ubica las reglas que afectan la planeación; no reemplaza una revisión laboral para una empresa concreta.

## Lo que establecen las fuentes

- El artículo 36 de la Ley 336 de 1996 remite la jornada de quienes conducen u operan vehículos de transporte público a las normas laborales y especiales correspondientes. No establece por sí solo una jornada de ocho horas.
- El artículo 6 de la Resolución 315 de 2013 exige un segundo conductor cuando un recorrido entre origen y destino dura más de ocho horas, y obliga a la empresa a garantizar los descansos necesarios. Ese umbral es de recorrido y relevo; no define el número de horas efectivas conducidas por persona al día.
- El artículo 161 del Código Sustantivo del Trabajo, con las modificaciones de las leyes 2101 de 2021 y 2466 de 2025, regula el máximo de jornada ordinaria. El Ministerio de Transporte, en su concepto de 30-12-2025, refiere el límite de ocho horas al día y 42 a la semana, sin perjuicio de la gradualidad aplicable y de las reglas sobre distribución de jornada.

## Decisión del modelo

`hours_effective_per_driver: 8` en `configs/operations.yaml` se conserva como **supuesto operativo documentado**, no como una cifra que se deriva de la Ley 336. Representa horas efectivas disponibles para la fórmula diaria de servicio; no equivale automáticamente a toda la jornada laboral, descansos, pausas ni tiempo de presencia. El parámetro debe reemplazarse con turnos, convenios y reglas aplicables a la empresa antes de tomar decisiones reales.

La regla de segundo conductor para trayectos de más de ocho horas entre origen y destino no está representada completamente en el conteo diario actual. No se infiere que una persona pueda conducir ocho horas seguidas, ni que los trayectos de menos de ocho horas permitan ignorar descansos. El modelo de conductores sigue siendo una aproximación agregada que necesita turnos y tiempos de conducción por ruta.

## Fuentes primarias

- [Ley 336 de 1996, artículo 36, Gestor Normativo de Función Pública](https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=346).
- [Ley 2101 de 2021, Gestor Normativo de Función Pública](https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506).
- [Concepto del Ministerio de Transporte, radicado 20251341720081, 30-12-2025](https://gestiondocumental.mintransporte.gov.co/nuez/2025/134/20251341720081.pdf), sobre jornada laboral de conductores de servicio público.
- [Concepto del Ministerio de Transporte, radicado 20251340607391, 16-05-2025](https://mintransporte.gov.co/info/mintransporte/media/anexos/WOrLn9pt.pdf), que reproduce el artículo 6 de la Resolución 315 de 2013 y explica la regla del segundo conductor.
- [Ley 2466 de 2025, Gestor Normativo de Función Pública](https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=260676).

## Consecuencia para los resultados

Los cálculos de conductores de P2 se deben presentar como análisis de escenario. El valor de ocho horas se puede someter a sensibilidad, pero una sensibilidad no sustituye la definición de turnos, descansos ni revisión laboral. No describir la salida como cumplimiento legal ni como dotación final de una operación real.
