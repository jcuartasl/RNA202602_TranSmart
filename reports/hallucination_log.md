# Cacería de la alucinación — bitácora de P2

Solo se registran hallazgos **reales** (un hallazgo inventado se penaliza más que uno faltante).
Plantilla por caso:

```
ID y módulo:
Persona y fecha:
Categoría (matemáticas | código | datos del mundo real | bibliografía | conceptos):
1) Prompt literal:
2) Fragmento exacto de la respuesta de la IA:
3) Señal que hizo sospechar:
4) Evidencia (derivación, prueba, fuente primaria, ruta/commit):
5) Corrección (commit/PR):
6) Lección: verificación que habría evitado el error:
```

## Casos
_(vacío: agregar al encontrarlos)_

## Verificaciones ya automatizadas que pueden producir evidencia
- `tests/unit/test_evaluation.py::test_mase_value_by_hand`, `test_pinball_by_hand`: métricas vs cálculo manual.
- `test_changing_the_future_does_not_change_forecasts`: ventana futura oculta.
- `test_ceil_boundary_exact_and_float_noise`: ruido de punto flotante en `ceil`.
- `test_round_trip_uses_max_not_sum`: suma vs máximo en ida/regreso.
- `docs/legal_basis_m1.md`: contraste de jornada de conductores con fuente primaria.
