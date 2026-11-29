# Corrección del dataset M1 (CSV truncado en 2023): plan de ejecución

**Problema.** `data/raw/operacion_pasajeros.csv` (32 669 785 filas) es una descarga incompleta del recurso `eh75-8ah6`.
En 2023 falta el 13,4 % de las filas y de los pasajeros, de forma uniforme en las 51 terminales, y faltan 2025-2026.
2021-2022 coinciden con el portal (< 0,1 %). Evidencia: `data/processed/forecasting/conteo_portal_por_anio.json` y
`cobertura_vs_portal.csv`.
**Qué no se reutiliza.** Nada que dependa de 2023: series, selección de rutas, escalas, búsqueda, semillas, artefactos,
predicciones, tablas y figuras. El EDA (≤ 2022) se regenera igual por consistencia; debe dar lo mismo.

## Cambio de vía (2026-11-28 13:30): 2023 desde la API en vez de la exportación completa
La exportación completa (`rows.csv`) se midió a **267 KB/s**, ~4,2 h solo de descarga. Se detuvo y se borró el parcial.
Las peticiones a la API por día escalan en paralelo: **148 KB/s con 1 petición y 537 KB/s con 4** (medido).
Se ejecuta `data.completar_anio()`: toma el CSV local archivado, quita sus filas de 2023 y añade 2023 completo desde la API,
día a día con paginación de 50 000 filas, 8 en paralelo, en el mismo formato de la exportación (no cambia `agregar_crudo`).
Probado con 2023-03-01: 31 954 filas, idénticas con y sin paginación e iguales al conteo del portal.
**Diferencia con la descarga completa**: a 2022 local le faltan 4 791 filas (0,04 %, junio-diciembre), que la exportación sí
traería; caen en entrenamiento y su efecto es despreciable. 2021 y 2023 son idénticos. La verificación por año del paso 2
sigue igual (tolerancia 0,5 %). Script ejecutado: `/tmp/p1/correccion2.sh`; log en `data/raw/correccion.log`.

## Estado del código
No hay que cambiar código. `data.preparar()` re-agrega el crudo solo si no existe `diario_agregado.parquet`, y el resto del
pipeline lee lo que produce esa etapa. La exportación oficial `rows.csv` trae las mismas columnas en mayúsculas y el mismo
formato de fecha `MM/DD/YYYY hh:mm:ss AM` que el archivo actual, que es lo que lee `data.agregar_crudo`. La primera
verificación (paso 2) lo comprueba antes de procesar.

## Comandos (Git Bash, desde la raíz del repo; ejecutar solo cuando terminen las semillas)

```bash
cd /c/Users/judad/RNA202602_TranSmart

# 0) Archivar (no borrar) todo lo calculado con el CSV truncado. data/raw/ está en .gitignore.
A=data/raw/_csv_truncado_2026-11-28; mkdir -p $A/processed $A/artifacts $A/reports
mv data/raw/operacion_pasajeros.csv $A/
mv data/processed/forecasting/{diario_agregado.parquet,terminales_dia.parquet,auditoria_crudo.json,anomalias_crudo.csv,anomalias_series.csv,series.parquet,rutas.parquet} $A/processed/
cp data/manifests/forecast_manifest.json $A/processed/
mv experiments/m1 $A/experiments_m1
mv artifacts/forecasting/{mlp.pt,gru.pt,baselines.joblib,metadata.json,ejemplo_forecast.csv,ejemplo_entrada.json} $A/artifacts/ 2>/dev/null
mv reports/tables/m1_* reports/figures/m1_* $A/reports/ 2>/dev/null
mkdir -p experiments/m1

# 1) Descargar el recurso completo desde la exportación oficial (a .part; solo se renombra si termina bien)
curl -L --fail --retry 5 --retry-delay 30 -o data/raw/operacion_pasajeros.csv.part \
  "https://www.datos.gov.co/api/views/eh75-8ah6/rows.csv?accessType=DOWNLOAD" \
  && mv data/raw/operacion_pasajeros.csv.part data/raw/operacion_pasajeros.csv
head -2 data/raw/operacion_pasajeros.csv          # cabecera en MAYÚSCULAS y fecha MM/DD/YYYY

# 2) Agregar (solo etapa de datos) y verificar los conteos por año contra la API EN VIVO
python -m transport_ai.forecasting.cli --mode data > experiments/m1/data.log 2>&1
python - <<'EOF'
import json, urllib.request, urllib.parse
q = urllib.parse.urlencode({"$select": "date_extract_y(fecha_despacho) as y, count(*) as n", "$group": "y"})
portal = {r["y"]: int(r["n"]) for r in json.load(urllib.request.urlopen(f"https://www.datos.gov.co/resource/eh75-8ah6.json?{q}"))}
local = json.load(open("data/processed/forecasting/auditoria_crudo.json", encoding="utf-8"))["registros_por_anio"]
for y in ("2021", "2022", "2023"):
    falta = 1 - local.get(y, 0) / portal[y]
    print(y, portal[y], local.get(y, 0), f"{falta:.2%}", "OK" if abs(falta) < 0.005 else "FALLA")
EOF
# Si algún año dice FALLA: detenerse. La descarga sigue incompleta: repetir el paso 1.

# 3) Pipeline completo (reutiliza el diario recién agregado): EDA, búsqueda, 30+30 semillas, reporte
python -m transport_ai.forecasting.cli --mode full > experiments/m1/full.log 2>&1

# 4) Verificación
python -m pytest tests/unit tests/integration -q
python -m transport_ai.forecasting.cli --mode demo            # cronometrar: debe tardar < 120 s
git status --short
```

Los pasos 2 y 3 pueden lanzarse en segundo plano. **El equipo no debe suspenderse** durante la ejecución: una suspensión
ya invalidó una medición de tiempo en la búsqueda anterior.

## Qué se regenera
| Etapa | Archivos |
|---|---|
| datos | `data/processed/forecasting/{diario_agregado, terminales_dia, series, rutas}.parquet`, `auditoria_crudo.json`, `anomalias_*.csv`, `data/manifests/forecast_manifest.json` (nuevo SHA-256) |
| EDA | `reports/tables/m1_hipotesis.csv`, `m1_efectos_por_ruta.csv` |
| búsqueda | `experiments/m1/search.csv`, `pred_{val,test}_baselines.parquet`, `artifacts/forecasting/baselines.joblib` |
| semillas | `experiments/m1/seeds_{mlp,gru}.csv`, `pred_{val,test}_{mlp,gru}.parquet`, `artifacts/forecasting/{mlp,gru}.pt` |
| reporte | `reports/tables/m1_*.csv`, `reports/figures/m1_*.png`, `artifacts/forecasting/metadata.json`, `ejemplo_forecast.csv` |
| documentos | cifras marcadas **[ACTUALIZAR]** en `reports/blog_p1_borrador.md`, sección Resultados de `README.md`, `DICCIONARIO.md` (filas y duplicados), `CHECKLIST_P1.md` |

Las rutas seleccionadas pueden cambiar porque la cobertura de 2023 cambia. El contrato `forecast()` no cambia.

## Duración estimada (CPU 4 núcleos, sin GPU)
| Etapa | Base de la estimación | Estimación |
|---|---|---|
| 0) archivar | `mv` en el mismo disco | < 1 min |
| 1) descarga ~4 GB | **no medido**: no hay registro de la descarga anterior. Tamaño ≈ 2,63 GB × 49,2/32,7 filas | 15-70 min (a 1-5 MB/s) |
| 2) agregación del crudo | **medido**: 280 s para 32,7 M filas → escalado lineal a ~49 M | ~7 min |
| 2) series, selección y manifiesto | observado en segundos, sin cronometrar | < 1 min |
| 2) verificación con la API | una consulta agregada en el servidor del portal | < 1 min |
| 3) EDA | observado en segundos | < 1 min |
| 3) referencias (ingenuo + 8 Ridge) | **medido** por hora de los archivos: 15:51 → 15:58 | ~7 min |
| 3) búsqueda MLP (16 configuraciones) | **medido**: 967 s | ~16 min |
| 3) búsqueda GRU (12 configuraciones) | **medido**: 1 906 s en 11 configuraciones + 1 con tiempo inválido (≈ mediana 159 s) | ~35 min |
| 3) 30 semillas MLP | **medido**: 1 506 s de entrenamiento (50 s/semilla); reloj de pared 11:33 → 11:59 | ~26 min |
| 3) 30 semillas GRU | **parcial**: 7 semillas medidas, 157-255 s (media ≈ 200 s) | ~100 min (se actualizará al terminar la corrida actual) |
| 3) reporte (tablas, 9 figuras, metadata) | **no medido** (no se ha ejecutado aún) | ~2-5 min |
| 4) tests + demo | **medido**: tests unitarios 25-45 s; demo no medido | ~3 min |
| **Total** | | **≈ 3,5 h de cómputo + descarga ≈ 3,8-4,7 h** |

Los tiempos medidos incluyen momentos en que el equipo compartió CPU con otras tareas, así que son una cota práctica, no
el mínimo. Opción más rápida: saltar la búsqueda (paso 3 por etapas, `--mode seeds` y `report`) ahorraría ~1 h, pero
reutilizaría hiperparámetros elegidos con una validación sesgada. **No recomendado**.

## Decisiones aprobadas (2026-11-28)
Repetir la búsqueda: sí. Archivar sin borrar: sí. Mantener 2021-2023 solo si la verificación confirma 2023 completo y
2024 sigue casi vacío (el paso 2 lo imprime). Equipo sin suspender durante la corrida: sí (`SetThreadExecutionState`
mientras exista `data/raw/.mantener_despierto`). Sin push ni commits hasta revisar resultados.
Respaldo previo de cambios locales: `data/raw/_respaldo_local_2026-11-28/` (patch, HEAD `0770784`, tar de no rastreados).
Ejecución automatizada en `/tmp/p1/correccion.sh` con log en `data/raw/correccion.log`.

## Decisiones (planteadas originalmente)
1. Repetir la búsqueda de hiperparámetros (recomendado) o reutilizar las configuraciones actuales (~1 h menos).
2. Archivar los resultados truncados en `data/raw/_csv_truncado_2026-11-28/` (ignorado por Git) en vez de borrarlos.
3. Mantener 2021-2023. El portal tiene 2025-2026 (14,8 M filas), pero 2024 está casi vacío: no hay serie continua y usar
   2025-26 sería otro diseño experimental, fuera de alcance.
4. Los archivos de datos ya subidos en el remoto (`series.parquet`, `rutas.parquet`, manifiesto) se reemplazarán en un commit nuevo.
