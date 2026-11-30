
## M2: imágenes de conducción (P3)

- **Fuente:** Afridi et al., *Multi-Class Driver Behavior Image Dataset*, Mendeley Data, DOI 10.17632/mzb4b6dff3.1.
  Artículo asociado: *Data in Brief*, DOI 10.1016/j.dib.2025.111529. Fecha de descarga: 2026-11-29.
- **Licencia:** la indicada en la página de Mendeley Data del conjunto (verificar antes de redistribuir).
- **Crudos:** descargar el zip y descomprimirlo en `data/raw/vision/` (carpeta ignorada por Git, 2.5 GB).
- **Reproducir los datos procesados:**
  `python -m transport_ai.vision.cli particion` y luego `python -m transport_ai.vision.cli preprocesar`.
- **Versionado:** `data/manifests/vision_splits.csv`, `data/manifests/vision_auditoria.json` y
  `data/processed/vision/224/` (7 276 imágenes de 224 × 224 en JPEG de calidad 90, 128 MB).
- **Hallazgos de la auditoría:** 10 archivos corruptos excluidos; 113 fotos con rotación EXIF; cuatro orígenes con
  convenciones de nombre distintas; solo cerca del 6 % de las imágenes coincide con la descripción oficial
  (fotos de celular en vehículos de Dhaka, 2024). Detalle en `transport_ai/vision/README.md` y en el blog.
