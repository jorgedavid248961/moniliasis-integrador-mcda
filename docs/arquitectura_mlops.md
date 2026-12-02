# Arquitectura del sistema y decisiones de MLOps

## Flujo propuesto

```mermaid
flowchart LR
    A[Series de clima<br/>temperatura, lluvia, humedad] --> B[Modelo temporal<br/>SARIMA / SARIMAX]
    B --> C{¿Ventana de<br/>riesgo alto?}
    C -- sí --> D[Captura en campo<br/>cámara multiespectral RE/RGN]
    D --> E[Inferencia YOLO<br/>en el borde o por lotes]
    E --> F[Mapa de frutos afectados<br/>y su estado]
    F --> G[Decisión de manejo<br/>remoción de frutos]
    H[Precio: GARCH] --> I[Exposición económica<br/>por escenarios]
    F --> I
```

La integración entre las dos escalas se hace por escenarios y alertas, no con un modelo conjunto imagen-clima: el dataset de imágenes es de corte transversal.

## Componentes

| Etapa | Decisión | Justificación |
|---|---|---|
| Ingesta | Por lotes | Las imágenes llegan por campaña de captura y las series se actualizan de forma periódica; no hay necesidad de streaming |
| Procesamiento | Ultralytics DataLoader para imágenes; pandas para series | Partición agrupada por fruto; aumentación solo en entrenamiento |
| Entrenamiento | GPU del servidor de la universidad; semillas fijas | Reproducibilidad entre bandas y semillas |
| Almacenamiento | Datos en Zenodo (versión con identificador persistente); pesos y métricas por corrida | Trazabilidad de cada resultado reportado |
| Despliegue | Inferencia por lotes (`src/dl/predict.py`) | Prototipo ejecutable; latencia no crítica para una decisión semanal de manejo |
| Aplicación | CSV de detecciones e imágenes anotadas | Consumible por un técnico o por un tablero |
| Monitoreo | Deriva por finca, clon, cámara e iluminación | Cambios de dominio esperados en campo |

## Trabajo futuro

- MLflow para el seguimiento de experimentos y registro de modelos.
- API con FastAPI y contenedor Docker.
- Inferencia en el borde (Raspberry Pi o Jetson) montada en un rover de inspección.
