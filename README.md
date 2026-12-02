# Moniliasis del cacao: detección multiespectral y contexto climático-económico

Proyecto Integrador II, Maestría en Ciencia de Datos y Analítica, Universidad EAFIT (2026-2).
Asignaturas: Aprendizaje Profundo (SI7011) y Métodos Estadísticos Avanzados (NM7003).

Autor: Jorge Alexander David Rodríguez


## Problema

La moniliasis del cacao (*Moniliophthora roreri*) causa pérdidas de entre el 30 % y el 90 % de la cosecha en zonas afectadas de América Latina. El tejido infectado permanece asintomático durante semanas y el diagnóstico en campo depende de la inspección visual, que llega tarde. El proyecto aborda el problema en dos escalas:

| Escala | Pregunta | Método |
|---|---|---|
| Fruto (micro) | ¿Qué mazorca está afectada y en qué estado? | Detección con YOLO11m en imágenes RE, RGN y RGB |
| Cultivo y mercado (macro) | ¿Cuándo son más favorables las condiciones climáticas y cómo se comportan la producción y el precio? | Series de tiempo: anomalías, correlación cruzada, regresión con rezagos, SARIMA y GARCH |

El alcance es predictivo y asociativo. No se afirma causalidad entre clima, enfermedad, producción y precio.

## Resultados de aprendizaje profundo

Detección de cuatro estados (Sana, Latente, Manchas, Esporulacion) con YOLO11m e hiperparámetros del `trial_20` (búsqueda Optuna en RE, transferidos sin cambios a RGN y RGB). Partición de prueba de cada conjunto; IC 95 % por bootstrap (2.000 réplicas por imagen).

| Modalidad | Conjunto | mAP50–95 (IC 95 %) | mAP50 | F1 | F1 Latente |
|---|---|---|---|---|---|
| RGB | CocoaMoniliaDataSet | 0,932 (0,902–0,957) | 0,941 | 0,894 | 0,863 |
| RGN | MCM DataSet | 0,900 (0,857–0,939) | 0,912 | 0,845 | 0,891 |
| RE | MCM DataSet | 0,818 (0,730–0,909) | 0,824 | 0,804 | 0,778 |

Solo la diferencia RGB − RE excluye el cero (IC 95 % de 0,017 a 0,206). Los conjuntos RGB y RE/RGN no están emparejados, por lo que las diferencias no pueden atribuirse solo a la banda espectral. Métricas por clase en [`results/`](results/).

## Resultados de estadística avanzada

Lluvia de la estación del IDEAM en el Aeropuerto Yariguíes (1972–2025), producción nacional mensual de Fedecacao (1982–2016) y precio internacional del FMI (1992–2026). Cifras en [`results/stats/resultados.json`](results/stats/resultados.json).

| Pregunta | Resultado |
|---|---|
| ¿La lluvia se asocia con la producción? | En niveles sí, pero es espurio: las dos series tienen dos picos al año. Con anomalías, nada en 0–7 meses; asociación negativa a 9–10 meses (r = −0,27; preblanqueada −0,24; banda ±0,10). |
| ¿Cuánto? | Un mes con lluvia 1 desviación estándar por encima de lo normal se asocia con 2,4 % menos producción 10 meses después (p HAC = 0,023). |
| ¿Mejora el pronóstico? | Poco: RMSE de 0,230 a 0,227 (−1,4 %), Diebold-Mariano p = 0,11. El modelo estacional sí mejora un 25 % al ingenuo. |
| ¿El precio tiene volatilidad condicional? | Sí: ARCH-LM p < 0,001; GARCH(1,1)-t con persistencia 0,94; volatilidad mensual de 5,8 % (1993–2022) a 12,7 % (2024–2025). |
| ¿Se puede pronosticar la lluvia? | El SARIMA no supera a la climatología (RMSE 125 frente a 125 mm, DM p = 0,96). La alerta útil es la anomalía observada, que anticipa el riesgo 9–10 meses. |

## Estructura del repositorio

```text
.
├── configs/                 # Datos YOLO por modalidad e hiperparámetros del trial_20
├── data/                    # series/: series de tiempo limpias; instrucciones para las imágenes
├── docs/                    # Arquitectura del sistema y decisiones de MLOps
├── notebooks/               # Análisis exploratorio y estadístico
├── results/                 # Métricas de detección, historiales de entrenamiento y results/stats/
├── src/
│   ├── dl/
│   │   ├── experimentos/    # Scripts originales: preparación RGB, Optuna, reentrenos, validación
│   │   ├── train.py         # Versión portable del entrenamiento (una GPU)
│   │   ├── evaluate.py      # Evaluación en prueba y métricas por clase (JSON)
│   │   ├── compare_bands.py # Resumen entre modalidades y semillas
│   │   └── predict.py       # Prototipo de inferencia por lotes
│   └── stats/               # descargar_datos.py y analisis_estadistico.py
├── requirements.txt
└── README.md
```

Los scripts de `src/dl/experimentos/` se ejecutaron en el servidor Hefesto de la universidad y conservan sus rutas absolutas originales. Los scripts de `src/dl/` son versiones portables con rutas relativas.

## Protocolo experimental

1. **Preparación:** partición 70/15/15 por imagen, estratificada por clase; control de duplicados por hash. Aumento offline (Albumentations) solo en entrenamiento y solo en las clases enfermas de RE y RGN. Sin aumentos de color (HSV = 0).
2. **Búsqueda de hiperparámetros:** Optuna en RE, 30 ensayos de 30 épocas sobre 14 hiperparámetros (`src/dl/experimentos/RE/entreno_RE_optuna.py`). La base del estudio no registró el valor objetivo (todos los ensayos figuran como podados), por lo que la búsqueda equivale a un muestreo aleatorio; la comparación se hizo con los `results.csv` de cada ensayo.
3. **Reentrenamiento:** siete ensayos a 150 épocas; `trial_20` obtuvo el mayor mAP50–95 en validación (0,922).
4. **Transferencia:** la configuración `trial_20` se aplicó sin cambios a RGN y RGB (150 épocas).
5. **Evaluación:** `best.pt` de cada modalidad sobre su partición de prueba, con IC por bootstrap.

Hardware: 8 × NVIDIA Tesla M10 (8 GB), Intel Xeon Gold 6138, 314 GiB de RAM; Ubuntu 22.04, Python 3.11, PyTorch 2.6.0, Ultralytics 8.4.

## Datos

- **MCM DataSet (RE y RGN):** https://zenodo.org/records/20836148 (CC BY 4.0).
- **CocoaMoniliaDataSet (RGB):** https://zenodo.org/records/17716661 (CC BY 4.0).
- **Series de tiempo (`data/series/`):** IDEAM (lluvia de estación), Fedecacao vía Agronet (producción), FMI vía FRED (precio), ERA5 y NASA POWER (reanálisis), EVA (contexto anual).

Ver [`data/README.md`](data/README.md) para la descarga, la organización de carpetas y las condiciones de uso.

## Reproducibilidad

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Entrenamiento con los hiperparámetros del trial_20 (una GPU)
python src/dl/train.py --data configs/data_re.yaml  --band RE  --seed 0
python src/dl/train.py --data configs/data_rgn.yaml --band RGN --seed 0
python src/dl/train.py --data configs/data_rgb.yaml --band RGB --seed 0

# Evaluación en prueba y comparación
python src/dl/evaluate.py --weights runs/RE_s0/weights/best.pt --data configs/data_re.yaml --band RE
python src/dl/compare_bands.py --metrics-dir results/metrics

# Inferencia sobre imágenes nuevas
python src/dl/predict.py --weights runs/RGN_s0/weights/best.pt --source ruta/a/imagenes

# Estadística (no requiere GPU; ~3 minutos)
python src/stats/analisis_estadistico.py --datos data/series --out results/stats
```

Con una sola GPU el lote de 64 puede no caber en memoria; reducir `batch` en `configs/train_default.yaml` cambia la dinámica de entrenamiento respecto a las corridas reportadas.

## Sistemas de aprendizaje automático (MLOps)

| Componente | Implementación actual | Siguiente paso |
|---|---|---|
| Versionado de datos | Ambos conjuntos publicados en Zenodo con DOI y licencia CC BY 4.0 | DVC para las series derivadas |
| Seguimiento de experimentos | Estudio Optuna en SQLite; `args.yaml` y `results.csv` por corrida | MLflow |
| Pipeline | Preparar → buscar → reentrenar → evaluar, con scripts parametrizados | Orquestación y CI |
| Despliegue | Inferencia por lotes con `predict.py` (CSV + imágenes anotadas) | API (FastAPI) e inferencia en el borde |
| Monitoreo | Métricas por clase y análisis de errores | Deriva por finca, clon, cámara e iluminación |

Detalle en [`docs/arquitectura_mlops.md`](docs/arquitectura_mlops.md).
