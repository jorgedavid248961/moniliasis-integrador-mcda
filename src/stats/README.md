# Módulo estadístico: clima, producción y precio del cacao

| Script | Qué hace |
|---|---|
| `descargar_datos.py` | Descarga las reanálisis (ERA5, ERA5-Land, NASA POWER) y el precio internacional (FRED). La serie del IDEAM y la de Fedecacao vienen de archivos oficiales (ver `data/README.md`). |
| `analisis_estadistico.py` | Reproduce todas las cifras de la presentación y del documento: exploración, estacionariedad, anomalías y correlación cruzada, regresión con rezagos, pronóstico con origen móvil, GARCH del precio y SARIMA de la lluvia. |

```bash
python src/stats/analisis_estadistico.py --datos data/series --out results/stats
```

Salidas en `results/stats/`: `resultados.json` (todas las cifras), `patron_estacional.csv`, `correlacion_cruzada.csv`, `garch_mensual.csv`, `pronostico_lluvia_2025.csv`.

## Método

1. **Exploración:** patrón estacional de producción y lluvia; ADF y KPSS.
2. **Anomalías:** producción sin tendencia ni estacionalidad (residuo de una regresión con tendencia cuadrática y dummies de mes); lluvia estandarizada por mes.
3. **Correlación cruzada** de anomalías para rezagos de 0 a 12 meses, con y sin preblanqueo AR(2).
4. **Regresión** estacional + AR(1) + lluvia rezagada, con errores HAC.
5. **Pronóstico con origen móvil** 2008–2016 (108 meses, un paso adelante) y prueba de Diebold-Mariano frente al modelo sin lluvia y al ingenuo estacional.
6. **Precio:** retornos logarítmicos, ARCH-LM y GARCH(1,1) con errores t.
7. **Lluvia:** SARIMA sobre log(1 + lluvia); orden (1,0,1)(1,0,1)₁₂ elegido por BIC con datos 1972–2015 (`seleccion_sarima.csv`) y origen móvil 2016–2025 frente a la climatología.

Alcance: asociación y capacidad predictiva, no causalidad. La producción es nacional y no mide la incidencia de la enfermedad.
