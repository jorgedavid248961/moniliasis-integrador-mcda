# Datos

Los datos no se versionan en este repositorio. Se obtienen de sus fuentes originales.

## Imágenes

| Conjunto | Modalidad | Imágenes | Instancias | Captura | Registro |
|---|---|---|---|---|---|
| MCM DataSet | RE (≈ 725 nm) | 441 | 663 | MAPIR Survey3N, febrero de 2026, Antioquia y Santander | https://zenodo.org/records/20836148 |
| MCM DataSet | RGN (550/660/850 nm) | 591 | 1.025 | MAPIR Survey3N, febrero de 2026, Antioquia y Santander | https://zenodo.org/records/20836148 |
| CocoaMoniliaDataSet | RGB | 1.950 (tras preparación) | 2.120 | Celulares y tabletas, 2024–2025, Santander y Antioquia | https://zenodo.org/records/17716661 |

Los dos conjuntos no están emparejados: no son las mismas mazorcas ni capturas simultáneas.

Organización esperada:

```text
data/raw/
├── MCM/RE/{images,labels}/{train,valid,test}/
├── MCM/RGN/{images,labels}/{train,valid,test}/
└── yolo_RGB/{images,labels}/{train,valid,test}/   # generado con src/dl/experimentos/preparar_dataset_RGB_yolo.py
```

Preparación:

- Partición 70/15/15 por imagen, estratificada por clase. En RGB, las imágenes idénticas (mismo hash) se asignan a una sola partición; un control MD5 no encontró duplicados exactos entre particiones en ninguna modalidad.
- La partición es por imagen y no por mazorca: fotos de una misma mazorca desde distintos ángulos pueden quedar en particiones distintas. Es una limitación conocida.
- Aumento offline solo en el entrenamiento de RE y RGN y solo en las clases enfermas.
- En RGB se descartan 39 cajas de una categoría no documentada (identificador 4).

## Series de tiempo

| Fuente | Contenido | Resolución |
|---|---|---|
| Agronet, Evaluaciones Agropecuarias Municipales (EVA) | Área, producción y rendimiento de cacao por municipio | Anual |
| FAOSTAT / Our World in Data | Producción por país | Anual |
| ICCO | Precio internacional del cacao | Mensual |
| Fedecacao | Franja de precios del Fondo de Estabilización | Diaria |
| Clima (por definir) | Temperatura, precipitación, humedad relativa | Diaria o mensual |

Las series limpias usadas en el análisis ya están en `data/series/`:

| Archivo | Fuente | Rango |
|---|---|---|
| `precip_mensual_ideam_aeropuerto_yariguies_1972_2025.csv` | IDEAM, estación Aeropuerto Yariguíes (07°01' N, 73°48' O, 126 m). 2021–2025 preliminares | 1972–2025, mensual |
| `produccion_cacao_nacional_mensual_fedecacao_1982_2017.csv` | Fedecacao vía Agronet. 2017 es una desagregación sintética del total anual: se excluye | 1982–2017, mensual |
| `precio_cacao_internacional_mensual_fred_imf.csv` | FMI, serie FRED `PCOCOUSDM` | 1992–2026, mensual |
| `clima_mensual_yariguies_1981_2025.csv` | ERA5, ERA5-Land y NASA POWER | 1981–2025, mensual |
| `normales_ideam_aeropuerto_yariguies_1981_2010.csv`, `validacion_clima_vs_ideam.csv` | Normales del IDEAM y validación de las reanálisis | 1981–2010 |
| `eva_cacao_departamental_anual_2019_2024.csv` | Agronet / UPRA, EVA | 2019–2024, anual |
| `panel_mensual_analisis_1982_2016.csv` | Unión de las anteriores | 1982–2016, mensual |

## Condiciones de uso

- MCM DataSet y CocoaMoniliaDataSet: licencia CC BY 4.0; citar los registros de Zenodo.
- Agronet, FAOSTAT e IDEAM: datos abiertos de entidades públicas; citar la fuente.
- ICCO y Fedecacao: uso académico; citar la fuente y respetar sus términos de publicación.
