"""Descarga las series climáticas y de precio usadas en el componente de Estadística Avanzada.

Fuentes (sin clave de API):
  - Open-Meteo Historical API: ERA5 (precipitación) y ERA5-Land (humedad relativa y temperatura).
  - NASA POWER (MERRA-2): precipitación, humedad y temperatura (solo como comparación).
  - FRED / FMI: precio internacional del cacao (PCOCOUSDM), mensual.

Uso:
    python descargar_datos.py --out datos_limpios

Punto de referencia: Granja Yariguíes (Barrancabermeja, Santander), aproximado a 7,00° N, 73,80° O.
A la resolución de ERA5 (~25 km) y NASA POWER (~50 km) la granja y el casco de Barrancabermeja caen
en la misma celda; si se dispone del GPS exacto de la granja, cambiar LAT y LON.
"""
import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 7.00, -73.80
START, END = 1981, 2025


def era5_mensual() -> pd.DataFrame:
    """Agrega a mes los datos diarios de Open-Meteo, en bloques de 5 años (el servidor rechaza consultas largas)."""
    frames = []
    for y0 in range(START, END + 1, 5):
        y1 = min(y0 + 4, END)
        base = "https://archive-api.open-meteo.com/v1/archive"
        common = dict(latitude=LAT, longitude=LON, start_date=f"{y0}-01-01", end_date=f"{y1}-12-31",
                      timezone="America/Bogota")
        p = requests.get(base, params={**common, "daily": "precipitation_sum", "models": "era5"}, timeout=120).json()
        h = requests.get(base, params={**common, "daily": "relative_humidity_2m_mean,temperature_2m_mean",
                                       "models": "era5_land"}, timeout=120).json()
        d = pd.DataFrame({"fecha": pd.to_datetime(p["daily"]["time"]),
                          "precip_mm_era5": p["daily"]["precipitation_sum"],
                          "hr_pct_era5land": h["daily"]["relative_humidity_2m_mean"],
                          "temp_c_era5land": h["daily"]["temperature_2m_mean"]})
        frames.append(d)
        time.sleep(1)
    d = pd.concat(frames)
    m = d.groupby(d.fecha.dt.to_period("M")).agg(precip_mm_era5=("precip_mm_era5", "sum"),
                                                  hr_pct_era5land=("hr_pct_era5land", "mean"),
                                                  temp_c_era5land=("temp_c_era5land", "mean"))
    m.index = m.index.to_timestamp()
    return m.round({"precip_mm_era5": 1, "hr_pct_era5land": 1, "temp_c_era5land": 2}).rename_axis("fecha").reset_index()


def nasa_power_mensual() -> pd.DataFrame:
    url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = dict(parameters="PRECTOTCORR,RH2M,T2M", community="AG", longitude=LON, latitude=LAT,
                  start=START, end=END, format="JSON")
    p = requests.get(url, params=params, timeout=120).json()["properties"]["parameter"]
    keys = [k for k in p["PRECTOTCORR"] if not k.endswith("13")]
    d = pd.DataFrame({"fecha": pd.to_datetime(keys, format="%Y%m"),
                      "precip_mm_dia": [p["PRECTOTCORR"][k] for k in keys],
                      "hr_pct_nasa": [p["RH2M"][k] for k in keys],
                      "temp_c_nasa": [p["T2M"][k] for k in keys]})
    d["precip_mm_nasa"] = (d.precip_mm_dia * d.fecha.dt.days_in_month).round(1)
    return d.drop(columns="precip_mm_dia")


def fred_cacao() -> pd.DataFrame:
    txt = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=PCOCOUSDM", timeout=60).text
    d = pd.read_csv(io.StringIO(txt))
    d.columns = ["fecha", "precio_usd_t"]
    d["fecha"] = pd.to_datetime(d.fecha)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datos_limpios")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    clima = era5_mensual().merge(nasa_power_mensual(), on="fecha")
    clima.to_csv(out / "clima_mensual_yariguies_1981_2025.csv", index=False)
    fred_cacao().to_csv(out / "precio_cacao_internacional_mensual_fred_imf.csv", index=False)
    print("Listo:", sorted(p.name for p in out.glob("*.csv")))


if __name__ == "__main__":
    main()
