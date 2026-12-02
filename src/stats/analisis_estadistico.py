"""Análisis estadístico de la escala macro: clima, producción y precio del cacao.

Reproduce todas las cifras de la presentación (diapositivas 5 a 9) y del documento final.

Entradas (carpeta --datos):
    panel_mensual_analisis_1982_2016.csv
    precip_mensual_ideam_aeropuerto_yariguies_1972_2025.csv
    precio_cacao_internacional_mensual_fred_imf.csv
Salidas (carpeta --out): resultados.json y CSV de apoyo para las gráficas.

Uso:
    python src/stats/analisis_estadistico.py --datos data/series --out results/stats
"""
import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")


def zscore_por_mes(s: pd.Series, mes: pd.Series) -> pd.Series:
    """Anomalía estandarizada: (valor - media del mes) / desviación del mes."""
    g = s.groupby(mes)
    return (s - g.transform("mean")) / g.transform("std")


def diebold_mariano(e1, e2):
    """Prueba de igual precisión predictiva con pérdida cuadrática (horizonte 1)."""
    d = np.square(e1) - np.square(e2)
    stat = d.mean() / np.sqrt(d.var(ddof=1) / len(d))
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


ORDEN, ORDEN_EST = (1, 0, 1), (1, 0, 1, 12)  # elegido por BIC en 1972-2015 (ver seleccion_sarima.csv)


def sarima(serie, orden=None, est=None):
    """SARIMA con constante sobre log(1 + lluvia); por defecto (1,0,1)(1,0,1)12."""
    return SARIMAX(serie, order=orden or ORDEN, seasonal_order=est or ORDEN_EST, trend="c",
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=200)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="data/series")
    ap.add_argument("--out", default="results/stats")
    a = ap.parse_args()
    datos, out = Path(a.datos), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = {}

    panel = pd.read_csv(datos / "panel_mensual_analisis_1982_2016.csv", parse_dates=["fecha"])
    lluvia = pd.read_csv(datos / "precip_mensual_ideam_aeropuerto_yariguies_1972_2025.csv", parse_dates=["fecha"])
    precio = pd.read_csv(datos / "precio_cacao_internacional_mensual_fred_imf.csv", parse_dates=["fecha"])

    # ------------------------------------------------------------------ 1. EDA
    lluvia["mes"] = lluvia.fecha.dt.month
    clim_lluvia = lluvia[(lluvia.fecha.dt.year >= 1982) & (lluvia.fecha.dt.year <= 2016)].groupby("mes").precip_mm_ideam.mean()
    clim_prod = panel.groupby("mes").produccion_t.mean()
    estacional = pd.DataFrame({"mes": range(1, 13),
                               "produccion_pct_media": (clim_prod / clim_prod.mean() * 100).round(1).values,
                               "lluvia_pct_media": (clim_lluvia / clim_lluvia.mean() * 100).round(1).values,
                               "lluvia_mm": clim_lluvia.round(1).values})
    estacional.to_csv(out / "patron_estacional.csv", index=False)
    R["correlacion_niveles_mismo_mes"] = float(panel.produccion_t.corr(panel.precip_mm_ideam))
    corr_estacional = {k: float(np.corrcoef(estacional.produccion_pct_media, np.roll(estacional.lluvia_pct_media, k))[0, 1]) for k in range(0, 4)}
    R["correlacion_climatologias_por_rezago"] = corr_estacional

    y = np.log(panel.produccion_t)
    R["adf_log_produccion_p"] = float(adfuller(y, regression="ct", autolag="AIC")[1])
    R["kpss_log_produccion_p"] = float(kpss(y, regression="ct", nlags="auto")[1])
    R["adf_lluvia_p"] = float(adfuller(lluvia.precip_mm_ideam, autolag="AIC")[1])

    # ------------------------------------------------- 2. Anomalías y rezagos
    X = pd.get_dummies(panel.fecha.dt.month, prefix="m", drop_first=True).astype(float)
    X["t"] = np.arange(len(panel))
    X["t2"] = X.t ** 2
    fit_te = sm.OLS(y, sm.add_constant(X)).fit()
    panel["anom_prod"] = fit_te.resid
    R["r2_tendencia_estacionalidad"] = float(fit_te.rsquared)
    R["acf1_anomalia_produccion"] = float(panel.anom_prod.autocorr(1))

    lluvia["z"] = zscore_por_mes(lluvia.precip_mm_ideam, lluvia.mes)
    zfull = lluvia.set_index("fecha").z
    rez = lambda k: zfull.shift(k).reindex(panel.fecha).values
    n = len(panel)
    banda = 1.96 / np.sqrt(n)
    ccf = [float(np.corrcoef(panel.anom_prod, rez(k))[0, 1]) for k in range(13)]
    ar = AutoReg(zfull.values, lags=2).fit()
    phi = ar.params[1:]
    filtro = lambda s: s - phi[0] * s.shift(1) - phi[1] * s.shift(2)
    zpw = filtro(zfull)
    apw = filtro(panel.set_index("fecha").anom_prod)
    ccf_pw = [float(apw.corr(zpw.shift(k).reindex(apw.index))) for k in range(13)]
    pd.DataFrame({"rezago_meses": range(13), "ccf": np.round(ccf, 4), "ccf_preblanqueada": np.round(ccf_pw, 4),
                  "banda_95": round(banda, 4)}).to_csv(out / "correlacion_cruzada.csv", index=False)
    R["ccf"] = ccf
    R["ccf_preblanqueada"] = ccf_pw
    R["banda_95"] = banda
    ventana = pd.Series(sum(rez(k) for k in range(2, 7)) / 5)
    R["corr_ventana_biologica_2_6"] = float(panel.anom_prod.corr(ventana))

    # ---------------------------------------- 3. Regresión y origen móvil
    panel["ly"] = y
    panel["ly1"] = panel.ly.shift(1)
    panel["z_t10"] = rez(10)
    panel["z_2_6"] = ventana.values
    D = pd.get_dummies(panel.fecha.dt.month, prefix="m", drop_first=True).astype(float)
    base = pd.concat([panel[["ly1"]].assign(t=np.arange(n)), D], axis=1)
    modelos = {"A_estacional_AR": base, "B_lluvia_2_6": base.assign(z_2_6=panel.z_2_6),
               "C_lluvia_t10": base.assign(z_t10=panel.z_t10)}
    for k in ["z_t10", "z_2_6"]:
        m = sm.OLS(panel.ly[1:], sm.add_constant(base.assign(**{k: panel[k]}).iloc[1:])).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        R[f"coef_{k}"] = float(m.params[k])
        R[f"p_hac_{k}"] = float(m.pvalues[k])
        if k == "z_t10":
            R["ljungbox_resid_lag12_p"] = float(acorr_ljungbox(m.resid, lags=[12]).lb_pvalue.iloc[0])
    inicio = int(np.where(panel.fecha == "2008-01-01")[0][0])
    errores = {k: [] for k in modelos}
    e_ingenuo = []
    for t in range(inicio, n):
        for k, Xk in modelos.items():
            m = sm.OLS(panel.ly.iloc[1:t], sm.add_constant(Xk.iloc[1:t])).fit()
            pred = m.predict(sm.add_constant(Xk, has_constant="add").iloc[[t]]).iloc[0]
            errores[k].append(panel.ly.iloc[t] - pred)
        e_ingenuo.append(panel.ly.iloc[t] - panel.ly.iloc[t - 12])
    R["origen_movil_n"] = len(e_ingenuo)
    R["rmse_ingenuo_estacional"] = rmse(e_ingenuo)
    R["rmse"] = {k: rmse(v) for k, v in errores.items()}
    R["dm_A_vs_B"] = diebold_mariano(errores["A_estacional_AR"], errores["B_lluvia_2_6"])
    R["dm_A_vs_C"] = diebold_mariano(errores["A_estacional_AR"], errores["C_lluvia_t10"])
    anual = panel.assign(anio=panel.fecha.dt.year).groupby("anio").produccion_t.sum()
    ll_anual = lluvia.assign(anio=lluvia.fecha.dt.year).groupby("anio").precip_mm_ideam.sum()
    dlp = np.log(anual).diff()
    R["corr_anual_dlogprod_lluvia_anio_previo"] = float(dlp.corr(ll_anual.shift(1).reindex(dlp.index)))

    # --------------------------------------------------------- 4. GARCH
    r = 100 * np.log(precio.set_index("fecha").precio_usd_t).diff().dropna()
    R["adf_log_precio_p"] = float(adfuller(np.log(precio.precio_usd_t))[1])
    R["adf_retornos_p"] = float(adfuller(r)[1])
    R["arch_lm12_p"] = float(het_arch(r - r.mean(), nlags=12)[1])
    g = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    gn = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
    R["garch_t"] = {k: float(v) for k, v in g.params.items()}
    R["garch_t_pvalues"] = {k: float(v) for k, v in g.pvalues.items()}
    R["garch_persistencia"] = float(g.params["alpha[1]"] + g.params["beta[1]"])
    R["arch_lm_residuos_p"] = float(het_arch(g.std_resid.dropna(), nlags=12)[1])
    R["aic_garch_t"], R["aic_garch_normal"] = float(g.aic), float(gn.aic)
    vol = g.conditional_volatility
    R["vol_media_1993_2022"] = float(vol[:"2022"].mean())
    R["vol_media_2024_2025"] = float(vol["2024":"2025"].mean())
    R["vol_max"] = float(vol.max())
    R["vol_max_fecha"] = str(vol.idxmax().date())
    pd.DataFrame({"fecha": vol.index, "precio_usd_t": precio.set_index("fecha").precio_usd_t.reindex(vol.index).values,
                  "retorno_pct": r.values, "vol_condicional_pct": vol.values}).round(3).to_csv(out / "garch_mensual.csv", index=False)

    # ------------------------------------------- 5. SARIMA de la lluvia
    s = lluvia.set_index("fecha").precip_mm_ideam.asfreq("MS")
    ls = np.log1p(s)
    test_ini = pd.Timestamp("2016-01-01")
    # selección del orden por BIC solo con datos previos a la evaluación (sin fuga)
    sel = []
    for p_, q_, P_, Q_ in itertools.product([0, 1, 2], [0, 1], [0, 1], [0, 1]):
        if P_ == 0 and Q_ == 0:
            continue
        m = sarima(ls[:test_ini - pd.offsets.MonthBegin(1)], (p_, 0, q_), (P_, 0, Q_, 12))
        sel.append({"orden": f"({p_},0,{q_})({P_},0,{Q_})12", "aic": m.aic, "bic": m.bic,
                    "ljungbox12_p": float(acorr_ljungbox(m.resid[25:], lags=[12]).lb_pvalue.iloc[0])})
    sel = pd.DataFrame(sel).sort_values("bic").round(3)
    sel.to_csv(out / "seleccion_sarima.csv", index=False)
    R["sarima_orden_bic"] = sel.iloc[0]["orden"]
    e_sar, e_clim, e_ing = [], [], []
    ajuste = None
    for t in s[test_ini:].index:
        tr = ls[:t - pd.offsets.MonthBegin(1)]
        if ajuste is None or t.month == 1:  # se reestima cada enero y se filtra mes a mes
            ajuste = sarima(tr)
        else:
            ajuste = ajuste.append(tr.iloc[[-1]], refit=False)
        f = np.expm1(ajuste.forecast(1).iloc[0])
        hist = s[:t - pd.offsets.MonthBegin(1)]
        clim = hist[hist.index.month == t.month].mean()
        e_sar.append(s[t] - f)
        e_clim.append(s[t] - clim)
        e_ing.append(s[t] - s[t - pd.DateOffset(years=1)])
    R["sarima_lluvia_n"] = len(e_sar)
    R["rmse_lluvia"] = {"sarima": rmse(e_sar), "climatologia": rmse(e_clim), "ingenuo_estacional": rmse(e_ing)}
    R["dm_lluvia_clim_vs_sarima"] = diebold_mariano(e_clim, e_sar)
    final = sarima(ls[:"2024-12-01"])
    fc = final.get_forecast(12)
    ci = fc.conf_int(alpha=0.2)
    p75 = s[:"2024-12-01"].groupby(s[:"2024-12-01"].index.month).quantile(0.75)
    pron = pd.DataFrame({"fecha": fc.predicted_mean.index, "observado_mm": s["2025"].values,
                         "pronostico_mm": np.expm1(fc.predicted_mean.values), "ic80_inf": np.expm1(ci.iloc[:, 0].values),
                         "ic80_sup": np.expm1(ci.iloc[:, 1].values),
                         "climatologia_mm": s[:"2024-12-01"].groupby(s[:"2024-12-01"].index.month).mean().values,
                         "p75_historico_mm": p75.values})
    pron["alerta_observada"] = pron.observado_mm > pron.p75_historico_mm
    pron.round(1).to_csv(out / "pronostico_lluvia_2025.csv", index=False)
    R["sarima_ljungbox_lag12_p"] = float(acorr_ljungbox(final.resid[25:], lags=[12]).lb_pvalue.iloc[0])  # sin los 2 primeros años de arranque del filtro
    R["cobertura_ic80_2025"] = float(((pron.observado_mm >= pron.ic80_inf) & (pron.observado_mm <= pron.ic80_sup)).mean())

    (out / "resultados.json").write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(R, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
