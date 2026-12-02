from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .terreno import PARAMETROS_CULTIVO


def _param(cultivo, clave):
    return np.vectorize(lambda c: PARAMETROS_CULTIVO[c][clave])(cultivo)


def laminas(campo, theta):
    m = campo.mascara
    cult = campo.cultivo[m]
    theta_obj = _param(cult, "theta_obj")
    zr = _param(cult, "zr")
    ec_u = _param(cult, "ec_umbral")
    lr = np.clip(0.05 + 0.04 * np.maximum(campo.salinidad[m] - ec_u, 0), 0.05, 0.30)
    ret = campo.derivados["retencion"][m]
    neta = np.maximum(theta_obj - theta, 0) / 100.0 * zr * 1000.0
    return neta / (ret * (1 - lr))


def zonas_por_sensor(campo, sensores):
    """Índice del sensor responsable de cada celda (preferencia: mismo cultivo)."""
    celdas = campo.celdas()
    cult_cel = campo.cultivo[campo.mascara]
    cult_sen = campo.valor_en(campo.cultivo, sensores)
    _, zona = cKDTree(sensores).query(celdas)
    for c in np.unique(cult_cel):
        sel_s = np.where(cult_sen == c)[0]
        if len(sel_s) == 0:
            continue
        sel_c = cult_cel == c
        _, j = cKDTree(sensores[sel_s]).query(celdas[sel_c])
        zona[sel_c] = sel_s[j]
    return zona


def _metricas(aplicada, ideal, area_celda_m2):
    a_m3 = aplicada / 1000.0 * area_celda_m2
    i_m3 = ideal / 1000.0 * area_celda_m2
    util = np.minimum(a_m3, i_m3)
    sobre = np.maximum(a_m3 - i_m3, 0).sum()
    deficit = np.maximum(i_m3 - a_m3, 0).sum()
    tot_i, tot_a = i_m3.sum(), a_m3.sum()
    estres = np.mean(aplicada < 0.8 * ideal - 1e-9) * 100
    return dict(
        volumen_aplicado_m3=float(tot_a), volumen_ideal_m3=float(tot_i),
        sobre_riego_m3=float(sobre), deficit_m3=float(deficit),
        eficiencia_aplicacion=float(util.sum() / tot_a) if tot_a > 0 else 1.0,
        adecuacion=float(util.sum() / tot_i) if tot_i > 0 else 1.0,
        indice_eficiencia_hidrica=float(1 - (sobre + deficit) / tot_i) if tot_i > 0 else 1.0,
        area_con_estres_pct=float(estres),
    )


def humedad_idw(campo, sensores, potencia=2.0):
    """Mapa de humedad (celdas de la máscara) interpolado desde los sensores."""
    celdas = campo.celdas()
    lectura = campo.valor_en(campo.humedad, sensores)
    d2 = ((celdas[:, None, :] - sensores[None, :, :]) ** 2).sum(-1)
    eps = (0.25 * (campo.dx + campo.dy)) ** 2
    w = 1.0 / (d2 + eps) ** (potencia / 2)
    return (w * lectura).sum(1) / w.sum(1)


def simular_riego(campo, sensores=None, modo="idw"):

    m = campo.mascara
    theta = campo.humedad[m]
    ideal = laminas(campo, theta)
    area = campo.dx * campo.dy
    if sensores is None:
        estimada = np.full_like(theta, theta.mean())
    else:
        sensores = np.asarray(sensores).reshape(-1, 2)
        if modo == "idw":
            estimada = humedad_idw(campo, sensores)
        elif modo == "zonas":
            lectura = campo.valor_en(campo.humedad, sensores)
            estimada = lectura[zonas_por_sensor(campo, sensores)]
        else:
            raise ValueError("modo debe ser 'idw' o 'zonas'")
    aplicada = laminas(campo, estimada)
    res = _metricas(aplicada, ideal, area)
    res["area_ha"] = campo.area_ha
    res["volumen_aplicado_m3_ha"] = res["volumen_aplicado_m3"] / campo.area_ha
    return res
