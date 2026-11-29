"""
Métodos de referencia para comparar contra PSO.

* colocacion_aleatoria – K sensores al azar dentro del campo (práctica sin criterio).
* busqueda_aleatoria   – mejor de N configuraciones aleatorias, con el MISMO
                         presupuesto de evaluaciones que PSO (control justo).
* colocacion_rejilla   – malla regular recortada al campo (práctica común).
* kmedias_ponderado    – centros de k-medias sobre las celdas ponderadas por
                         importancia (heurística de ingeniería fuerte).
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2


def colocacion_aleatoria(problema, rng):
    return problema.muestrear_en_campo(1, rng)[0]


def busqueda_aleatoria(problema, evaluaciones, rng, lote=200):
    mejor_c, mejor_x = np.inf, None
    hechas = 0
    while hechas < evaluaciones:
        n = min(lote, evaluaciones - hechas)
        X = problema.muestrear_en_campo(n, rng)
        c = problema(X)
        i = int(np.argmin(c))
        if c[i] < mejor_c:
            mejor_c, mejor_x = float(c[i]), X[i].copy()
        hechas += n
    return mejor_c, mejor_x


def colocacion_rejilla(problema):
    """Rejilla regular con K puntos dentro del campo (se ajusta el espaciado)."""
    campo, K = problema.campo, problema.K
    x0, x1, y0, y1 = campo.limites
    for n in range(int(np.ceil(np.sqrt(K))), 4 * K):
        ny = n
        nx = int(np.ceil(n * (x1 - x0) / (y1 - y0)))
        gx = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
        gy = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        GX, GY = np.meshgrid(gx, gy)
        pts = np.column_stack([GX.ravel(), GY.ravel()])
        pts = pts[campo.dentro(pts)]
        if len(pts) >= K:
            # Si sobran puntos, se toman K repartidos uniformemente
            idx = np.round(np.linspace(0, len(pts) - 1, K)).astype(int)
            return pts[idx].ravel()
    raise RuntimeError("No fue posible construir la rejilla")


def kmedias_ponderado(problema, rng, n_muestras=6000):
    """k-medias sobre celdas muestreadas con probabilidad ∝ importancia."""
    p = problema.w / problema.w.sum()
    idx = rng.choice(len(problema.celdas), size=n_muestras, p=p)
    pts = problema.celdas[idx]
    centros, _ = kmeans2(pts, problema.K, minit="++", seed=int(rng.integers(1 << 31)))
    # Asegurar que cada centro quede dentro del campo (proyección a la celda más cercana)
    fuera = ~problema.campo.dentro(centros)
    if fuera.any():
        _, j = problema._arbol.query(centros[fuera])
        centros[fuera] = problema.campo.celdas()[j]
    return centros.ravel()
