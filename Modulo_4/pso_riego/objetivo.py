"""
Función objetivo para la ubicación de K sensores.

Representación (espacio de búsqueda)
------------------------------------
Una solución es un vector real de dimensión 2K:

    x = [x_1, y_1, x_2, y_2, ..., x_K, y_K]      (metros)

acotado al rectángulo envolvente del campo. El espacio de estados es por
tanto continuo, R^(2K), y cada partícula del enjambre es una configuración
completa de sensores.

Costo (a minimizar, cada término normalizado ≈ [0, 1])
-----------------------------------------------------
J(x) = a·C_cob + b·C_rep + c·C_cul + d·C_red + e·C_fuera

* C_cob  – cobertura ponderada: falta de cobertura de cada celda,
           1 − exp(−(d_min/R)²), ponderada por el mapa de importancia
           (estrés hídrico, salinidad, microrrelieve, variabilidad, erosión,
           materia orgánica, temperatura).
* C_rep  – representatividad: error (RMSE ponderado) al reconstruir el mapa
           de humedad sólo con las lecturas de los sensores (interpolación IDW),
           normalizado por la desviación estándar de la humedad. Captura la
           variabilidad espacial de la humedad.
* C_cul  – representación de cultivos: cada cultivo con ≥ 5 % del área debe
           tener un mínimo de sensores proporcional a su superficie.
* C_red  – redundancia: penaliza sensores a menos de ``d_min`` entre sí.
* C_fuera– penaliza sensores fuera del campo (campos no rectangulares).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .terreno import Campo, PARAMETROS_CULTIVO

PESOS_OBJETIVO = dict(cobertura=0.40, representatividad=0.35, cultivos=0.15, redundancia=0.10, fuera=1.0)


class ProblemaSensores:
    """Encapsula el campo, K, el radio de influencia y la función de costo."""

    def __init__(self, campo: Campo, n_sensores: int, radio: float | None = None,
                 pesos: dict | None = None, d_min: float | None = None, max_celdas: int | None = 2500,
                 semilla: int = 0):
        self.campo = campo
        self.K = int(n_sensores)
        self.dim = 2 * self.K
        self.pesos = {**PESOS_OBJETIVO, **(pesos or {})}
        if not campo.derivados:
            campo.calcular_derivados()

        # Radio de influencia por defecto: radio de un círculo de área A/K
        area_m2 = campo.area_ha * 1e4
        self.radio = float(radio) if radio else float(np.sqrt(area_m2 / (np.pi * self.K)))
        self.d_min = float(d_min) if d_min else self.radio

        celdas = campo.celdas()
        m = campo.mascara
        w = campo.derivados["importancia"][m]
        theta = campo.humedad[m]
        cult = campo.cultivo[m]
        # Submuestreo opcional para acelerar en mallas muy finas
        if max_celdas and len(celdas) > max_celdas:
            rng = np.random.default_rng(semilla)
            sel = rng.choice(len(celdas), max_celdas, replace=False)
            celdas, w, theta, cult = celdas[sel], w[sel], theta[sel], cult[sel]
        self.celdas, self.w, self.theta, self.cult_celdas = celdas, w, theta, cult
        self._c2 = (celdas ** 2).sum(-1)
        self.w_sum = w.sum()
        mu = np.sum(w * theta) / self.w_sum
        self.sigma_theta = float(np.sqrt(np.sum(w * (theta - mu) ** 2) / self.w_sum)) + 1e-9
        self.eps_idw = (0.5 * (campo.dx + campo.dy) / 2) ** 2
        self._arbol = cKDTree(campo.celdas())

        # Requerimiento mínimo de sensores por cultivo
        self.req_cultivo = {}
        for c in PARAMETROS_CULTIVO:
            frac = float(np.mean(campo.cultivo[m] == c))
            if frac >= 0.05:
                self.req_cultivo[c] = max(1, int(np.floor(0.6 * self.K * frac)))
        self.req_total = max(1, sum(self.req_cultivo.values()))

        x0, x1, y0, y1 = campo.limites
        self.lb = np.tile([x0, y0], self.K)
        self.ub = np.tile([x1, y1], self.K)
        self.n_evaluaciones = 0

    # ------------------------------------------------------------------
    def limites(self):
        return self.lb.copy(), self.ub.copy()

    def _componentes(self, X):
        X = np.atleast_2d(X)
        P = X.shape[0]
        S = X.reshape(P, self.K, 2)
        campo = self.campo

        # Distancias sensor–celda (P, K, N)
        # |s − c|² = |s|² + |c|² − 2 s·c   (evita crear el tensor (P,K,N,2))
        D2 = ((S ** 2).sum(-1)[:, :, None] + self._c2[None, None, :]
              - 2.0 * np.einsum("pkd,nd->pkn", S, self.celdas))
        D2 = np.maximum(D2, 0.0)
        dmin2 = D2.min(axis=1)                                   # (P, N)

        # 1) Cobertura ponderada (suave)
        falta = 1.0 - np.exp(-dmin2 / self.radio ** 2)
        c_cob = (falta * self.w).sum(axis=1) / self.w_sum

        # 2) Representatividad: reconstrucción IDW de la humedad
        flat = S.reshape(-1, 2)
        theta_s = campo.valor_en(campo.humedad, flat).reshape(P, self.K)
        Wt = 1.0 / (D2 + self.eps_idw)
        theta_hat = np.einsum("pkn,pk->pn", Wt, theta_s) / Wt.sum(axis=1)
        rmse = np.sqrt(((theta_hat - self.theta[None, :]) ** 2 * self.w).sum(axis=1) / self.w_sum)
        c_rep = np.minimum(rmse / self.sigma_theta, 1.5) / 1.5

        # 3) Cultivos representados
        dentro = campo.dentro(flat).reshape(P, self.K)
        cult_s = np.where(dentro, campo.valor_en(campo.cultivo, flat).reshape(P, self.K), -1)
        deficit = np.zeros(P)
        for c, req in self.req_cultivo.items():
            deficit += np.maximum(req - (cult_s == c).sum(axis=1), 0)
        c_cul = deficit / self.req_total

        # 4) Redundancia (pares de sensores demasiado cercanos)
        dd = np.linalg.norm(S[:, :, None, :] - S[:, None, :, :], axis=-1)
        iu = np.triu_indices(self.K, 1)
        solape = np.maximum(1.0 - dd[:, iu[0], iu[1]] / self.d_min, 0.0) ** 2
        c_red = solape.sum(axis=1) / self.K

        # 5) Fuera del campo
        dist_fuera, _ = self._arbol.query(flat)
        dist_fuera = dist_fuera.reshape(P, self.K)
        c_fuera = np.where(dentro, 0.0, 1.0 + np.minimum(dist_fuera / self.radio, 1.0)).mean(axis=1)

        # Métrica interpretable: % de importancia a ≤ R de un sensor
        cob_dura = ((dmin2 <= self.radio ** 2) * self.w).sum(axis=1) / self.w_sum

        return dict(cobertura=c_cob, representatividad=c_rep, cultivos=c_cul,
                    redundancia=c_red, fuera=c_fuera, cobertura_R=cob_dura,
                    nrmse_humedad=rmse / self.sigma_theta, rmse_humedad=rmse)

    def __call__(self, X):
        """Costo para un enjambre (P, 2K) → (P,). Firma compatible con PySwarms."""
        comp = self._componentes(X)
        self.n_evaluaciones += np.atleast_2d(X).shape[0]
        return sum(self.pesos[k] * comp[k] for k in ("cobertura", "representatividad", "cultivos", "redundancia", "fuera"))

    def detalle(self, x):
        """Diccionario con costo total y cada componente para una sola solución."""
        comp = {k: float(v[0]) for k, v in self._componentes(np.atleast_2d(x)).items()}
        comp["costo"] = float(sum(self.pesos[k] * comp[k] for k in
                                  ("cobertura", "representatividad", "cultivos", "redundancia", "fuera")))
        return comp

    def sensores(self, x):
        return np.asarray(x).reshape(self.K, 2)

    def muestrear_en_campo(self, n, rng):
        """n soluciones aleatorias con todos los sensores dentro del campo."""
        celdas = self.campo.celdas()
        idx = rng.integers(0, len(celdas), size=(n, self.K))
        jitter = (rng.random((n, self.K, 2)) - 0.5) * np.array([self.campo.dx, self.campo.dy])
        return (celdas[idx] + jitter).reshape(n, self.dim)
