"""
Optimización por Enjambre de Partículas (PSO).

Implementación propia en NumPy con la misma convención que PySwarms
(``options = {'c1', 'c2', 'w'}``, ``optimize(f, iters)`` donde ``f`` recibe
la matriz (n_particulas, dimensiones) y devuelve un vector de costos), de modo
que el proyecto funciona aunque PySwarms no esté instalado y los resultados
pueden contrastarse con ``optimizar_con_pyswarms``.

Ecuaciones (Kennedy & Eberhart, 1995; Shi & Eberhart, 1998):

    v_i ← w·v_i + c1·r1·(pbest_i − x_i) + c2·r2·(g_i − x_i)
    x_i ← x_i + v_i

* ``w`` decrece linealmente de ``w_max`` a ``w_min`` (exploración → explotación).
* ``g_i`` es el mejor global (topología estrella) o el mejor de los vecinos
  en un anillo (topología ``'anillo'``, más diversa).
* Velocidad limitada a ``vmax = fraccion_vmax · (ub − lb)``.
* Frontera: las partículas que salen se reflejan dentro de los límites y la
  componente de velocidad correspondiente se invierte y amortigua.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ResultadoPSO:
    mejor_costo: float
    mejor_posicion: np.ndarray
    historial_costo: list = field(default_factory=list)      # mejor global por iteración
    historial_media: list = field(default_factory=list)      # costo medio del enjambre
    historial_diversidad: list = field(default_factory=list) # dispersión media de partículas
    historial_posiciones: list = field(default_factory=list) # (opcional) gbest por iteración
    evaluaciones: int = 0
    tiempo_s: float = 0.0
    iteraciones: int = 0


class PSO:
    def __init__(self, n_particulas, dimensiones, limites, options=None, topologia="global",
                 k_vecinos=2, w_min=0.4, fraccion_vmax=0.2, semilla=None, init_pos=None):
        opts = dict(c1=1.5, c2=1.5, w=0.9)
        opts.update(options or {})
        self.c1, self.c2 = float(opts["c1"]), float(opts["c2"])
        self.w_max, self.w_min = float(opts["w"]), float(min(w_min, opts["w"]))
        self.n = int(n_particulas)
        self.d = int(dimensiones)
        self.lb, self.ub = (np.asarray(b, float) for b in limites)
        self.topologia = topologia
        self.k_vecinos = int(k_vecinos)
        self.vmax = fraccion_vmax * (self.ub - self.lb)
        self.rng = np.random.default_rng(semilla)
        self.init_pos = None if init_pos is None else np.asarray(init_pos, float)

    # ------------------------------------------------------------------
    def _mejor_vecindario(self, pbest, pcost):
        if self.topologia == "global":
            return np.broadcast_to(pbest[np.argmin(pcost)], pbest.shape)
        # Anillo: cada partícula ve a k vecinos a cada lado
        idx = np.arange(self.n)
        vecinos = np.stack([(idx + o) % self.n for o in range(-self.k_vecinos, self.k_vecinos + 1)], axis=1)
        mejor = vecinos[idx, np.argmin(pcost[vecinos], axis=1)]
        return pbest[mejor]

    def optimize(self, f, iters=200, tolerancia=1e-6, paciencia=None, guardar_posiciones=False, verbose=False):
        t0 = time.perf_counter()
        if self.init_pos is not None:
            x = self.init_pos.copy()
        else:
            x = self.lb + self.rng.random((self.n, self.d)) * (self.ub - self.lb)
        v = (self.rng.random((self.n, self.d)) - 0.5) * self.vmax
        costo = np.asarray(f(x), float)
        evals = self.n
        pbest, pcost = x.copy(), costo.copy()
        g = int(np.argmin(pcost))
        res = ResultadoPSO(float(pcost[g]), pbest[g].copy())
        sin_mejora = 0

        for t in range(iters):
            w = self.w_max - (self.w_max - self.w_min) * t / max(1, iters - 1)
            lbest = self._mejor_vecindario(pbest, pcost)
            r1 = self.rng.random((self.n, self.d))
            r2 = self.rng.random((self.n, self.d))
            v = w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (lbest - x)
            v = np.clip(v, -self.vmax, self.vmax)
            x = x + v

            # Frontera reflectante
            bajo, alto = x < self.lb, x > self.ub
            x = np.where(bajo, 2 * self.lb - x, x)
            x = np.where(alto, 2 * self.ub - x, x)
            x = np.clip(x, self.lb, self.ub)
            v = np.where(bajo | alto, -0.5 * v, v)

            costo = np.asarray(f(x), float)
            evals += self.n
            mejora = costo < pcost
            pbest[mejora], pcost[mejora] = x[mejora], costo[mejora]
            g = int(np.argmin(pcost))
            if pcost[g] < res.mejor_costo - tolerancia:
                sin_mejora = 0
            else:
                sin_mejora += 1
            if pcost[g] < res.mejor_costo:
                res.mejor_costo, res.mejor_posicion = float(pcost[g]), pbest[g].copy()

            res.historial_costo.append(res.mejor_costo)
            res.historial_media.append(float(costo.mean()))
            res.historial_diversidad.append(float(np.mean(np.linalg.norm(x - x.mean(0), axis=1))))
            if guardar_posiciones:
                res.historial_posiciones.append(res.mejor_posicion.copy())
            if verbose and (t % 25 == 0 or t == iters - 1):
                print(f"iter {t:4d}  mejor={res.mejor_costo:.5f}  media={costo.mean():.5f}  w={w:.3f}")
            if paciencia and sin_mejora >= paciencia:
                break

        res.evaluaciones = evals
        res.iteraciones = len(res.historial_costo)
        res.tiempo_s = time.perf_counter() - t0
        return res


def optimizar_con_pyswarms(problema, n_particulas=40, iters=200, options=None, semilla=None):
    """
    Resuelve el mismo problema con PySwarms (si está instalado).
    Devuelve (mejor_costo, mejor_posicion) o lanza ImportError.
    """
    import pyswarms as ps  # noqa: WPS433 (import opcional)

    if semilla is not None:
        np.random.seed(semilla)
    opt = ps.single.GlobalBestPSO(n_particles=n_particulas, dimensions=problema.dim,
                                  options=options or {"c1": 1.5, "c2": 1.5, "w": 0.7},
                                  bounds=problema.limites())
    costo, pos = opt.optimize(problema, iters=iters, verbose=False)
    return float(costo), np.asarray(pos)
