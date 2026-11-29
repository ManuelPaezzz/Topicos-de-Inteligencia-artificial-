"""Pruebas unitarias y funcionales.  Ejecutar:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pso_riego import (PSO, ProblemaSensores, busqueda_aleatoria, campo_desde_csv, campo_sintetico,  # noqa: E402
                       colocacion_rejilla, kmedias_ponderado, simular_riego, ESCENARIOS)
from pso_riego.eficiencia import laminas  # noqa: E402
from pso_riego.terreno import ruta_datos_guasave  # noqa: E402


# ------------------------------------------------------------------ PSO genérico
def esfera(X):
    return (X ** 2).sum(1)


def rastrigin(X):
    return 10 * X.shape[1] + (X ** 2 - 10 * np.cos(2 * np.pi * X)).sum(1)


def test_pso_esfera_converge():
    d = 10
    r = PSO(30, d, (np.full(d, -5.0), np.full(d, 5.0)), semilla=0).optimize(esfera, iters=300)
    assert r.mejor_costo < 1e-6


def test_pso_rastrigin_mejora_mucho():
    d = 5
    lim = (np.full(d, -5.12), np.full(d, 5.12))
    r = PSO(40, d, lim, semilla=1).optimize(rastrigin, iters=400)
    azar = rastrigin(np.random.default_rng(1).uniform(-5.12, 5.12, (2000, d))).min()
    assert r.mejor_costo < 0.3 * azar


def test_pso_respeta_limites_y_es_monotono():
    d = 4
    lb, ub = np.zeros(d), np.ones(d)
    vistos = []

    def f(X):
        vistos.append(X.copy())
        return ((X - 2.0) ** 2).sum(1)  # óptimo fuera de la caja → empuja hacia la frontera

    r = PSO(20, d, (lb, ub), semilla=2).optimize(f, iters=50)
    todo = np.vstack(vistos)
    assert (todo >= lb - 1e-12).all() and (todo <= ub + 1e-12).all()
    assert np.all(np.diff(r.historial_costo) <= 1e-12)
    assert np.allclose(r.mejor_posicion, 1.0, atol=1e-3)


def test_pso_reproducible_con_semilla():
    lim = (np.full(3, -1.0), np.full(3, 1.0))
    a = PSO(10, 3, lim, semilla=7).optimize(esfera, iters=20).mejor_costo
    b = PSO(10, 3, lim, semilla=7).optimize(esfera, iters=20).mejor_costo
    assert a == b


def test_topologia_anillo_funciona():
    d = 6
    r = PSO(20, d, (np.full(d, -5.0), np.full(d, 5.0)), topologia="anillo", semilla=3).optimize(esfera, iters=300)
    assert r.mejor_costo < 1e-3


# ------------------------------------------------------------------ Terreno
@pytest.fixture(scope="module")
def guasave():
    return campo_desde_csv(ruta_datos_guasave(), resolucion=45)


def test_campo_guasave_rangos(guasave):
    m = guasave.mascara
    assert m.sum() > 500
    assert 10 <= guasave.elevacion[m].min() and guasave.elevacion[m].max() <= 50
    assert set(np.unique(guasave.cultivo[m])) == {0, 1, 2}
    assert 0.8 <= guasave.materia_organica[m].min() and guasave.materia_organica[m].max() <= 1.5
    assert (guasave.derivados["importancia"][m] >= 1.0).all()


@pytest.mark.parametrize("esc", list(ESCENARIOS))
def test_escenarios_se_generan(esc):
    c = campo_sintetico(esc, resolucion=30)
    assert c.mascara.any() and np.isfinite(c.derivados["importancia"][c.mascara]).all()


# ------------------------------------------------------------------ Función objetivo
@pytest.fixture(scope="module")
def problema(guasave):
    return ProblemaSensores(guasave, 8)


def test_dimension_y_limites(problema):
    lb, ub = problema.limites()
    assert problema.dim == 16 and lb.shape == ub.shape == (16,) and (ub > lb).all()


def test_componentes_en_rango(problema):
    X = problema.muestrear_en_campo(30, np.random.default_rng(0))
    comp = problema._componentes(X)
    for k in ("cobertura", "representatividad", "cultivos", "cobertura_R"):
        assert (comp[k] >= 0).all() and (comp[k] <= 1 + 1e-9).all()
    assert (comp["fuera"] == 0).all()


def test_sensores_agrupados_peor_que_dispersos(problema):
    c = problema.campo.celdas().mean(0)
    agrupado = np.tile(c, problema.K) + np.random.default_rng(0).normal(0, 50, problema.dim)
    disperso = colocacion_rejilla(problema)
    assert problema(agrupado[None])[0] > problema(disperso[None])[0]


def test_penalizacion_fuera_del_campo(problema):
    x = colocacion_rejilla(problema)
    malo = x.copy()
    malo[0:2] = problema.lb[0:2]  # esquina del rectángulo, fuera de la envolvente
    if problema.campo.dentro(malo[0:2][None])[0]:
        pytest.skip("la esquina cae dentro del campo")
    assert problema.detalle(malo)["fuera"] > 0


def test_penalizacion_cultivos(problema):
    celdas = problema.campo.celdas()
    cult = problema.campo.cultivo[problema.campo.mascara]
    solo_maiz = celdas[cult == 0][:problema.K]
    assert problema.detalle(solo_maiz.ravel())["cultivos"] > 0


def test_pso_supera_rejilla_y_aleatorio(problema):
    rng = np.random.default_rng(5)
    r = PSO(30, problema.dim, problema.limites(), semilla=5,
            init_pos=problema.muestrear_en_campo(30, rng)).optimize(problema, iters=80)
    assert r.mejor_costo < problema.detalle(colocacion_rejilla(problema))["costo"]
    assert r.mejor_costo < busqueda_aleatoria(problema, r.evaluaciones, rng)[0]
    x_km = kmedias_ponderado(problema, rng)
    assert problema.campo.dentro(x_km.reshape(-1, 2)).all()


# ------------------------------------------------------------------ Eficiencia
def test_informacion_perfecta_eficiencia_uno(guasave):
    """Si hubiera un sensor en cada celda, el riego sería ideal."""
    cel = guasave.celdas()
    r = simular_riego(guasave, cel, modo="zonas")
    assert r["indice_eficiencia_hidrica"] == pytest.approx(1.0)
    assert r["sobre_riego_m3"] == pytest.approx(0, abs=1e-6)


def test_laminas_no_negativas_y_crecen_con_sequia(guasave):
    m = guasave.mascara
    seco = laminas(guasave, guasave.humedad[m] - 5)
    normal = laminas(guasave, guasave.humedad[m])
    assert (normal >= 0).all() and (seco >= normal).all()


def test_metricas_consistentes(guasave, problema):
    r = simular_riego(guasave, problema.sensores(colocacion_rejilla(problema)))
    assert 0 <= r["eficiencia_aplicacion"] <= 1 and 0 <= r["adecuacion"] <= 1
    util = r["volumen_aplicado_m3"] - r["sobre_riego_m3"]
    assert util == pytest.approx(r["volumen_ideal_m3"] - r["deficit_m3"], rel=1e-9)
