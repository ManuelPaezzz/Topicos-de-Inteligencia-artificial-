"""
Experimentos y pruebas funcionales del proyecto.

Uso:
    python run_experimentos.py            # completo (~5–10 min)
    python run_experimentos.py --rapido   # versión reducida (~1 min)

Genera ``resultados/resultados.json``, tablas CSV y figuras en
``resultados/figuras``.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter

from pso_riego import (PSO, ProblemaSensores, busqueda_aleatoria, campo_desde_csv, campo_sintetico,
                       colocacion_aleatoria, colocacion_rejilla, kmedias_ponderado, simular_riego, ESCENARIOS)
from pso_riego.eficiencia import humedad_idw
from pso_riego.terreno import PARAMETROS_CULTIVO, ruta_datos_guasave
from pso_riego import visual as V

RAIZ = Path(__file__).resolve().parent
SAL = RAIZ / "resultados"
FIG = SAL / "figuras"
METODOS = ["PSO", "k-medias ponderado", "Búsqueda aleatoria", "Rejilla regular", "Aleatorio"]


def correr_pso(problema, semilla, n_part=40, iters=200, **kw):
    rng = np.random.default_rng(semilla)
    opt = PSO(n_part, problema.dim, problema.limites(), semilla=semilla,
              init_pos=problema.muestrear_en_campo(n_part, rng), **kw)
    return opt.optimize(problema, iters=iters)


def evaluar(problema, campo, x):
    d = problema.detalle(x)
    r = simular_riego(campo, problema.sensores(x))
    return {**d, **r}


def comparar_metodos(campo, K, corridas, iters, n_part=40, radio=None, guardar_hist=False):
    """Ejecuta todos los métodos ``corridas`` veces; devuelve listas de métricas."""
    problema = ProblemaSensores(campo, K, radio=radio)
    res = {m: [] for m in METODOS}
    hist, mejores = [], {}
    x_rej = colocacion_rejilla(problema)
    for s in range(corridas):
        rng = np.random.default_rng(1000 + s)
        r = correr_pso(problema, s, n_part, iters)
        hist.append(r.historial_costo)
        sol = {
            "PSO": (r.mejor_posicion, r.tiempo_s),
            "k-medias ponderado": (kmedias_ponderado(problema, rng), None),
            "Búsqueda aleatoria": (busqueda_aleatoria(problema, r.evaluaciones, rng)[1], None),
            "Rejilla regular": (x_rej, None),
            "Aleatorio": (colocacion_aleatoria(problema, rng), None),
        }
        for m, (x, t) in sol.items():
            e = evaluar(problema, campo, x)
            e["tiempo_s"] = t
            e["x"] = np.asarray(x).tolist()
            res[m].append(e)
            if m not in mejores or e["costo"] < mejores[m][1]:
                mejores[m] = (np.asarray(x), e["costo"])
    uniforme = simular_riego(campo, None)
    return problema, res, uniforme, mejores, np.array(hist)


def resumen_metodos(res, claves):
    out = {}
    for m, lista in res.items():
        out[m] = {}
        for k in claves:
            v = np.array([e[k] for e in lista], float)
            out[m][k] = dict(media=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                             mejor=float(v.min()), peor=float(v.max()))
    return out


def wilcoxon(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a - b, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, alternative="less").pvalue)


def perturbar_humedad(campo, intensidad, semilla, secado=0.0):
    """Nueva 'fecha': misma estructura espacial + componente nueva + secado general."""
    c2 = copy.deepcopy(campo)
    rng = np.random.default_rng(semilla)
    m = campo.mascara
    z = gaussian_filter(rng.normal(size=campo.humedad.shape), 6)
    z = (z - z[m].mean()) / z[m].std()
    sd = campo.humedad[m].std()
    c2.humedad = np.clip((1 - intensidad) * campo.humedad + intensidad * (campo.humedad[m].mean() + sd * z)
                         - secado, 3, 50)
    c2.calcular_derivados()
    return c2


def guardar_csv(ruta, filas, campos):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def main(rapido=False):
    t_ini = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    R = {}
    corridas = 6 if rapido else 20
    iters = 80 if rapido else 200
    K = 12

    # ---------------------------------------------------------------- E1
    print("E1. Modelo del campo de Guasave")
    campo = campo_desde_csv(ruta_datos_guasave())
    R["campo_guasave"] = campo.resumen()
    V.figura_capas(campo, FIG / "01_capas_guasave.png")

    # ---------------------------------------------------------------- E2
    print("E2. PSO vs métodos de referencia (Guasave, K=12)")
    problema, res, uniforme, mejores, hist = comparar_metodos(campo, K, corridas, iters)
    claves = ["costo", "cobertura", "representatividad", "cultivos", "redundancia", "cobertura_R",
              "nrmse_humedad", "rmse_humedad", "indice_eficiencia_hidrica", "eficiencia_aplicacion",
              "adecuacion", "volumen_aplicado_m3", "sobre_riego_m3", "deficit_m3", "area_con_estres_pct"]
    R["E2"] = dict(K=K, radio_m=problema.radio, corridas=corridas, iteraciones=iters, particulas=40,
                   req_cultivo={PARAMETROS_CULTIVO[c]["nombre"]: v for c, v in problema.req_cultivo.items()},
                   resumen=resumen_metodos(res, claves), riego_uniforme=uniforme,
                   tiempo_pso_s=float(np.mean([e["tiempo_s"] for e in res["PSO"]])),
                   evaluaciones_pso=40 * (iters + 1))
    pv = {}
    for m in METODOS[1:]:
        pv[m] = dict(costo=wilcoxon([e["costo"] for e in res["PSO"]], [e["costo"] for e in res[m]]),
                     ieh=float(stats.wilcoxon([e["indice_eficiencia_hidrica"] for e in res[m]],
                                              [e["indice_eficiencia_hidrica"] for e in res["PSO"]],
                                              alternative="less").pvalue)
                     if not np.allclose([e["indice_eficiencia_hidrica"] for e in res[m]],
                                        [e["indice_eficiencia_hidrica"] for e in res["PSO"]]) else 1.0)
    R["E2"]["wilcoxon_p"] = pv
    filas = []
    for m in METODOS:
        for i, e in enumerate(res[m]):
            filas.append({"metodo": m, "corrida": i, **{k: e[k] for k in claves}})
    guardar_csv(SAL / "e2_comparacion_guasave.csv", filas, ["metodo", "corrida"] + claves)

    x_pso = mejores["PSO"][0]
    R["E2"]["mejor_pso"] = dict(costo=mejores["PSO"][1], sensores=[])
    lat0, lon0 = campo.muestras["lat0"], campo.muestras["lon0"]
    filas_s = []
    for i, (sx, sy) in enumerate(problema.sensores(x_pso)):
        lat = lat0 + sy / 110_540.0
        lon = lon0 + sx / (111_320.0 * np.cos(np.radians(lat0)))
        c = int(campo.valor_en(campo.cultivo, np.array([[sx, sy]]))[0])
        f = dict(sensor=i + 1, x_m=round(float(sx), 1), y_m=round(float(sy), 1), latitud=round(float(lat), 6),
                 longitud=round(float(lon), 6), cultivo=PARAMETROS_CULTIVO[c]["nombre"],
                 humedad=round(float(campo.valor_en(campo.humedad, np.array([[sx, sy]]))[0]), 1),
                 elevacion=round(float(campo.valor_en(campo.elevacion, np.array([[sx, sy]]))[0]), 1),
                 salinidad=round(float(campo.valor_en(campo.salinidad, np.array([[sx, sy]]))[0]), 2))
        filas_s.append(f)
    R["E2"]["mejor_pso"]["sensores"] = filas_s
    guardar_csv(SAL / "sensores_optimos_guasave.csv", filas_s, list(filas_s[0]))

    V.figura_solucion(campo, problema, {m: mejores[m] for m in ["PSO", "k-medias ponderado", "Rejilla regular"]},
                      FIG / "02_soluciones_guasave.png")
    V.figura_humedad_reconstruida(campo, problema.sensores(x_pso), humedad_idw(campo, problema.sensores(x_pso)),
                                  FIG / "03_humedad_reconstruida.png")
    V.figura_cajas({m: [e["costo"] for e in res[m]] for m in METODOS}, FIG / "04_costo_metodos.png",
                   "Costo J (menor es mejor)", f"Costo por método — {corridas} corridas, Guasave, K={K}")
    ieh = {m: [e["indice_eficiencia_hidrica"] for e in res[m]] for m in METODOS}
    V.figura_cajas(ieh, FIG / "05_ieh_metodos.png", "Índice de eficiencia hídrica (mayor es mejor)",
                   "Eficiencia del riego guiado por sensores")

    # ---------------------------------------------------------------- E3
    print("E3. Convergencia y topología")
    hist_anillo = [correr_pso(problema, 500 + s, 40, iters, topologia="anillo").historial_costo
                   for s in range(max(4, corridas // 2))]
    V.figura_convergencia({"Topología global (estrella)": hist, "Topología anillo (k=2)": np.array(hist_anillo)},
                          FIG / "06_convergencia.png")
    R["E3"] = dict(global_final=float(np.mean(hist[:, -1])), global_std=float(np.std(hist[:, -1])),
                   anillo_final=float(np.mean(np.array(hist_anillo)[:, -1])),
                   anillo_std=float(np.std(np.array(hist_anillo)[:, -1])),
                   iter_95_global=int(np.median([np.argmax(h <= h[-1] + 0.05 * (h[0] - h[-1])) for h in hist])) + 1)

    # ---------------------------------------------------------------- E4
    print("E4. Sensibilidad a los parámetros de PSO")
    configs = {
        "w 0.9→0.4, c1=c2=1.5 (base)": dict(options=dict(w=0.9, c1=1.5, c2=1.5)),
        "w = 0.7 constante": dict(options=dict(w=0.7, c1=1.5, c2=1.5), w_min=0.7),
        "w = 0.4 constante": dict(options=dict(w=0.4, c1=1.5, c2=1.5), w_min=0.4),
        "cognitivo c1=2.5, c2=0.5": dict(options=dict(w=0.9, c1=2.5, c2=0.5)),
        "social c1=0.5, c2=2.5": dict(options=dict(w=0.9, c1=0.5, c2=2.5)),
        "sin límite de velocidad": dict(options=dict(w=0.9, c1=1.5, c2=1.5), fraccion_vmax=1.0),
    }
    n_s = 4 if rapido else 8
    R["E4"] = {}
    for nombre, kw in configs.items():
        v = [correr_pso(problema, 2000 + s, 40, iters, **kw).mejor_costo for s in range(n_s)]
        R["E4"][nombre] = dict(media=float(np.mean(v)), std=float(np.std(v, ddof=1)), mejor=float(np.min(v)))
    presupuesto = 40 * iters
    R["E4_enjambre"] = {}
    for n_p in (10, 20, 40, 80):
        v = [correr_pso(problema, 3000 + s, n_p, presupuesto // n_p).mejor_costo for s in range(n_s)]
        R["E4_enjambre"][n_p] = dict(media=float(np.mean(v)), std=float(np.std(v, ddof=1)),
                                     iteraciones=presupuesto // n_p)

    # ---------------------------------------------------------------- E5
    print("E5. Número de sensores")
    Ks = [4, 8, 12, 16, 20] if rapido else [4, 6, 8, 10, 12, 16, 20, 24]
    radio_fijo = problema.radio
    R["E5"] = {"radio_m": radio_fijo, "K": Ks, "PSO": [], "Rejilla regular": []}
    for k in Ks:
        pk = ProblemaSensores(campo, k, radio=radio_fijo)
        evs = [evaluar(pk, campo, correr_pso(pk, 4000 + s, 40, iters).mejor_posicion) for s in range(3 if rapido else 5)]
        er = evaluar(pk, campo, colocacion_rejilla(pk))
        R["E5"]["PSO"].append({k2: float(np.mean([e[k2] for e in evs])) for k2 in
                               ["costo", "cobertura_R", "nrmse_humedad", "indice_eficiencia_hidrica",
                                "area_con_estres_pct", "sobre_riego_m3", "deficit_m3"]}
                              | {"ieh_std": float(np.std([e["indice_eficiencia_hidrica"] for e in evs]))})
        R["E5"]["Rejilla regular"].append({k2: float(er[k2]) for k2 in
                                           ["costo", "cobertura_R", "nrmse_humedad", "indice_eficiencia_hidrica",
                                            "area_con_estres_pct"]})
    V.figura_linea(Ks, {"PSO": ([d["indice_eficiencia_hidrica"] for d in R["E5"]["PSO"]],
                                np.array([d["ieh_std"] for d in R["E5"]["PSO"]])),
                        "Rejilla regular": ([d["indice_eficiencia_hidrica"] for d in R["E5"]["Rejilla regular"]], None)},
                   FIG / "07_numero_sensores.png", "Número de sensores K", "Índice de eficiencia hídrica",
                   "Rendimientos decrecientes al agregar sensores")

    # ---------------------------------------------------------------- E6
    print("E6. Pruebas funcionales en distintas configuraciones de terreno")
    R["E6"] = {}
    tabla_costo, tabla_ieh, mosaico = {}, {}, []
    n_e = 4 if rapido else 10
    for esc in ESCENARIOS:
        ce = campo_sintetico(esc, semilla=11)
        pe, re_, ue, me, he = comparar_metodos(ce, 8, n_e, iters)
        s = resumen_metodos(re_, ["costo", "indice_eficiencia_hidrica", "cobertura_R", "nrmse_humedad",
                                  "area_con_estres_pct", "volumen_aplicado_m3"])
        R["E6"][esc] = dict(descripcion=ESCENARIOS[esc], campo=ce.resumen(), radio_m=pe.radio, resumen=s,
                            uniforme=ue,
                            p_costo_vs_kmedias=wilcoxon([e["costo"] for e in re_["PSO"]],
                                                        [e["costo"] for e in re_["k-medias ponderado"]]))
        tabla_costo[esc] = {m: s[m]["costo"]["media"] for m in METODOS}
        tabla_ieh[esc] = {**{m: s[m]["indice_eficiencia_hidrica"]["media"] for m in METODOS},
                          "Riego uniforme": ue["indice_eficiencia_hidrica"]}
        mosaico.append((ce, pe, me["PSO"][0]))
    V.figura_escenarios(mosaico, FIG / "08_escenarios_mapas.png")
    V.figura_barras_agrupadas(tabla_costo, METODOS, FIG / "09_escenarios_costo.png", "Costo J medio",
                              "Costo por escenario de terreno (menor es mejor)")
    V.figura_barras_agrupadas(tabla_ieh, METODOS + ["Riego uniforme"], FIG / "10_escenarios_ieh.png",
                              "Índice de eficiencia hídrica medio",
                              "Eficiencia hídrica por escenario (mayor es mejor)")

    # ---------------------------------------------------------------- E7
    print("E7. Robustez temporal (otras fechas de medición)")
    R["E7"] = {}
    mets = ["PSO", "k-medias ponderado", "Rejilla regular"]
    for intensidad, secado in [(0.3, 0.0), (0.3, 4.0), (0.6, 0.0)]:
        clave = f"cambio {int(intensidad * 100)}% + secado {secado:.0f} pts"
        vals = {m: [] for m in mets + ["Riego uniforme"]}
        for f in range(5):
            cf = perturbar_humedad(campo, intensidad, 7000 + f, secado)
            for m in mets:
                vals[m].append(np.mean([simular_riego(cf, np.array(e["x"]).reshape(-1, 2))["indice_eficiencia_hidrica"]
                                        for e in res[m][:5]]))
            vals["Riego uniforme"].append(simular_riego(cf, None)["indice_eficiencia_hidrica"])
        R["E7"][clave] = {m: float(np.mean(v)) for m, v in vals.items()}
    V.figura_barras_agrupadas(R["E7"], mets + ["Riego uniforme"], FIG / "11_robustez_temporal.png",
                              "Índice de eficiencia hídrica medio",
                              "Sensores fijos evaluados en otras fechas (humedad cambiante)")

    R["tiempo_total_s"] = time.time() - t_ini
    with open(SAL / "resultados.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2, default=float)
    print(f"Listo en {R['tiempo_total_s']:.0f} s → {SAL}")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    main(ap.parse_args().rapido)
