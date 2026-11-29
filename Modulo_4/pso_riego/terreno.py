"""
Modelo espacial del campo agrícola.

Convierte una tabla de muestras puntuales (humedad, cultivo, elevación,
salinidad, temperatura, lat/lon) en un conjunto de capas ráster sobre una
malla regular, y deriva de ellas los índices agronómicos que usa la función
objetivo:

* microrrelieve (TPI, Topographic Position Index) y pendiente,
* materia orgánica estimada y riesgo de erosión,
* estrés hídrico relativo al requerimiento de cada cultivo,
* pérdida de rendimiento por salinidad (modelo de Maas–Hoffman),
* variabilidad local de la humedad,
* mapa de importancia (peso) de cada celda para el monitoreo.

También genera campos sintéticos con distintas configuraciones de terreno
para las pruebas funcionales.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.spatial import Delaunay, cKDTree

# ---------------------------------------------------------------------------
# Parámetros agronómicos por cultivo (supuestos documentados)
# ---------------------------------------------------------------------------
# theta_obj : humedad volumétrica objetivo (%) en la zona de raíces
# banda     : tolerancia (± puntos %) antes de considerar estrés
# ec_umbral : umbral de salinidad del extracto de saturación (dS/m)
# pendiente_mh: % de pérdida de rendimiento por cada dS/m sobre el umbral
#               (Maas & Hoffman, 1977; Ayers & Westcot, FAO-29, 1985)
# zr        : profundidad radicular efectiva (m) (FAO-56, valores típicos)
# ky        : factor de respuesta del rendimiento al agua (FAO-33)
PARAMETROS_CULTIVO = {
    0: dict(nombre="Maíz",   theta_obj=26.0, banda=6.0, ec_umbral=1.7, pendiente_mh=12.0, zr=1.00, ky=1.25),
    1: dict(nombre="Tomate", theta_obj=30.0, banda=5.0, ec_umbral=2.5, pendiente_mh=9.9,  zr=0.70, ky=1.05),
    2: dict(nombre="Chile",  theta_obj=32.0, banda=4.0, ec_umbral=1.5, pendiente_mh=14.0, zr=0.60, ky=1.10),
}
CODIGO_CULTIVO = {p["nombre"]: c for c, p in PARAMETROS_CULTIVO.items()}

# Pesos de cada factor en el mapa de importancia
PESOS_IMPORTANCIA = dict(
    base=1.0,           # toda celda cultivada merece algo de monitoreo
    estres_hidrico=2.0,
    salinidad=1.5,
    microrrelieve=1.0,
    variabilidad=1.0,
    erosion=0.5,
    materia_organica=0.5,
    temperatura=0.5,
)


def _normalizar(a, mascara, p_bajo=2, p_alto=98):
    """Escala a [0, 1] usando percentiles dentro de la máscara (robusto a atípicos)."""
    v = a[mascara]
    lo, hi = np.percentile(v, [p_bajo, p_alto])
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


@dataclass
class Campo:
    """Capas ráster de un campo sobre una malla regular (coordenadas en metros)."""

    nombre: str
    x: np.ndarray                 # (nx,) centros de celda en X (m)
    y: np.ndarray                 # (ny,) centros de celda en Y (m)
    mascara: np.ndarray           # (ny, nx) True = celda dentro del campo
    humedad: np.ndarray           # % volumétrico
    elevacion: np.ndarray         # m s.n.m.
    salinidad: np.ndarray         # dS/m
    temperatura: np.ndarray       # °C
    cultivo: np.ndarray           # código entero (0 maíz, 1 tomate, 2 chile), -1 fuera
    materia_organica: np.ndarray  # %
    cobertura: np.ndarray | None = None   # 0 = suelo desnudo, 1 = cubierto
    muestras: dict | None = None  # puntos originales (si provienen de una tabla)
    derivados: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ util
    @property
    def dx(self):
        return float(self.x[1] - self.x[0])

    @property
    def dy(self):
        return float(self.y[1] - self.y[0])

    @property
    def area_celda_ha(self):
        return self.dx * self.dy / 1e4

    @property
    def area_ha(self):
        return float(self.mascara.sum() * self.area_celda_ha)

    @property
    def limites(self):
        """(x_min, x_max, y_min, y_max) del rectángulo envolvente."""
        return (float(self.x[0] - self.dx / 2), float(self.x[-1] + self.dx / 2),
                float(self.y[0] - self.dy / 2), float(self.y[-1] + self.dy / 2))

    def celdas(self):
        """Coordenadas (N, 2) de las celdas dentro de la máscara."""
        X, Y = np.meshgrid(self.x, self.y)
        return np.column_stack([X[self.mascara], Y[self.mascara]])

    def valor_en(self, capa, puntos):
        """Muestrea una capa (vecino más cercano) en puntos (M, 2) en metros."""
        puntos = np.atleast_2d(puntos)
        ix = np.clip(np.round((puntos[:, 0] - self.x[0]) / self.dx).astype(int), 0, len(self.x) - 1)
        iy = np.clip(np.round((puntos[:, 1] - self.y[0]) / self.dy).astype(int), 0, len(self.y) - 1)
        return capa[iy, ix]

    def dentro(self, puntos):
        """Booleano: ¿cada punto cae en una celda del campo?"""
        puntos = np.atleast_2d(puntos)
        x0, x1, y0, y1 = self.limites
        en_rect = (puntos[:, 0] >= x0) & (puntos[:, 0] <= x1) & (puntos[:, 1] >= y0) & (puntos[:, 1] <= y1)
        return en_rect & self.valor_en(self.mascara, puntos)

    # ------------------------------------------------------------ derivados
    def calcular_derivados(self, pesos: dict | None = None):
        """Calcula índices agronómicos y el mapa de importancia."""
        pesos = {**PESOS_IMPORTANCIA, **(pesos or {})}
        m = self.mascara
        celda = 0.5 * (self.dx + self.dy)

        # Topografía: pendiente (%) y TPI (elevación menos media local ~ 600 m)
        gy, gx = np.gradient(self.elevacion, self.dy, self.dx)
        pendiente = np.hypot(gx, gy) * 100.0
        sigma = max(1.0, 600.0 / celda)
        tpi = self.elevacion - gaussian_filter(self.elevacion, sigma)

        # Variabilidad local de humedad (desv. estándar en ventana)
        k = max(3, int(round(800.0 / celda)) | 1)
        media = uniform_filter(self.humedad, k)
        var_local = np.sqrt(np.maximum(uniform_filter(self.humedad ** 2, k) - media ** 2, 0.0))

        # Parámetros por celda según cultivo
        cult = np.where(m, self.cultivo, 0)
        theta_obj = np.vectorize(lambda c: PARAMETROS_CULTIVO[c]["theta_obj"])(cult)
        banda = np.vectorize(lambda c: PARAMETROS_CULTIVO[c]["banda"])(cult)
        ec_u = np.vectorize(lambda c: PARAMETROS_CULTIVO[c]["ec_umbral"])(cult)
        b_mh = np.vectorize(lambda c: PARAMETROS_CULTIVO[c]["pendiente_mh"])(cult)
        ky = np.vectorize(lambda c: PARAMETROS_CULTIVO[c]["ky"])(cult)

        # Estrés hídrico: desviación respecto al objetivo, en bandas de tolerancia
        estres = np.clip(np.abs(self.humedad - theta_obj) / banda, 0, 3) / 3 * (ky / 1.25)
        # Pérdida de rendimiento por salinidad (Maas–Hoffman), fracción 0–1
        perdida_sal = np.clip(b_mh * np.maximum(self.salinidad - ec_u, 0) / 100.0, 0, 1)

        # Erosión: pendiente × fracción de suelo desnudo
        cobertura = self.cobertura if self.cobertura is not None else np.full_like(self.humedad, 0.5)
        erosion = _normalizar(pendiente, m) * (1.0 - cobertura)

        # Retención de agua (0.70 – 0.95): mejora con materia orgánica y en
        # depresiones (TPI < 0); empeora con salinidad (dispersión del suelo)
        ret = (0.85 + 0.10 * np.clip((self.materia_organica - 1.0) / 0.5, -1, 1)
               + 0.04 * np.clip(-tpi / (np.std(tpi[m]) + 1e-9), -1, 1) * 0.5
               - 0.05 * _normalizar(self.salinidad, m))
        ret = np.clip(ret, 0.70, 0.95)

        s = dict(
            estres_hidrico=estres,
            salinidad=np.clip(perdida_sal / 0.5, 0, 1),
            microrrelieve=_normalizar(np.abs(tpi), m),
            variabilidad=_normalizar(var_local, m),
            erosion=erosion,
            materia_organica=np.clip((1.5 - self.materia_organica) / 0.7, 0, 1),
            temperatura=_normalizar(self.temperatura, m),
        )
        imp = np.full_like(self.humedad, pesos["base"], dtype=float)
        for clave, capa in s.items():
            imp = imp + pesos[clave] * capa
        imp = np.where(m, imp, 0.0)

        self.derivados = dict(
            pendiente=pendiente, tpi=tpi, var_humedad=var_local, theta_obj=theta_obj,
            banda=banda, perdida_salinidad=perdida_sal, erosion=erosion, retencion=ret,
            importancia=imp, factores=s,
        )
        return self.derivados

    def resumen(self):
        m = self.mascara
        frac = {PARAMETROS_CULTIVO[c]["nombre"]: float(np.mean(self.cultivo[m] == c)) for c in PARAMETROS_CULTIVO}
        return dict(
            nombre=self.nombre, area_ha=round(self.area_ha, 1), celdas=int(m.sum()),
            elevacion=(round(float(self.elevacion[m].min()), 1), round(float(self.elevacion[m].max()), 1)),
            humedad_media=round(float(self.humedad[m].mean()), 2),
            humedad_cv=round(float(self.humedad[m].std() / self.humedad[m].mean()), 3),
            salinidad_media=round(float(self.salinidad[m].mean()), 2),
            mo_media=round(float(self.materia_organica[m].mean()), 2),
            fraccion_cultivos={k: round(v, 3) for k, v in frac.items()},
        )


# ---------------------------------------------------------------------------
# Construcción desde la tabla de Guasave
# ---------------------------------------------------------------------------
def latlon_a_metros(lat, lon, lat0=None, lon0=None):
    """Proyección equirectangular local (error < 0.1 % en ~10 km)."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    lat0 = lat.min() if lat0 is None else lat0
    lon0 = lon.min() if lon0 is None else lon0
    x = (lon - lon0) * 111_320.0 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 110_540.0
    return x, y, lat0, lon0


def leer_csv(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    datos = {k: np.array([float(r[k]) for r in filas]) for k in
             ("humedad", "elevacion", "salinidad", "temperatura", "latitud", "longitud")}
    datos["cultivo"] = np.array([CODIGO_CULTIVO[r["cultivo"]] for r in filas])
    return datos


def campo_desde_csv(ruta, resolucion=70, suavizado=2.0, semilla_mo=7):
    """
    Construye el campo de Guasave a partir de la tabla de muestras.

    * Variables continuas: interpolación RBF *thin-plate spline* con suavizado
      (las 100 muestras son ruidosas; el suavizado evita sobreajuste).
    * Cultivo: vecino más cercano (teselación de Voronoi = parcelas).
    * Máscara: envolvente convexa de los puntos de muestreo.
    * Materia orgánica: la tabla no la incluye; se estima entre 0.8 % y 1.5 %
      a partir de salinidad y pendiente (zonas salinas y con pendiente pierden
      más materia orgánica), coherente con el descenso de 1.5 % a < 1 %
      reportado para la región.
    """
    d = leer_csv(ruta)
    px, py, lat0, lon0 = latlon_a_metros(d["latitud"], d["longitud"])
    pts = np.column_stack([px, py])

    margen = 150.0
    x = np.linspace(px.min() - margen, px.max() + margen, resolucion)
    y = np.linspace(py.min() - margen, py.max() + margen, resolucion)
    X, Y = np.meshgrid(x, y)
    malla = np.column_stack([X.ravel(), Y.ravel()])

    hull = Delaunay(pts)
    mascara = (hull.find_simplex(malla) >= 0).reshape(X.shape)

    escala = 1000.0  # interpolar en km mejora el condicionamiento
    def interp(v):
        rbf = RBFInterpolator(pts / escala, v, kernel="thin_plate_spline", smoothing=suavizado)
        return rbf(malla / escala).reshape(X.shape)

    humedad = np.clip(interp(d["humedad"]), 3.0, 50.0)
    elevacion = np.clip(interp(d["elevacion"]), 10.0, 50.0)
    salinidad = np.clip(interp(d["salinidad"]), 0.3, 6.0)
    temperatura = np.clip(interp(d["temperatura"]), 18.0, 42.0)
    _, idx = cKDTree(pts).query(malla)
    cultivo = d["cultivo"][idx].reshape(X.shape)
    cultivo = np.where(mascara, cultivo, -1)

    rng = np.random.default_rng(semilla_mo)
    gy, gx = np.gradient(elevacion, y[1] - y[0], x[1] - x[0])
    pend = np.hypot(gx, gy)
    ruido = gaussian_filter(rng.normal(size=X.shape), 4)
    mo = (1.45 - 0.35 * _normalizar(salinidad, mascara) - 0.20 * _normalizar(pend, mascara)
          + 0.05 * ruido / (ruido.std() + 1e-9))
    mo = np.clip(mo, 0.8, 1.5)
    cobertura = np.full(X.shape, 0.5)

    campo = Campo("Guasave (datos de campo)", x, y, mascara, humedad, elevacion, salinidad,
                  temperatura, cultivo, mo, cobertura,
                  muestras=dict(x=px, y=py, lat0=lat0, lon0=lon0, **d))
    campo.calcular_derivados()
    return campo


# ---------------------------------------------------------------------------
# Campos sintéticos (pruebas funcionales en distintas configuraciones)
# ---------------------------------------------------------------------------
def _campo_aleatorio(rng, forma, escala_celdas):
    """Campo gaussiano correlacionado, media 0 y desviación 1."""
    z = gaussian_filter(rng.normal(size=forma), escala_celdas, mode="reflect")
    return (z - z.mean()) / (z.std() + 1e-12)


ESCENARIOS = {
    "plano_homogeneo": "Terreno plano, un solo cultivo (maíz), humedad casi uniforme.",
    "microrrelieve": "Microvariaciones de ±3 m; las depresiones retienen más humedad.",
    "salino_mal_drenado": "Zona baja mal drenada con salinidad alta y menos materia orgánica.",
    "mosaico_cultivos": "Parcelas de maíz, tomate y chile con manejos distintos; parcelas sin cobertura.",
    "gradiente_costero": "Campo en L: elevación crece tierra adentro; costa más húmeda y salina.",
}


def campo_sintetico(tipo, lado_m=3000.0, resolucion=60, semilla=0):
    """Genera uno de los escenarios de ``ESCENARIOS`` (campo de lado ``lado_m``)."""
    if tipo not in ESCENARIOS:
        raise ValueError(f"Escenario desconocido: {tipo}. Opciones: {list(ESCENARIOS)}")
    rng = np.random.default_rng(semilla)
    n = resolucion
    x = np.linspace(lado_m / (2 * n), lado_m - lado_m / (2 * n), n)
    y = x.copy()
    X, Y = np.meshgrid(x, y)
    u, v = X / lado_m, Y / lado_m
    forma = X.shape
    mascara = np.ones(forma, bool)
    cobertura = np.full(forma, 0.6)
    temperatura = 29 + 1.5 * _campo_aleatorio(rng, forma, n / 5)

    if tipo == "plano_homogeneo":
        elev = 20 + 0.3 * _campo_aleatorio(rng, forma, n / 4)
        hum = 21 + 1.2 * _campo_aleatorio(rng, forma, n / 5)
        sal = 1.0 + 0.1 * _campo_aleatorio(rng, forma, n / 5)
        cultivo = np.zeros(forma, int)
        mo = np.full(forma, 1.3)

    elif tipo == "microrrelieve":
        relieve = _campo_aleatorio(rng, forma, n / 12)
        elev = 25 + 0.5 * _campo_aleatorio(rng, forma, n / 2) + 3.0 * relieve / np.abs(relieve).max()
        tpi = elev - gaussian_filter(elev, n / 10)
        hum = 26 - 2.5 * tpi + 1.5 * _campo_aleatorio(rng, forma, n / 8)
        sal = 1.3 + 0.3 * _campo_aleatorio(rng, forma, n / 6)
        cultivo = np.where(u < 0.5, 0, 1)
        mo = np.clip(1.2 + 0.1 * _campo_aleatorio(rng, forma, n / 6), 0.8, 1.5)

    elif tipo == "salino_mal_drenado":
        cx, cy = 0.75, 0.25
        bajo = np.exp(-((u - cx) ** 2 + (v - cy) ** 2) / (2 * 0.15 ** 2))
        elev = 18 - 4 * bajo + 0.4 * _campo_aleatorio(rng, forma, n / 6)
        hum = 24 + 14 * bajo + 2 * _campo_aleatorio(rng, forma, n / 8)
        sal = 1.0 + 4.5 * bajo + 0.3 * _campo_aleatorio(rng, forma, n / 6)
        cultivo = np.select([u < 1 / 3, u < 2 / 3], [0, 2], 1)
        mo = np.clip(1.4 - 0.6 * bajo + 0.05 * _campo_aleatorio(rng, forma, n / 6), 0.7, 1.5)

    elif tipo == "mosaico_cultivos":
        nb = 4
        bx = np.minimum((u * nb).astype(int), nb - 1)
        by = np.minimum((v * nb).astype(int), nb - 1)
        bloque = by * nb + bx
        cult_bloque = rng.integers(0, 3, nb * nb)
        hum_bloque = rng.uniform(14, 40, nb * nb)
        desnudo = rng.random(nb * nb) < 0.3
        cultivo = cult_bloque[bloque]
        hum = hum_bloque[bloque] + 1.5 * _campo_aleatorio(rng, forma, n / 10)
        elev = 22 + 1.5 * _campo_aleatorio(rng, forma, n / 5)
        sal = 1.6 + 0.6 * _campo_aleatorio(rng, forma, n / 5)
        cobertura = np.where(desnudo[bloque], 0.0, 0.8)
        mo = np.where(desnudo[bloque], 0.85, 1.3) + 0.03 * _campo_aleatorio(rng, forma, n / 6)

    elif tipo == "gradiente_costero":
        mascara = ~((u > 0.55) & (v > 0.55))      # campo en forma de L
        elev = 10 + 40 * u + 1.0 * _campo_aleatorio(rng, forma, n / 8)
        hum = 38 - 22 * u + 2 * _campo_aleatorio(rng, forma, n / 8)
        sal = 3.8 - 3.0 * u + 0.3 * _campo_aleatorio(rng, forma, n / 6)
        cultivo = np.select([v < 0.33, v < 0.66], [1, 2], 0)
        mo = np.clip(1.0 + 0.4 * u + 0.05 * _campo_aleatorio(rng, forma, n / 6), 0.7, 1.5)

    cultivo = np.where(mascara, cultivo, -1)
    campo = Campo(tipo, x, y, mascara, np.clip(hum, 3, 50), elev, np.clip(sal, 0.2, 8),
                  temperatura, cultivo, np.clip(mo, 0.6, 1.6), cobertura)
    campo.calcular_derivados()
    return campo


def ruta_datos_guasave():
    return Path(__file__).resolve().parent.parent / "datos" / "guasave_cultivos.csv"
