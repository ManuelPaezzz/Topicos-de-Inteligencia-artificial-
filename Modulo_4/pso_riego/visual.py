"""Figuras del proyecto (Matplotlib)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

from .terreno import PARAMETROS_CULTIVO

# Paleta categórica validada (orden fijo) y rampas secuenciales de un solo tono
SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TINTA, TINTA2, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"
AZUL = LinearSegmentedColormap.from_list("azul", ["#eef4fc", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
NARANJA = LinearSegmentedColormap.from_list("naranja", ["#fdf1ea", "#f6b79a", "#eb6834", "#b8461c", "#7a2c10"])
TIERRA = LinearSegmentedColormap.from_list("tierra", ["#f3efe6", "#cdbf9c", "#9c8a5f", "#6b5c39", "#3d331d"])
COLORES_CULTIVO = {0: SERIE[3], 1: SERIE[1], 2: SERIE[2]}  # maíz amarillo, tomate naranja, chile aqua
COLORES_METODO = {"PSO": SERIE[0], "k-medias ponderado": SERIE[2], "Búsqueda aleatoria": SERIE[6],
                  "Rejilla regular": SERIE[3], "Aleatorio": SERIE[4], "Riego uniforme": "#9a9893"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": REJILLA, "axes.labelcolor": TINTA2, "xtick.color": TINTA2,
    "ytick.color": TINTA2, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": TINTA,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "figure.dpi": 110,
    "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


NOMBRES_ESCENARIO = {"plano_homogeneo": "Plano homogéneo", "microrrelieve": "Microrrelieve",
                     "salino_mal_drenado": "Salino mal drenado", "mosaico_cultivos": "Mosaico de cultivos",
                     "gradiente_costero": "Gradiente costero (L)"}


def _ext_km(campo):
    x0, x1, y0, y1 = campo.limites
    return [x0 / 1000, x1 / 1000, y0 / 1000, y1 / 1000]


def _mapa(ax, campo, capa, cmap, titulo, etiqueta, vmin=None, vmax=None):
    datos = np.ma.masked_where(~campo.mascara, capa)
    im = ax.imshow(datos, origin="lower", extent=_ext_km(campo), cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_title(titulo, loc="left")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(etiqueta, color=TINTA2)
    cb.outline.set_visible(False)
    return im


def _sensores(ax, sensores, radio=None, color="#0b0b0b", etiqueta="Sensor"):
    s = np.asarray(sensores).reshape(-1, 2) / 1000
    if radio:
        for (sx, sy) in s:
            ax.add_patch(plt.Circle((sx, sy), radio / 1000, fill=False, lw=0.8, ls="--", color=color, alpha=0.55))
    ax.scatter(s[:, 0], s[:, 1], s=70, marker="^", c=color, edgecolors="white", linewidths=1.5, zorder=5,
               label=etiqueta)


def mapa_cultivos(ax, campo, titulo="Distribución de cultivos"):
    cmap = ListedColormap([COLORES_CULTIVO[c] for c in sorted(PARAMETROS_CULTIVO)])
    datos = np.ma.masked_where(~campo.mascara, campo.cultivo)
    ax.imshow(datos, origin="lower", extent=_ext_km(campo), cmap=cmap, vmin=-0.5, vmax=2.5,
              interpolation="nearest", alpha=0.85)
    ax.set_title(titulo, loc="left")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.legend(handles=[Patch(color=COLORES_CULTIVO[c], label=PARAMETROS_CULTIVO[c]["nombre"])
                       for c in sorted(PARAMETROS_CULTIVO)], loc="upper left", bbox_to_anchor=(1.01, 1))


def figura_capas(campo, ruta):
    d = campo.derivados
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    _mapa(axs[0, 0], campo, campo.elevacion, TIERRA, "Elevación", "m s.n.m.")
    _mapa(axs[0, 1], campo, campo.humedad, AZUL, "Humedad del suelo", "% vol.")
    _mapa(axs[0, 2], campo, campo.salinidad, NARANJA, "Salinidad (CE)", "dS/m")
    mapa_cultivos(axs[1, 0], campo)
    _mapa(axs[1, 1], campo, campo.materia_organica, TIERRA, "Materia orgánica (estimada)", "%")
    _mapa(axs[1, 2], campo, d["importancia"], NARANJA, "Importancia para el monitoreo", "peso")
    if campo.muestras is not None:
        for ax in axs.flat:
            ax.scatter(campo.muestras["x"] / 1000, campo.muestras["y"] / 1000, s=6, c=TINTA, alpha=0.5, lw=0)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_solucion(campo, problema, soluciones: dict, ruta, titulo=None):
    """Una fila de mapas: importancia + sensores para cada método."""
    n = len(soluciones)
    fig, axs = plt.subplots(1, n, figsize=(5.2 * n, 4.6))
    axs = np.atleast_1d(axs)
    for ax, (nombre, (x, costo)) in zip(axs, soluciones.items()):
        _mapa(ax, campo, campo.derivados["importancia"], NARANJA, f"{nombre}\ncosto J = {costo:.3f}", "importancia")
        _sensores(ax, x, problema.radio)
        ax.set_xlim(_ext_km(campo)[:2])
        ax.set_ylim(_ext_km(campo)[2:])
    if titulo:
        fig.suptitle(titulo, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_humedad_reconstruida(campo, sensores, humedad_est, ruta):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    vmin, vmax = np.percentile(campo.humedad[campo.mascara], [1, 99])
    _mapa(axs[0], campo, campo.humedad, AZUL, "Humedad real", "% vol.", vmin, vmax)
    est = np.full(campo.humedad.shape, np.nan)
    est[campo.mascara] = humedad_est
    _mapa(axs[1], campo, est, AZUL, "Humedad estimada con los sensores (IDW)", "% vol.", vmin, vmax)
    _sensores(axs[1], sensores)
    err = np.where(campo.mascara, est - campo.humedad, 0)
    lim = np.percentile(np.abs(err[campo.mascara]), 98)
    div = LinearSegmentedColormap.from_list("div", ["#b8461c", "#eb6834", "#f0efec", "#3987e5", "#1c5cab"])
    _mapa(axs[2], campo, err, div, "Error de estimación (est. − real)", "puntos %", -lim, lim)
    _sensores(axs[2], sensores)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_convergencia(historiales: dict, ruta, titulo="Convergencia de PSO"):
    """historiales: {etiqueta: matriz (corridas, iteraciones)} de mejor costo."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (et, H) in enumerate(historiales.items()):
        H = np.asarray(H)
        it = np.arange(1, H.shape[1] + 1)
        med = np.median(H, 0)
        c = SERIE[i]
        ax.fill_between(it, np.percentile(H, 10, 0), np.percentile(H, 90, 0), color=c, alpha=0.15, lw=0)
        ax.plot(it, med, color=c, lw=2, label=et)
    ax.set_xlabel("Iteración")
    ax.set_ylabel("Mejor costo J (mediana, banda P10–P90)")
    ax.set_title(titulo, loc="left")
    ax.grid(axis="y", color=REJILLA, lw=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_cajas(datos: dict, ruta, ylabel, titulo):
    """Diagrama de caja por método."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    nombres = list(datos)
    bp = ax.boxplot([datos[n] for n in nombres], patch_artist=True, widths=0.55,
                    medianprops=dict(color=TINTA, lw=1.5), whiskerprops=dict(color=TINTA2),
                    capprops=dict(color=TINTA2), flierprops=dict(marker="o", ms=4, mfc=TINTA2, mec="none"))
    for caja, n in zip(bp["boxes"], nombres):
        caja.set_facecolor(COLORES_METODO.get(n, SERIE[0]))
        caja.set_alpha(0.8)
        caja.set_edgecolor("white")
    ax.set_xticks(range(1, len(nombres) + 1), nombres, rotation=12)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo, loc="left")
    ax.grid(axis="y", color=REJILLA, lw=0.8)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_barras_agrupadas(tabla: dict, metodos, ruta, ylabel, titulo, ylim=None, fmt="{:.2f}"):
    """tabla: {grupo: {metodo: valor}} → barras agrupadas."""
    grupos = list(tabla)
    fig, ax = plt.subplots(figsize=(max(8, 1.9 * len(grupos)), 4.4))
    n = len(metodos)
    ancho = 0.8 / n
    for j, met in enumerate(metodos):
        vals = [tabla[g][met] for g in grupos]
        pos = np.arange(len(grupos)) + (j - (n - 1) / 2) * ancho
        ax.bar(pos, vals, width=ancho * 0.92, color=COLORES_METODO.get(met, SERIE[j]), label=met)
    ax.set_xticks(range(len(grupos)), [NOMBRES_ESCENARIO.get(g, g) for g in grupos])
    ax.set_ylabel(ylabel)
    ax.set_title(titulo, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=min(n, 5), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_linea(x, series: dict, ruta, xlabel, ylabel, titulo):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (et, (y, err)) in enumerate(series.items()):
        c = list(COLORES_METODO.values())[i] if et not in COLORES_METODO else COLORES_METODO[et]
        ax.plot(x, y, marker="o", ms=6, lw=2, color=c, label=et)
        if err is not None:
            ax.fill_between(x, np.asarray(y) - err, np.asarray(y) + err, color=c, alpha=0.15, lw=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo, loc="left")
    ax.grid(axis="y", color=REJILLA, lw=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_escenarios(campos_y_sol: list, ruta):
    """Fila superior: humedad; inferior: importancia + sensores PSO, por escenario."""
    n = len(campos_y_sol)
    fig, axs = plt.subplots(2, n, figsize=(4.2 * n, 7.6))
    for j, (campo, problema, x) in enumerate(campos_y_sol):
        _mapa(axs[0, j], campo, campo.humedad, AZUL, NOMBRES_ESCENARIO.get(campo.nombre, campo.nombre), "% vol.")
        _mapa(axs[1, j], campo, campo.derivados["importancia"], NARANJA, "Importancia + sensores PSO", "peso")
        _sensores(axs[1, j], x, problema.radio)
        axs[1, j].set_xlim(_ext_km(campo)[:2])
        axs[1, j].set_ylim(_ext_km(campo)[2:])
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)
