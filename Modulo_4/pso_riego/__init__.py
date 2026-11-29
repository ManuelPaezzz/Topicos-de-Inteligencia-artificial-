"""
pso_riego
=========
Optimización de la ubicación de sensores de humedad de suelo mediante
Optimización por Enjambre de Partículas (PSO) — Región de Guasave, Sinaloa.

Módulos
-------
terreno     Modelo espacial del campo (topografía, cultivos, suelo, humedad).
objetivo    Función objetivo multicriterio para una configuración de sensores.
pso         Implementación propia de PSO (API compatible con PySwarms).
baselines   Métodos de comparación (aleatorio, rejilla, k-medias ponderado).
eficiencia  Simulación de riego por zonas y métricas de eficiencia hídrica.
visual      Figuras con Matplotlib.
"""

from .terreno import Campo, PARAMETROS_CULTIVO, campo_desde_csv, campo_sintetico, ESCENARIOS
from .objetivo import ProblemaSensores
from .pso import PSO, optimizar_con_pyswarms
from .baselines import colocacion_aleatoria, busqueda_aleatoria, colocacion_rejilla, kmedias_ponderado
from .eficiencia import simular_riego

__all__ = [
    "Campo", "PARAMETROS_CULTIVO", "campo_desde_csv", "campo_sintetico", "ESCENARIOS",
    "ProblemaSensores", "PSO", "optimizar_con_pyswarms",
    "colocacion_aleatoria", "busqueda_aleatoria", "colocacion_rejilla", "kmedias_ponderado",
    "simular_riego",
]

__version__ = "1.0.0"
