# Optimización de la ubicación de sensores de humedad con PSO — Guasave, Sinaloa

Implementación del algoritmo de Optimización por Enjambre de Partículas (PSO)
para ubicar K sensores de humedad de suelo en campos agrícolas de Guasave,
considerando topografía (microrrelieve), distribución de cultivos (maíz, tomate,
chile), salinidad, materia orgánica, erosión y variabilidad de la humedad.

## Estructura

```
proyecto_pso_riego/
├── datos/guasave_cultivos.csv     100 muestras georreferenciadas (tabla del documento)
├── pso_riego/
│   ├── terreno.py      capas ráster, índices agronómicos, escenarios sintéticos
│   ├── objetivo.py     función de costo multicriterio (espacio de búsqueda R^2K)
│   ├── pso.py          PSO propio (API tipo PySwarms) + adaptador opcional a PySwarms
│   ├── baselines.py    aleatorio, búsqueda aleatoria, rejilla, k-medias ponderado
│   ├── eficiencia.py   simulación de riego y métricas de eficiencia hídrica
│   └── visual.py       figuras (Matplotlib)
├── tests/test_pso_riego.py         20 pruebas unitarias/funcionales (pytest)
├── run_experimentos.py             experimentos E1–E7, figuras y tablas
├── demo_pso_riego.ipynb            cuaderno de demostración paso a paso
└── resultados/                     resultados.json, CSV y figuras generadas
```

## Instalación y uso

```bash
pip install -r requirements.txt
python -m pytest -q                    # pruebas
python run_experimentos.py --rapido    # ~2 min
python run_experimentos.py             # completo (~10 min)
```

Uso mínimo desde Python:

```python
import numpy as np
from pso_riego import campo_desde_csv, ProblemaSensores, PSO, simular_riego
from pso_riego.terreno import ruta_datos_guasave

campo = campo_desde_csv(ruta_datos_guasave())
problema = ProblemaSensores(campo, n_sensores=12)
rng = np.random.default_rng(0)
pso = PSO(40, problema.dim, problema.limites(), options={"c1": 1.5, "c2": 1.5, "w": 0.9},
          semilla=0, init_pos=problema.muestrear_en_campo(40, rng))
res = pso.optimize(problema, iters=200)
print(problema.detalle(res.mejor_posicion))
print(simular_riego(campo, problema.sensores(res.mejor_posicion)))
```

## Notas

* **PySwarms** es opcional: `pso.py` implementa el mismo esquema (y la misma
  firma de función objetivo) con NumPy. Si PySwarms está instalado,
  `optimizar_con_pyswarms(problema)` resuelve el mismo problema con esa librería.
* **Seaborn** no es necesario; las figuras usan Matplotlib.
* La materia orgánica no viene en la tabla; se estima (0.8–1.5 %) a partir de
  salinidad y pendiente. Los parámetros por cultivo (humedad objetivo, umbral de
  salinidad de Maas–Hoffman, profundidad radicular) son supuestos documentados
  en `terreno.py` y pueden ajustarse.
