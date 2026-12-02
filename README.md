# Tópicos de Inteligencia Artificial

Repositorio con proyectos desarrollados para la materia de **Tópicos de Inteligencia Artificial**.

## Contenido

| Módulo | Tema / Proyecto | Descripción | Archivos principales |
| :---: | :--- | :--- | :--- |
| **02** | **Optimización de Rutas con Recocido Simulado** | Validación de datos de distribución, generación de rutas iniciales, optimización mediante *Simulated Annealing* (Recocido Simulado), evaluación de rendimiento en 30 pruebas y visualización geoespacial. | `recocido_simulado.py`, `evaluacion_rendimiento.py`, `mapa_rutas.py` |
| **03** | **Problema de las 8 Reinas con Búsqueda Tabú** | Resolución del problema de las 8 reinas mediante la metaheurística de *Tabu Search* (Búsqueda Tabú) con lista tabú temporal, criterio de aspiración y métricas de ejecución. | `8 REYNAS.py` |
| **04** | **Optimización de Sensores de Humedad con PSO** | Implementación de *Particle Swarm Optimization* (PSO) para ubicar sensores de humedad de suelo en campos agrícolas de Guasave, Sinaloa. | `run_experimentos.py`, `pso_riego/pso.py`, `pso_riego/objetivo.py`, `demo_pso_riego.ipynb` |

---

## Estructura del repositorio

```text
Topicos-de-Inteligencia-artificial-/
├── Modulo_2/
│   ├── LEEME.txt
│   │
│   ├── # Scripts principales
│   ├── etapa1_validacion_datos.py
│   ├── rutas_iniciales.py
│   ├── recocido_simulado.py
│   ├── evaluacion_rendimiento.py
│   ├── visualizacion_resultados.py
│   ├── mapa_rutas.py
│   │
│   ├── # Datos de entrada
│   ├── datos_distribucion_tiendas.xlsx
│   ├── matriz_distancias.xlsx
│   ├── matriz_costos_combustible.xlsx
│   │
│   ├── # Resultados y métricas
│   ├── rutas_iniciales.csv
│   ├── rutas_optimizadas.csv
│   ├── historial_recocido.csv
│   ├── pruebas_rendimiento.csv
│   ├── mejor_prueba_rutas.csv
│   ├── resumen_rendimiento.txt
│   │
│   └── # Gráficas y mapa geoespacial
│       ├── grafica_distancia_por_centro.png
│       ├── grafica_rendimiento_30_pruebas.png
│       ├── grafica_convergencia_semilla_42.png
│       ├── grafica_comparacion_distancias.png
│       └── mapa_geoespacial_actualizado.html
│
├── Modulo_3/
│   └── 8 REYNAS.py
│
├── Modulo_4/
│   ├── README.md
│   ├── requirements.txt
│   ├── run_experimentos.py
│   ├── demo_pso_riego.ipynb
│   │
│   ├── # Datos de entrada
│   ├── datos/
│   │   └── guasave_cultivos.csv
│   │
│   ├── # Paquete principal
│   ├── pso_riego/
│   │   ├── __init__.py
│   │   ├── terreno.py
│   │   ├── objetivo.py
│   │   ├── pso.py
│   │   ├── baselines.py
│   │   ├── eficiencia.py
│   │   └── visual.py
│   │
│   ├── # Pruebas unitarias y funcionales
│   ├── tests/
│   │   └── test_pso_riego.py
│   │
│   └── # Resultados y figuras
│       └── resultados/
│           ├── e2_comparacion_guasave.csv
│           ├── resultados.json
│           ├── sensores_optimos_guasave.csv
│           └── figuras/
│               ├── 01_capas_guasave.png
│               ├── 02_soluciones_guasave.png
│               ├── 03_humedad_reconstruida.png
│               ├── 04_costo_metodos.png
│               ├── 05_ieh_metodos.png
│               ├── 06_convergencia.png
│               ├── 07_numero_sensores.png
│               ├── 08_escenarios_mapas.png
│               ├── 09_escenarios_costo.png
│               ├── 10_escenarios_ieh.png
│               └── 11_robustez_temporal.png
│
└── README.md
