# Disposición de grafos con restricciones de separación como problema de programación no lineal

Proyecto del curso **Programación No Lineal**, Universidad Nacional de Colombia. Autor: Juan Miguel Paez Tatis.

Se formula, analiza y resuelve el problema de IPSep-CoLa (Dwyer, Koren y Marriott, 2006): ubicar los nodos de un grafo dirigido acíclico en el plano minimizando el estrés $\sigma$, con todas las aristas apuntando hacia abajo y el dibujo dentro de un lienzo $[0,W]\times[0,H]$. Se resuelve por mayorización del estrés, con un programa cuadrático por eje: proyección del gradiente para $x$ y conjunto activo primal para $y$.

## Entregas

| Entrega | Contenido | Documento |
|---|---|---|
| 1 | Planteamiento y formulación del problema | [`entrega1/main.pdf`](entrega1/main.pdf) |
| 2 | Análisis teórico, condiciones KKT y selección de algoritmos | [`entrega2/main.pdf`](entrega2/main.pdf) |
| 3 | Implementación, solución numérica y análisis de resultados | [`entrega3/documento/main.pdf`](entrega3/documento/main.pdf) |

Video de la Entrega 3: <https://youtu.be/DTKpYs5cpV4>.

## Reproducir los resultados de la Entrega 3

Requiere **Python 3.14** (las versiones de `requirements.txt` están fijadas para Python 3.14.10). Desde `entrega3/codigo/`:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/correr_todo.py      # ≈30 s: figuras, animaciones y tablas en resultados/
python -m pytest                   # pruebas
jupyter lab notebooks/demo.ipynb   # cuaderno de demostración
```

Los resultados ya generados están en `entrega3/codigo/resultados/`, y el cuaderno se guardó con sus salidas, así que se pueden ver sin ejecutar nada. Más detalles en [`entrega3/codigo/README.md`](entrega3/codigo/README.md).

## Estructura

```
├── entrega1/              documento LaTeX (secciones/, figuras/) y main.pdf
├── entrega2/              documento LaTeX (secciones/) y main.pdf
└── entrega3/
    ├── documento/         documento LaTeX (secciones/) y main.pdf
    └── codigo/
        ├── ipsep/         paquete con toda la lógica (estrés, QP, mayorización, KKT, gráficas)
        ├── scripts/       correr_todo.py: regenera figuras, animaciones y tablas
        ├── tests/         pruebas (pytest)
        ├── notebooks/     demo.ipynb: importa y muestra, en el orden del documento
        ├── datos/         grafos de entrada (receta y dependencias de jupyter-server)
        └── resultados/    figuras, animaciones y tablas (CSV y .tex)
```

## Compilar los documentos

Cada documento se compila con `latexmk main.tex` desde su carpeta (XeLaTeX, configurado en `.latexmkrc`; los auxiliares van a `build/`). Las fuentes STIX Two van en `tipografia/` (licencia SIL Open Font License). El documento de la Entrega 3 toma las tablas y figuras directamente de `entrega3/codigo/resultados/`.

Los artículos citados no se incluyen por derechos de autor; las referencias completas están en el `refs.bib` de cada entrega.
