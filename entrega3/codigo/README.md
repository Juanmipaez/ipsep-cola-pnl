# Código — Entrega 3: IPSep-CoLa como problema de programación no lineal

Solución numérica de (P): ubicar los nodos de un grafo dirigido acíclico en el plano minimizando el estrés $\sigma$, con aristas hacia abajo ($y_v-y_u+g\le0$) y dentro del lienzo $[0,W]\times[0,H]$. Método: mayorización del estrés con un programa cuadrático por eje. El eje $x$ se resuelve con proyección del gradiente y el eje $y$ con conjunto activo primal.

## Reproducir todo

Desde esta carpeta (`codigo/`):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/correr_todo.py      # ≈30 s: figuras, animaciones y tablas en resultados/
```

Además:

```bash
python -m pytest                   # pruebas (52)
jupyter lab notebooks/demo.ipynb   # vitrina en el orden del documento: importa y muestra
```

Probado con Python 3.14.10 en Linux, procesador Intel Core Ultra 9 275HX. Los tiempos de ejecución (`time.perf_counter`, sin contar gráficas) dependen de la máquina. Los demás números no dependen de ella: todo lo aleatorio usa la semilla 2026.

## Estructura

```
codigo/
├── ipsep/                  paquete con toda la lógica
│   ├── instancias.py       carga del grafo; δ, d, w, ℓ(v), k, D; lienzo W = H; supuestos
│   ├── estres.py           σ, ∇σ, A, B(z), hessiana numérica de σ
│   ├── qp.py               QP del eje x (proyección del gradiente) y del eje y (conjunto activo)
│   ├── mayorizacion.py     punto inicial, bucle externo, variante sin restricciones, análisis
│   ├── kkt.py              factibilidad, activas, multiplicadores (NNLS), LICQ, segundo orden
│   └── graficas.py         figuras, animaciones y escritura de tablas (CSV y .tex)
├── datos/
│   ├── receta.csv          receta de arepas con queso (10 nodos, 10 aristas)
│   ├── jupyter_server.csv  dependencias de jupyter-server (49 nodos, 76 aristas)
│   └── generar_dependencias.py
├── scripts/correr_todo.py  regenera TODOS los resultados
├── notebooks/demo.ipynb    vitrina, sin lógica propia
├── tests/                  pruebas con pytest
├── resultados/             figuras/ (F2–F7), animaciones/ (A1–A2), tablas/ (T1–T9)
├── requirements.txt        versiones fijadas
└── pyproject.toml          configuración de pytest
```

## Datos

- `receta.csv` se escribió a mano.
- `jupyter_server.csv` se generó con `python datos/generar_dependencias.py`, a partir de los metadatos de los paquetes instalados (jupyter-server 2.21.1). Si se regenera con otras versiones, el grafo puede cambiar; para obtener el mismo hay que instalar las versiones fijadas en `requirements.txt`.

## Bibliotecas

| Biblioteca | Uso |
|---|---|
| NumPy | álgebra lineal; `numpy.linalg.lstsq` (mínimos cuadrados por SVD, LAPACK `gelsd`) en el conjunto activo y en la variante sin restricciones |
| SciPy | `scipy.optimize.nnls` (conjunto activo de Lawson y Hanson, 1974) para los multiplicadores; `scipy.linalg.null_space`; `scipy.optimize.minimize(method="SLSQP")` solo como control en las pruebas |
| NetworkX | caminos más cortos, orden topológico, verificación de supuestos |
| Matplotlib | figuras y animaciones (GIF con Pillow) |
| pytest | pruebas |
