"""Bucle externo de la mayorización (documento, ec. (5)) y punto inicial (11).

En cada iteración externa t: B^t = B(x^t, y^t); b_x^t = B^t x^t, b_y^t = B^t y^t (8); se resuelven
el QP del eje x (proyección del gradiente) y el del eje y (conjunto activo), cada uno
hasta su tolerancia. Una evaluación de sigma por iteración externa.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from . import estres, qp

TOL_EXTERNA = 1e-6     # disminución relativa del estrés
MAX_ITER_EXTERNA = 1000
TOL_ACTIVA_X = 1e-10   # para contar cotas activas en x en el historial (como en qp.py)


def punto_inicial(inst):
    """Punto inicial (11): pisos centrados y x repartidas por orden alfabético.

    y_v = g ell(v) + (H - k g)/2;  en cada piso, x_v = W (j+1)/(c+1) para el j-ésimo
    de los c nodos del piso (los índices ya están en orden alfabético).
    """
    y = inst.g * inst.ell + (inst.H - inst.k * inst.g) / 2.0
    x = np.empty(inst.n)
    for piso in np.unique(inst.ell):
        nodos = np.flatnonzero(inst.ell == piso)
        c = len(nodos)
        x[nodos] = inst.W * (np.arange(c) + 1) / (c + 1)
    return x, y.astype(float)


@dataclass
class Resultado:
    """Solución del bucle externo y su historial."""

    x: np.ndarray
    y: np.ndarray
    sigma: float
    estado: str                  # "convergió" o "máximo de iteraciones"
    iteraciones: int             # iteraciones externas = evaluaciones de sigma tras sigma^0
    tiempo: float                # segundos (time.perf_counter), sin gráficas
    aumento: bool = False        # True si se paró porque sigma subió por redondeo
    multiplicadores_y: np.ndarray = None   # del último QP del eje y
    trabajo_y: list = None
    historial: dict = field(default_factory=dict)


def _historial_vacio():
    return {"sigma": [], "it_x": [], "it_y": [], "tope_x": [], "tope_y": [],
            "activas_x": [], "activas_y": [], "tiempo": [], "x": [], "y": []}


def resolver(inst, x0=None, y0=None, tol=TOL_EXTERNA, max_iter=MAX_ITER_EXTERNA):
    """Resuelve (P) por mayorización con restricciones: QP (6)–(7) en cada iteración externa t.

    Parada: (sigma^t - sigma^{t+1}) / sigma^t < tol (también si es negativa: se registra),
    o max_iter iteraciones externas.
    """
    if x0 is None or y0 is None:
        x0, y0 = punto_inicial(inst)
    x, y = np.asarray(x0, float).copy(), np.asarray(y0, float).copy()
    A = estres.matriz_A(inst.w)
    C, c = qp.restricciones_y(inst)
    trabajo = None
    h = _historial_vacio()
    t0 = time.perf_counter()
    s = estres.sigma(x, y, inst.d, inst.w)
    _registrar(h, s, 0, 0, False, False, x, y, inst.W, 0, time.perf_counter() - t0)
    estado, aumento, t, lam = "máximo de iteraciones", False, 0, np.zeros(len(c))
    for t in range(1, max_iter + 1):
        B = estres.matriz_B(x, y, inst.d, inst.w)
        rx = qp.qp_eje_x(A, B @ x, x, inst.W)
        ry = qp.qp_eje_y(A, B @ y, y, C, c, trabajo=trabajo)
        x, y, trabajo, lam = rx.v, ry.v, ry.trabajo, ry.multiplicadores
        s_nuevo = estres.sigma(x, y, inst.d, inst.w)
        _registrar(h, s_nuevo, rx.iteraciones, ry.iteraciones, rx.tope, ry.tope,
                   x, y, inst.W, len(trabajo), time.perf_counter() - t0)
        disminucion = (s - s_nuevo) / s
        s = s_nuevo
        if disminucion < tol:
            estado, aumento = "convergió", disminucion < 0
            break
    return Resultado(x, y, s, estado, t, h["tiempo"][-1], aumento, lam, trabajo, h)


def resolver_sin_restricciones(inst, x0=None, y0=None, tol=TOL_EXTERNA, max_iter=MAX_ITER_EXTERNA):
    """Mayorización sin restricciones (Gansner et al. 2005): A x = b_x^t, A y = b_y^t con lstsq.

    Mismo punto inicial y misma parada que `resolver`.
    """
    if x0 is None or y0 is None:
        x0, y0 = punto_inicial(inst)
    x, y = np.asarray(x0, float).copy(), np.asarray(y0, float).copy()
    A = estres.matriz_A(inst.w)
    h = _historial_vacio()
    t0 = time.perf_counter()
    s = estres.sigma(x, y, inst.d, inst.w)
    _registrar(h, s, 0, 0, False, False, x, y, None, 0, time.perf_counter() - t0)
    estado, aumento, t = "máximo de iteraciones", False, 0
    for t in range(1, max_iter + 1):
        B = estres.matriz_B(x, y, inst.d, inst.w)
        x = np.linalg.lstsq(A, B @ x, rcond=None)[0]
        y = np.linalg.lstsq(A, B @ y, rcond=None)[0]
        s_nuevo = estres.sigma(x, y, inst.d, inst.w)
        _registrar(h, s_nuevo, 1, 1, False, False, x, y, None, 0, time.perf_counter() - t0)
        disminucion = (s - s_nuevo) / s
        s = s_nuevo
        if disminucion < tol:
            estado, aumento = "convergió", disminucion < 0
            break
    return Resultado(x, y, s, estado, t, h["tiempo"][-1], aumento, historial=h)


# --------------------------------------------------------------------------
# Análisis complementarios: solo corren el mismo código con otros datos.
# --------------------------------------------------------------------------
SEMILLA = 2026
N_ARRANQUES = 30
TOL_DISTINTOS = 1e-5     # valores finales distintos si difieren más que esto (relativo)
RAZONES_G = (0.25, 0.5, 0.75, 1.0, 1.25)
TOLERANCIAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def arranques_aleatorios(inst, cuantos=N_ARRANQUES, semilla=SEMILLA):
    """Arranques aleatorios: y por pisos (factible) y x uniforme en [0, W]; devuelve las corridas."""
    rng = np.random.default_rng(semilla)
    _, y0 = punto_inicial(inst)
    return [resolver(inst, rng.uniform(0.0, inst.W, inst.n), y0) for _ in range(cuantos)]


def contar_distintos(valores, tol_rel=TOL_DISTINTOS):
    """Número de valores finales distintos: se agrupan los que difieren <= tol_rel (relativo)."""
    v = np.sort(np.asarray(valores))
    grupos, ref = 1, v[0]
    for s in v[1:]:
        if (s - ref) / ref > tol_rel:
            grupos, ref = grupos + 1, s
    return grupos


def sensibilidad_g(fabrica, razones=RAZONES_G):
    """Resuelve con g = (g/L) L y lienzo holgado recalculado; devuelve [(g/L, inst, res)]."""
    salida = []
    for r in razones:
        inst = fabrica(g=r * 1.0, L=1.0, lienzo="holgado")
        salida.append((r, inst, resolver(inst)))
    return salida


def barrido_tolerancias(inst, tolerancias=TOLERANCIAS):
    """Resuelve (P) con cada tolerancia externa; devuelve [(tol, res)]."""
    return [(t, resolver(inst, tol=t)) for t in tolerancias]


def longitud_media_arista(inst, x, y):
    """Longitud media de las aristas dibujadas, dividida por L."""
    largos = [np.hypot(x[u] - x[v], y[u] - y[v]) for u, v in inst.aristas]
    return float(np.mean(largos) / inst.L)


def aristas_incumplidas(inst, x, y):
    """Sin restricciones: (aristas hacia arriba, aristas hacia abajo con separación < g)."""
    sep = np.array([y[u] - y[v] for u, v in inst.aristas])
    return int(np.sum(sep < 0)), int(np.sum((sep >= 0) & (sep < inst.g)))


def _registrar(h, s, it_x, it_y, tope_x, tope_y, x, y, W, activas_y, t):
    """Agrega una fila al historial."""
    h["sigma"].append(s)
    h["it_x"].append(it_x)
    h["it_y"].append(it_y)
    h["tope_x"].append(tope_x)
    h["tope_y"].append(tope_y)
    h["activas_x"].append(0 if W is None else
                          int(np.sum((x <= TOL_ACTIVA_X) | (x >= W - TOL_ACTIVA_X))))
    h["activas_y"].append(activas_y)
    h["tiempo"].append(t)
    h["x"].append(x.copy())
    h["y"].append(y.copy())
