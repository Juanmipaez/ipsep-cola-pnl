"""Subproblemas cuadráticos de cada eje (QPSC, documento ecs. (6)–(7)).

    min 1/2 v'Av - v'b   sujeto a las restricciones del eje.

Eje x: proyección del gradiente (N&W 16.7; Dwyer et al. 2006, Fig. 8 corregida).
Eje y: conjunto activo primal (N&W alg. 16.3).
"""
from dataclasses import dataclass

import numpy as np

# Tolerancias del QP interno
TOL_X = 1e-9            # gradiente proyectado (eje x)
MAX_ITER_X = 1000
TOL_ACTIVA_INI = 1e-10  # holgura para el conjunto de trabajo inicial (eje y)
TOL_PASO = 1e-10        # paso nulo
TOL_MULT = 1e-10        # multiplicador negativo
TOL_RAZON = 1e-14       # prueba de razón: solo a_i'p > esto


@dataclass
class ResultadoQP:
    """Solución de un QP de eje y su información de terminación."""

    v: np.ndarray              # solución (x o y)
    iteraciones: int
    tope: bool                 # True si se alcanzó el tope de seguridad
    multiplicadores: np.ndarray = None   # solo eje y: uno por restricción
    trabajo: list = None       # solo eje y: conjunto de trabajo final


def objetivo(v, A, b):
    """f(v) = 1/2 v'Av - v'b (objetivo de cada QP, (6)–(7))."""
    return 0.5 * v @ A @ v - v @ b


def gradiente_proyectado(x, grad, W):
    """x - recortar(x - grad, 0, W): mide estacionariedad del QP con cotas (N&W 16.7)."""
    return x - np.clip(x - grad, 0.0, W)


def qp_eje_x(A, b_x, x0, W, tol=TOL_X, max_iter=MAX_ITER_X):
    """QP del eje x (6) (solo cotas 0 <= x_i <= W) por proyección del gradiente.

    Pasos: grad = Ax - b_x; paso de Cauchy s = grad'grad / grad'A grad;
    xbar = recortar(x - s grad); d = xbar - x; alpha = min(-grad'd / d'Ad, 1).
    Parada: ||gradiente proyectado||_inf <= tol, o max_iter (se registra el tope).
    """
    x = np.clip(np.asarray(x0, float).copy(), 0.0, W)
    for it in range(max_iter + 1):
        grad = A @ x - b_x
        if np.max(np.abs(gradiente_proyectado(x, grad, W))) <= tol:
            return ResultadoQP(x, it, False)
        if it == max_iter:
            break
        gAg = grad @ A @ grad
        if gAg <= 0.0:          # solo ocurre si grad = 0 (1'grad = 0)
            return ResultadoQP(x, it, False)
        s = (grad @ grad) / gAg
        d = np.clip(x - s * grad, 0.0, W) - x
        dAd = d @ A @ d
        alpha = 1.0 if dAd <= 0.0 else min(-(grad @ d) / dAd, 1.0)
        x = x + alpha * d
    return ResultadoQP(x, max_iter, True)


def restricciones_y(inst):
    """Restricciones del eje y (7) como C y <= c (orden: m aristas, n pisos, n techos).

    Arista (u,v): y_v - y_u <= -g; piso: -y_i <= 0; techo: y_i <= H.
    """
    n, m = inst.n, inst.m
    C = np.zeros((m + 2 * n, n))
    c = np.zeros(m + 2 * n)
    for e, (u, v) in enumerate(inst.aristas):
        C[e, v], C[e, u], c[e] = 1.0, -1.0, -inst.g
    C[m:m + n] = -np.eye(n)
    C[m + n:] = np.eye(n)
    c[m + n:] = inst.H
    return C, c


def trabajo_inicial(C, c, y, tol=TOL_ACTIVA_INI):
    """Activas en y (holgura <= tol), filtradas de forma voraz para que sean independientes."""
    holgura = c - C @ y
    trabajo = []
    for i in np.flatnonzero(holgura <= tol):
        candidato = trabajo + [i]
        if np.linalg.matrix_rank(C[candidato]) == len(candidato):
            trabajo = candidato
    return trabajo


def qp_eje_y(A, b_y, y0, C, c, trabajo=None, max_iter=None):
    """QP del eje y (7) por conjunto activo primal (N&W alg. 16.3, con g(y) <= 0).

    En cada iteración resuelve con lstsq el sistema KKT (9) con igualdades en el conjunto
    de trabajo:  [A  C_W'; C_W  0] [Delta_y; lam_W] = [-(Ay - b_y); 0]  (en el código, p = Delta_y).
    `trabajo` permite el arranque en caliente; si es None, se calcula con trabajo_inicial.
    Tope de seguridad: 5 (número de restricciones) iteraciones.
    """
    y = np.asarray(y0, float).copy()
    n, nres = len(y), len(c)
    if max_iter is None:
        max_iter = 5 * nres
    W = list(trabajo_inicial(C, c, y) if trabajo is None else trabajo)
    lam_W = np.zeros(0)
    for it in range(1, max_iter + 1):
        grad = A @ y - b_y
        CW = C[W]
        nw = len(W)
        K = np.block([[A, CW.T], [CW, np.zeros((nw, nw))]])
        rhs = np.concatenate([-grad, np.zeros(nw)])
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
        p, lam_W = sol[:n], sol[n:]
        if np.max(np.abs(p)) <= TOL_PASO:
            if nw == 0 or lam_W.min() >= -TOL_MULT:
                return _resultado_y(y, it, False, W, lam_W, nres)
            W.pop(int(np.argmin(lam_W)))
            continue
        Cp = C @ p
        holgura = np.maximum(c - C @ y, 0.0)
        en_W = np.zeros(nres, bool)
        en_W[W] = True
        candidatas = np.flatnonzero((~en_W) & (Cp > TOL_RAZON))
        alpha, bloquea = 1.0, None
        if candidatas.size:
            razones = holgura[candidatas] / Cp[candidatas]
            j = int(np.argmin(razones))
            if razones[j] < 1.0:
                alpha, bloquea = razones[j], int(candidatas[j])
        y = y + alpha * p
        if bloquea is not None:
            W.append(bloquea)
    return _resultado_y(y, max_iter, True, W, lam_W if len(lam_W) == len(W) else np.zeros(len(W)), nres)


def _resultado_y(y, it, tope, W, lam_W, nres):
    """Empaqueta la solución del eje y con un multiplicador por restricción (0 fuera de W)."""
    lam = np.zeros(nres)
    lam[W] = lam_W
    return ResultadoQP(y, it, tope, lam, list(W))
