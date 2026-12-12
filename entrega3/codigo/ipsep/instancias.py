"""Instancias de (P): carga del grafo, parámetros y verificación de supuestos.

Convenciones (documento, ecs. (1)–(4)): arista (u, v) apunta hacia abajo, y_v - y_u + g <= 0 (2);
d_ij = L * delta_ij con delta en el grafo SIN dirección; w_ij = d_ij^{-2}.
Los nodos se indexan en orden alfabético.
"""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

DATOS = Path(__file__).resolve().parent.parent / "datos"


def cargar_aristas(ruta):
    """Lee un CSV de aristas (columnas u,v; líneas con '#' son comentarios)."""
    with open(ruta, encoding="utf-8") as f:
        filas = [linea for linea in f if not linea.lstrip().startswith("#")]
    lector = csv.DictReader(filas)
    return [(fila["u"].strip(), fila["v"].strip()) for fila in lector]


def longitud_hacia_abajo(G):
    """ell(v): número de aristas del camino dirigido más largo que sale de v (punto inicial (11))."""
    ell = {}
    for v in reversed(list(nx.topological_sort(G))):
        ell[v] = max((ell[s] + 1 for s in G.successors(v)), default=0)
    return ell


@dataclass
class Instancia:
    """Datos de (P), ecs. (1)–(4), para un grafo G=(V,E) y parámetros L, g, W, H."""

    nombre: str
    nodos: list            # nombres, orden alfabético; el índice i es la posición
    aristas: list          # pares de índices (u, v)
    L: float
    g: float
    W: float
    H: float
    delta: np.ndarray      # delta_ij, camino más corto sin dirección
    d: np.ndarray          # d_ij = L delta_ij
    w: np.ndarray          # w_ij = d_ij^{-2} (0 en la diagonal)
    ell: np.ndarray        # ell(v) por índice
    k: int                 # camino dirigido más largo
    D: int                 # diámetro del grafo sin dirección
    lienzo: str = "holgado"
    G: nx.DiGraph = field(default=None, repr=False)

    @property
    def n(self):
        return len(self.nodos)

    @property
    def m(self):
        return len(self.aristas)


def lado_lienzo(L, g, k, D, lienzo):
    """Lado W = H del lienzo: holgado 2 max(L D, k g); ajustado k g."""
    if lienzo == "holgado":
        return 2.0 * max(L * D, k * g)
    if lienzo == "ajustado":
        return float(k * g)
    raise ValueError(f"lienzo desconocido: {lienzo}")


def crear_instancia(aristas_nombres, nombre, L=1.0, g=1.0, lienzo="holgado"):
    """Construye la instancia: delta, d y w de (1), ell, k, D y el lienzo W = H."""
    G = nx.DiGraph(aristas_nombres)
    nodos = sorted(G.nodes)
    indice = {v: i for i, v in enumerate(nodos)}
    n = len(nodos)

    U = G.to_undirected()
    delta = np.zeros((n, n))
    for a, dist in nx.all_pairs_shortest_path_length(U):
        for b, l in dist.items():
            delta[indice[a], indice[b]] = l
    d = L * delta
    w = np.zeros((n, n))
    fuera = ~np.eye(n, dtype=bool)
    w[fuera] = d[fuera] ** -2.0

    ell_dic = longitud_hacia_abajo(G)
    ell = np.array([ell_dic[v] for v in nodos], dtype=int)
    k = int(ell.max())
    D = int(delta.max())
    W = H = lado_lienzo(L, g, k, D, lienzo)
    aristas = [(indice[u], indice[v]) for u, v in aristas_nombres]
    return Instancia(nombre, nodos, aristas, L, g, W, H, delta, d, w, ell, k, D, lienzo, G)


def cargar_instancia(archivo, nombre=None, **kw):
    """Carga un CSV de `datos/` y construye la instancia (kw: L, g, lienzo)."""
    ruta = Path(archivo)
    if not ruta.is_absolute():
        ruta = DATOS / ruta
    return crear_instancia(cargar_aristas(ruta), nombre or ruta.stem, **kw)


def receta(**kw):
    """Instancia de ilustración: receta de arepas con queso."""
    return cargar_instancia("receta.csv", "receta", **kw)


def jupyter_server(**kw):
    """Instancia principal: dependencias de jupyter-server."""
    return cargar_instancia("jupyter_server.csv", "jupyter-server", **kw)


def verificar_supuestos(inst):
    """Supuestos 1, 2 y 4 de la Entrega 1: acíclico, conexo sin dirección, H >= k g, W > 0.

    Devuelve un diccionario con cada verificación; lanza ValueError si alguna falla.
    """
    res = {
        "aciclico": nx.is_directed_acyclic_graph(inst.G),
        "conexo": nx.is_connected(inst.G.to_undirected()),
        "H>=kg": inst.H >= inst.k * inst.g - 1e-12,
        "W>0": inst.W > 0,
    }
    fallas = [c for c, ok in res.items() if not ok]
    if fallas:
        raise ValueError(f"{inst.nombre}: no cumple {fallas}")
    return res
