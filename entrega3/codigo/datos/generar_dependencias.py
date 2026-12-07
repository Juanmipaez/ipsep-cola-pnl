"""Genera datos/jupyter_server.csv: grafo de dependencias de jupyter-server.

Arista paquete -> dependencia (el paquete queda arriba). Recorrido desde la raíz con
importlib.metadata.requires; nombres normalizados (minúsculas, '-_.' -> '-'); se ignoran
los requisitos con 'extra' y los marcadores que no se cumplen en esta máquina; solo
paquetes instalados. Uso: python datos/generar_dependencias.py
"""
import platform
import re
from collections import deque
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

RAIZ = "jupyter-server"
SALIDA = Path(__file__).with_name("jupyter_server.csv")


def normalizar(nombre):
    """Nombre normalizado: minúsculas y '-_.' -> '-'."""
    return re.sub(r"[-_.]+", "-", nombre).lower()


def dependencias(paquete):
    """Dependencias directas instaladas de `paquete`, sin extras y con marcadores válidos."""
    deps = set()
    for texto in metadata.requires(paquete) or []:
        req = Requirement(texto)
        if req.marker is not None:
            if "extra" in str(req.marker):
                continue
            if not req.marker.evaluate():
                continue
        try:
            metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            continue
        deps.add(normalizar(req.name))
    return deps


def generar(raiz=RAIZ):
    """Recorrido en anchura desde la raíz; devuelve la lista ordenada de aristas (u, v)."""
    aristas, visitados, cola = set(), {raiz}, deque([raiz])
    while cola:
        u = cola.popleft()
        for v in dependencias(u):
            aristas.add((u, v))
            if v not in visitados:
                visitados.add(v)
                cola.append(v)
    return sorted(aristas)


def main():
    aristas = generar()
    with open(SALIDA, "w", encoding="utf-8") as f:
        f.write(f"# Dependencias de {RAIZ} {metadata.version(RAIZ)} "
                f"(Python {platform.python_version()}, {platform.system()}).\n")
        f.write("# Arista paquete -> dependencia; generado con datos/generar_dependencias.py.\n")
        f.write("u,v\n")
        for u, v in aristas:
            f.write(f"{u},{v}\n")
    print(f"{len(aristas)} aristas -> {SALIDA}")


if __name__ == "__main__":
    main()
