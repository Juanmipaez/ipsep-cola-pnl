"""Tablas del notebook: tabla_markdown convierte T1-T9 sin perder columnas."""
import pytest

from ipsep import graficas

TABLAS = ["T1_instancias", "T2_resultados", "T3_variables_receta", "T4_kkt",
          "T5_multiplicadores_receta", "T6_restricciones", "T7_arranques",
          "T8_sensibilidad_g", "T9_tolerancias"]


@pytest.mark.parametrize("nombre", TABLAS)
def test_tabla_markdown(nombre):
    alineacion, filas = graficas.leer_tabla_tex(nombre)
    assert len(filas) >= 2
    assert all(len(f) == len(alineacion) for f in filas)
    lineas = graficas.tabla_markdown(nombre).splitlines()
    assert len(lineas) == len(filas) + 1
    # Mismo número de columnas en todas las filas (las barras escapadas no separan celdas).
    assert {l.count("|") - l.count(r"\|") for l in lineas} == {len(alineacion) + 1}
