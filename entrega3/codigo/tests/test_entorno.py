"""El paquete y las bibliotecas del entorno se importan."""


def test_importa_ipsep():
    import ipsep  # noqa: F401


def test_importa_bibliotecas():
    import matplotlib  # noqa: F401
    import networkx  # noqa: F401
    import numpy  # noqa: F401
    import scipy  # noqa: F401
