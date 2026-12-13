"""Proves de comparar.py: mètriques d'un subconjunt, solapament i coherència amb la funció objectiu."""
import numpy as np
import pandas as pd

from comparar import jaccard, metriques_subconjunt, mostra_aleatoria


def _dades_petites():
    """Quatre sondes sintètiques amb rellevàncies i correlacions conegudes."""
    sondes = ["a", "b", "c", "d"]
    r = pd.Series([0.8, 0.6, 0.4, 0.2], index=sondes)
    rho = pd.DataFrame(
        [[1, .5, .1, .0], [.5, 1, .2, .1], [.1, .2, 1, .3], [.0, .1, .3, 1]],
        index=sondes, columns=sondes,
    )
    return r, rho


def test_metriques_subconjunt_calcul_a_ma():
    r, rho = _dades_petites()
    rel, red, punt = metriques_subconjunt(["a", "b", "c"], r, rho, lam=0.3)
    assert np.isclose(rel, 0.6)                       # (0.8+0.6+0.4)/3
    assert np.isclose(red, (0.5 + 0.1 + 0.2) / 3)     # parelles ab, ac, bc
    assert np.isclose(punt, rel - 0.3 * red)


def test_jaccard():
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0
    assert np.isclose(jaccard({"a", "b"}, {"b", "c"}), 1 / 3)


def test_mostra_aleatoria_reproduible_i_acotada():
    r, rho = _dades_petites()
    x = mostra_aleatoria(r, rho, 0.3, k=2, repeticions=50)
    y = mostra_aleatoria(r, rho, 0.3, k=2, repeticions=50)
    assert x == y                                     # mateixa llavor -> mateix resultat
    assert x["puntuacio"] <= x["puntuacio_max"]
