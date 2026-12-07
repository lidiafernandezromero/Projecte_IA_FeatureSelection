"""Estratègies de referència simples (secció 3.6): top-p, voraç i aleatòria.

Serveixen per saber si A* i Q-learning aporten una millora real.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .objective import FuncioObjectiu


@dataclass
class Solucio:
    """Resultat d'una execució d'un seleccionador."""

    nom: str
    sondes: list[str]
    puntuacio: float
    rellevancia_mitjana: float
    redundancia_mitjana: float
    temps_s: float
    extra: dict = field(default_factory=dict)  # estats explorats, episodis...


def _solucio(nom: str, S: list[str], fo: FuncioObjectiu, t0: float, **extra) -> Solucio:
    return Solucio(
        nom=nom,
        sondes=list(S),
        puntuacio=fo.puntuacio(S),
        rellevancia_mitjana=fo.rellevancia_mitjana(S),
        redundancia_mitjana=fo.redundancia_mitjana(S),
        temps_s=time.perf_counter() - t0,
        extra=extra,
    )


def top_p(fo: FuncioObjectiu) -> Solucio:
    """Les k sondes amb menor valor p (màxima rellevància, sense mirar redundància)."""
    t0 = time.perf_counter()
    S = list(fo.cand.valors_p.nsmallest(fo.k).index)
    return _solucio("top-p", S, fo, t0)


def voraç(fo: FuncioObjectiu) -> Solucio:
    """Afegeix en cada pas la sonda de menor cost d'acció c(S, i)."""
    t0 = time.perf_counter()
    S: list[str] = []
    while len(S) < fo.k:
        restants = [s for s in fo.cand.sondes if s not in S]
        millor = min(restants, key=lambda i: fo.cost_accio(frozenset(S), i))
        S.append(millor)
    return _solucio("voraç", S, fo, t0)


def aleatoria(fo: FuncioObjectiu, llavor: int = 0, repeticions: int = 1000) -> Solucio:
    """Mitjana de `repeticions` subconjunts aleatoris (retorna el primer com a exemple)."""
    t0 = time.perf_counter()
    rng = random.Random(llavor)
    mostres = [rng.sample(fo.cand.sondes, fo.k) for _ in range(repeticions)]
    punts = [fo.puntuacio(s) for s in mostres]
    return _solucio(
        "aleatòria", mostres[0], fo, t0,
        puntuacio_mitjana=sum(punts) / len(punts),
        puntuacio_max=max(punts),
        repeticions=repeticions,
    )
