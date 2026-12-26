"""Estratègies de referència simples (secció 3.6): top-p, voraç i aleatòria.

Serveixen per saber si A* i Q-learning aporten una millora real.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .objective import FuncioObjectiu


# Guardem tots els mètodes amb el mateix format per poder comparar-los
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


# Funció auxiliar: calcula les mètriques i el temps per no repetir codi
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
    # t0: instant inicial, per mesurar el temps
    t0 = time.perf_counter()
    # Agafem directament les k sondes amb el valor p més petit
    S = list(fo.cand.valors_p.nsmallest(fo.k).index)
    return _solucio("top-p", S, fo, t0)


def voraç(fo: FuncioObjectiu) -> Solucio:
    """Afegeix en cada pas la sonda de menor cost d'acció c(S, i)."""
    t0 = time.perf_counter()
    # Comencem amb el conjunt buit
    S: list[str] = []
    # Afegim sondes una a una fins a tenir-ne k
    while len(S) < fo.k:
        # Sondes que encara no s'han triat
        restants = [s for s in fo.cand.sondes if s not in S]
        # Triem la de menys cost ara mateix (no es torna enrere,
        # per això no sempre troba l'òptim)
        millor = min(restants, key=lambda i: fo.cost_accio(frozenset(S), i))
        S.append(millor)
    return _solucio("voraç", S, fo, t0)


def aleatoria(fo: FuncioObjectiu, llavor: int = 0, repeticions: int = 1000) -> Solucio:
    """Mitjana de `repeticions` subconjunts aleatoris (retorna el primer com a exemple)."""
    t0 = time.perf_counter()
    # Amb la llavor, els resultats es poden repetir
    rng = random.Random(llavor)
    # Generem molts subconjunts de k sondes a l'atzar
    mostres = [rng.sample(fo.cand.sondes, fo.k) for _ in range(repeticions)]
    # Puntuació de cadascun
    punts = [fo.puntuacio(s) for s in mostres]
    # Les mètriques principals són les del primer subconjunt (exemple);
    # la mitjana i el màxim de tots es guarden a 'extra'
    return _solucio(
        "aleatòria", mostres[0], fo, t0,
        puntuacio_mitjana=sum(punts) / len(punts),
        puntuacio_max=max(punts),
        repeticions=repeticions,
    )