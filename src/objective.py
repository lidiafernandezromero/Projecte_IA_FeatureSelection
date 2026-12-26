"""Funció objectiu comuna per a A*, Q-learning i les línies base (objectiu 3).

Un únic criteri en tres formes EXACTAMENT equivalents (per a |S| = k):

* puntuacio(S)            -> a MAXIMITZAR:  mitjana(r_i) - λ · mitjana_parelles(|ρ_ij|)
* cost_accio(S, i)        -> a MINIMITZAR (A*):
                               (1 - r_i)/k + λ · Σ_{j∈S} |ρ_ij| / C(k,2)
* recompensa_accio(S, i)  -> a MAXIMITZAR (Q-learning): -cost_accio(S, i)

Coherència A* / Q-learning / puntuació
--------------------------------------
Sumant els costos d'acció al llarg de qualsevol camí que construeix un
subconjunt S de k sondes s'obté
    Σ(1 - r_i)/k + λ·Σ_{parelles}|ρ_ij| / C(k,2) = 1 - puntuacio(S)
independentment de l'ordre (cada parella es penalitza una sola vegada, quan
s'hi afegeix la segona sonda). Així:
  - minimitzar el cost total  <=>  maximitzar la puntuació;
  - el cost d'un subconjunt és propietat del subconjunt, requisit perquè el
    conjunt tancat sobre frozensets d'A* sigui correcte;
  - la heurística segueix sent admissible (només usa els termes (1-r_i)/k).
Respecte a la fórmula de l'avantprojecte, c = (1-r_i) + λ·Σ|ρ_ij|, només
canvien les constants de normalització (1/k i 1/C(k,2)).
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np

from .filters import ConjuntCandidates

# Valors per defecte: triem 10 sondes i la redundància pesa 0,3
K_DEFECTE = 10
LAMBDA_DEFECTE = 0.3


class FuncioObjectiu:
    def __init__(
        self,
        candidates: ConjuntCandidates,
        lambda_redundancia: float = LAMBDA_DEFECTE,
        k: int = K_DEFECTE,
    ):
        # Guardem les candidates i els paràmetres
        self.cand = candidates
        self.lam = lambda_redundancia
        self.k = k
        # Pesos per fer mitjanes: k sondes i k*(k-1)/2 parelles (45 si k=10)
        self._w_rel = 1.0 / k
        self._w_red = 1.0 / (k * (k - 1) / 2) if k > 1 else 0.0
        # Rellevància com a diccionari per consultar-la més ràpid
        self._r = candidates.rellevancia.to_dict()
        self._rho = candidates.corr_abs

    # ------------------------------------------------------------------ #
    # Components del subconjunt
    # ------------------------------------------------------------------ #
    def rellevancia_mitjana(self, S: Iterable[str]) -> float:
        # Mitjana de la rellevància de les sondes triades
        S = list(S)
        return float(np.mean([self._r[s] for s in S])) if S else 0.0

    def redundancia_mitjana(self, S: Iterable[str]) -> float:
        """Correlació absoluta mitjana entre totes les parelles de S."""
        S = list(S)
        # Amb menys de 2 sondes no hi ha parelles, i no hi ha redundància
        if len(S) < 2:
            return 0.0
        return float(np.mean([self._rho.at[a, b] for a, b in combinations(S, 2)]))

    # ------------------------------------------------------------------ #
    # Forma 1: puntuació (maximitzar) -- idèntica a la del notebook
    # ------------------------------------------------------------------ #
    def puntuacio(self, S: Iterable[str]) -> float:
        S = list(S)
        if not S:
            return 0.0
        # Puntuació = rellevància - lambda * redundància (com més alta, millor)
        return self.rellevancia_mitjana(S) - self.lam * self.redundancia_mitjana(S)

    # ------------------------------------------------------------------ #
    # Forma 2: cost (minimitzar) per a A*
    # ------------------------------------------------------------------ #
    def cost_accio(self, S: frozenset[str] | set[str], i: str) -> float:
        """c(S, i) = (1 - r_i)/k + λ · Σ_{j∈S} |ρ_ij| / C(k,2)."""
        # Correlació de la sonda nova amb les que ja tenim
        redundancia = sum(self._rho.at[i, j] for j in S)
        # Cost alt si la sonda és poc rellevant o molt semblant a les altres
        return (1.0 - self._r[i]) * self._w_rel + self.lam * self._w_red * redundancia

    def cost_subconjunt(self, S: Iterable[str]) -> float:
        """Suma de costos d'acció per a qualsevol ordre d'inserció.

        Per a |S| = k val exactament 1 - puntuacio(S).
        """
        S = list(S)
        # Mateix càlcul, però per a tot el conjunt de cop
        cost_rel = sum(1.0 - self._r[s] for s in S) * self._w_rel
        cost_red = sum(self._rho.at[a, b] for a, b in combinations(S, 2))
        return cost_rel + self.lam * self._w_red * cost_red

    # ------------------------------------------------------------------ #
    # Forma 3: recompensa per a Q-learning
    # ------------------------------------------------------------------ #
    def recompensa_accio(self, S: frozenset[str] | set[str], i: str) -> float:
        # Q-learning maximitza la recompensa, per això és el cost en negatiu
        return -self.cost_accio(S, i)

    # ------------------------------------------------------------------ #
    # Heurística admissible per a A*
    # ------------------------------------------------------------------ #
    def heuristica(self, S: frozenset[str]) -> float:
        """h(S): suma dels (k-|S|) menors (1 - r_i)/k entre sondes disponibles.

        Admissible: ignora la redundància futura (>= 0), per tant no sobreestima.
        """
        # Sondes que falten per arribar a k
        falten = self.k - len(S)
        if falten <= 0:
            return 0.0
        # Suposem que afegirem les més rellevants i sense redundància:
        # sent optimistes, mai sobreestimem el cost real
        disponibles = sorted(1.0 - self._r[s] for s in self.cand.sondes if s not in S)
        return float(sum(disponibles[:falten])) * self._w_rel

    def es_terminal(self, S: frozenset[str] | set[str]) -> bool:
        # Hem acabat quan ja tenim k sondes
        return len(S) == self.k