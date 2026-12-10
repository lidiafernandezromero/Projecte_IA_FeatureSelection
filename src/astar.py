"""Cerca A* per seleccionar un subconjunt de k sondes.

Cada estat representa les sondes seleccionades i cada acció
consisteix a afegir una nova sonda al subconjunt.
"""
import heapq
import time
from itertools import count
import numpy as np

from .baselines import Solucio, _solucio, voraç
from .objective import FuncioObjectiu


class AStar:

    def __init__(self, fo: FuncioObjectiu):
        self.fo = fo
        self.sondes = list(fo.cand.sondes)

        # Convertim les dades a NumPy per accelerar els càlculs
        self._idx = {s: i for i, s in enumerate(self.sondes)}
        self._r = fo.cand.rellevancia.loc[self.sondes].to_numpy(dtype=float)
        self._rho = fo.cand.corr_abs.loc[self.sondes, self.sondes].to_numpy(dtype=float)

    # H1: heurística original de la funció objectiu
    def heuristica_h1(self, S: frozenset[str]) -> float:
        return self.fo.heuristica(S)

    # H2: tenim en compte la redundància amb les sondes seleccionades
    def heuristica_h2(self, S: frozenset[str]) -> float:
        fo = self.fo
        falten = fo.k - len(S)

        if falten <= 0:
            return 0.0

        costos = []

        for i in fo.cand.sondes:
            if i not in S:
                costos.append(fo.cost_accio(S, i))

        costos.sort()

        return sum(costos[:falten])

    # H2 amb NumPy: mateixa heurística amb càlculs vectoritzats
    def heuristica_h2_numpy(self, S: frozenset[str]) -> float:
        fo = self.fo
        falten = fo.k - len(S)

        if falten <= 0:
            return 0.0

        # Índexs de les sondes seleccionades
        sel = [self._idx[s] for s in S]

        # Calculem la redundància de totes les candidates
        redundancia = self._rho[:, sel].sum(axis=1) if sel else 0.0

        # Cost d'afegir cada sonda al subconjunt
        costos = (1.0 - self._r) * fo._w_rel + fo.lam * fo._w_red * redundancia

        # Excloem les sondes que ja estan seleccionades
        disponibles = np.ones(len(self.sondes), dtype=bool)
        disponibles[sel] = False

        # Sumem els costos més petits de les sondes disponibles
        costos = np.sort(costos[disponibles])

        return float(costos[:falten].sum())

    # H3: adaptem l'heurística a l'ordre dels successors
    def heuristica_h3_numpy(self, S: frozenset[str]) -> float:
        fo = self.fo
        falten = fo.k - len(S)

        if falten <= 0:
            return 0.0

        # Índexs de les sondes seleccionades
        sel = [self._idx[s] for s in S]
        ultim = max(sel, default=-1)

        # Només considerem les sondes posteriors
        inici = ultim + 1

        if len(self.sondes) - inici < falten:
            return float("inf")

        # Calculem la redundància amb les sondes seleccionades
        redundancia = self._rho[inici:, sel].sum(axis=1) if sel else 0.0

        # Calculem els costos de les sondes disponibles
        costos = (1.0 - self._r[inici:]) * fo._w_rel
        costos += fo.lam * fo._w_red * redundancia

        # Sumem els costos més petits
        costos = np.sort(costos)

        return float(costos[:falten].sum())

    # Seleccionem l'heurística que utilitzarem durant la cerca
    def heuristica(self, S: frozenset[str]) -> float:
        return self.heuristica_h3_numpy(S)
    
    def seleccionar(self) -> Solucio:
        fo = self.fo
        t0 = time.perf_counter()

        # Comprovem que els paràmetres siguin vàlids
        if not 1 <= fo.k <= len(fo.cand.sondes) or fo.lam < 0:
            raise ValueError("Paràmetres no vàlids")

        # Estat inicial: conjunt buit de sondes
        inicial = frozenset()
        ordre = count()

        # Obtenim una primera solució amb el mètode voraç
        sol_vorac = voraç(fo)
        cota_superior = fo.cost_subconjunt(sol_vorac.sondes)

        # Inicialitzem les estructures de la cerca
        oberts = [(self.heuristica(inicial), next(ordre), inicial)]        
        tancats = set()
        costos = {inicial: 0.0}

        # Comptadors per analitzar el rendiment
        generats = 1
        expandits = 0
        max_oberts = 1
        podats = 0

        while oberts:
            # Extraiem l'estat amb menor f
            _, _, S = heapq.heappop(oberts)

            if S in tancats:
                continue

            # Comprovem si hem seleccionat k sondes
            if fo.es_terminal(S):
                return _solucio(
                    "A*", sorted(S), fo, t0,
                    cost_total=costos[S],
                    estats_expandits=expandits,
                    estats_generats=generats,
                    max_oberts=max_oberts,
                    estats_podats=podats,
                    cota_superior=cota_superior
                )

            tancats.add(S)
            expandits += 1

            # Busquem l'última sonda seleccionada
            ultim = max((self._idx[s] for s in S), default=-1)

            # Comprovem quantes sondes falten per seleccionar
            falten = fo.k - len(S)
            limit = len(self.sondes) - falten + 1

            # Generem només successors que es puguin completar
            for i in self.sondes[ultim + 1:limit]:

                successor = S | {i}

                # Calculem el cost acumulat i l'heurística
                g = costos[S] + fo.cost_accio(S, i)
                h = self.heuristica(successor)
                f = g + h

                # Descartem els successors que no poden millorar la solució voraç
                if f > cota_superior + 1e-9:
                    podats += 1
                    continue

                costos[successor] = g

                # Afegim el successor a la cua de prioritat
                heapq.heappush(oberts, (f, next(ordre), successor))
                generats += 1

            max_oberts = max(max_oberts, len(oberts))

        raise RuntimeError("No s'ha trobat cap solució")

