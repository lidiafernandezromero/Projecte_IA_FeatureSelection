
"""Cerca A* per seleccionar un subconjunt de k sondes.

Cada estat representa les sondes que hem seleccionat fins al
moment i cada acció consisteix a afegir una nova sonda.
"""

import heapq
import time
import numpy as np

from .baselines import Solucio, _solucio, voraç
from .objective import FuncioObjectiu


class AStar:
    def __init__(self, fo: FuncioObjectiu):
        self.fo = fo
        self.sondes = list(fo.cand.sondes)

        # Guardem l'índex que correspon a cada sonda
        self._idx = {}

        for index, sonda in enumerate(self.sondes):
            self._idx[sonda] = index

        # Passem les dades a arrays de NumPy per fer els càlculs més ràpidament
        self._r = fo.cand.rellevancia.loc[self.sondes].to_numpy(dtype=float)
        self._rho = fo.cand.corr_abs.loc[self.sondes, self.sondes].to_numpy(dtype=float)

    # H1: utilitzem l'heurística definida a la funció objectiu, que només té en compte la rellevància
    def heuristica_h1(self, S: frozenset[str]) -> float:
        h = self.fo.heuristica(S)

        return h

    # H2: calculem el cost d'afegir les sondes tenint en compte la seva rellevància i la redundància amb les que ja tenim
    def heuristica_h2(self, S: frozenset[str]) -> float:
        fo = self.fo
        seleccionades = S
        sondes_faltants = fo.k - len(seleccionades)

        # Si ja tenim k sondes, no ens queda cap cost per estimar
        if sondes_faltants <= 0:
            return 0.0

        costos = []

        # Calculem quant ens costaria afegir cada sonda disponible
        for sonda in self.sondes:
            if sonda not in seleccionades:
                cost = fo.cost_accio(seleccionades, sonda)
                costos.append(cost)

        # Ordenem els costos de menor a major
        costos.sort()

        # Sumem els costos més petits de les sondes que ens falten
        h = sum(costos[:sondes_faltants])

        return h

    # H2 amb NumPy: fem els mateixos càlculs que a H2, però treballant amb arrays en lloc de calcular cada cost per separat
    def heuristica_h2_numpy(self, S: frozenset[str]) -> float:
        fo = self.fo
        seleccionades = S
        sondes_faltants = fo.k - len(seleccionades)

        if sondes_faltants <= 0:
            return 0.0

        # Obtenim els índexs de les sondes que ja tenim
        indexs_seleccionats = []

        for sonda in seleccionades:
            indexs_seleccionats.append(self._idx[sonda])

        # Si encara no tenim cap sonda seleccionada, no hi ha redundància
        if len(indexs_seleccionats) == 0:
            redundancia = 0.0
        else:
            correlacions = self._rho[:, indexs_seleccionats]
            redundancia = correlacions.sum(axis=1)

        # Calculem per separat les dues parts del cost
        cost_rellevancia = (1.0 - self._r) * fo._w_rel
        cost_redundancia = fo.lam * fo._w_red * redundancia
        costos = cost_rellevancia + cost_redundancia

        # Creem una màscara per indicar quines sondes estan disponibles
        disponibles = np.ones(len(self.sondes), dtype=bool)
        disponibles[indexs_seleccionats] = False

        # Traiem les sondes que ja tenim i ordenem la resta pels seus costos
        costos_disponibles = costos[disponibles]
        costos_disponibles = np.sort(costos_disponibles)

        # Ens quedem amb els costos més petits de les sondes que ens falten
        costos_minims = costos_disponibles[:sondes_faltants]
        h = float(costos_minims.sum())

        return h

    # H3: fem servir H2 amb NumPy, però només tenim en compte les sondes que podem afegir seguint l'ordre dels successors
    def heuristica_h3_numpy(self, S: frozenset[str]) -> float:
        fo = self.fo
        seleccionades = S
        sondes_faltants = fo.k - len(seleccionades)

        if sondes_faltants <= 0:
            return 0.0

        # Obtenim els índexs de les sondes que ja tenim
        indexs_seleccionats = []

        for sonda in seleccionades:
            indexs_seleccionats.append(self._idx[sonda])

        # Busquem l'índex més gran de les sondes seleccionades
        if len(indexs_seleccionats) == 0:
            ultim_index = -1
        else:
            ultim_index = max(indexs_seleccionats)

        # Comencem a mirar les sondes a partir del següent índex
        index_inici = ultim_index + 1

        # Si no queden prou sondes per arribar a k, aquest estat no té solució
        if len(self.sondes) - index_inici < sondes_faltants:
            h = float("inf")
            return h

        # Calculem la redundància de les sondes disponibles amb les que ja tenim
        if len(indexs_seleccionats) == 0:
            redundancia = 0.0
        else:
            correlacions = self._rho[index_inici:, indexs_seleccionats]
            redundancia = correlacions.sum(axis=1)

        # Calculem el cost d'afegir cada sonda disponible
        costos = (1.0 - self._r[index_inici:]) * fo._w_rel
        cost_redundancia = fo.lam * fo._w_red * redundancia
        costos += cost_redundancia

        # Ordenem els costos i sumem els més petits
        costos = np.sort(costos)
        costos_minims = costos[:sondes_faltants]
        h = float(costos_minims.sum())

        return h

    # Aquí podem canviar l'heurística per comparar les diferents versions
    def heuristica(self, S: frozenset[str]) -> float:
        h = self.heuristica_h3_numpy(S)

        return h

    def seleccionar(self) -> Solucio:
        fo = self.fo
        temps_inicial = time.perf_counter()

        # Comprovem que el nombre de sondes que volem seleccionar sigui vàlid
        if fo.k < 1 or fo.k > len(self.sondes):
            raise ValueError("Paràmetres no vàlids")

        # Lambda no pot tenir un valor negatiu
        if fo.lam < 0:
            raise ValueError("Paràmetres no vàlids")

        # Al principi no tenim cap sonda seleccionada
        estat_inicial = frozenset()

        # Busquem una primera solució amb el mètode voraç per tenir un cost de referència durant la cerca
        solucio_vorac = voraç(fo)
        cota_superior = fo.cost_subconjunt(solucio_vorac.sondes)

        # Si dos estats tenen la mateixa f, utilitzem l'ordre en què els hem afegit a la cua
        ordre = 0

        # Cada element de la cua conté (f, ordre, estat)
        h_inicial = self.heuristica(estat_inicial)
        oberts = [(h_inicial, ordre, estat_inicial)]
        ordre += 1

        # Guardem els estats que ja hem expandit
        tancats = set()

        # Guardem el cost acumulat de cada estat
        costos = {estat_inicial: 0.0}

        # Comptadors per poder comparar el rendiment de les diferents versions
        generats = 1
        expandits = 0
        max_oberts = 1
        podats = 0

        while oberts:
            # Traiem de la cua l'estat que té la f més petita
            f_actual, ordre_actual, seleccionades = heapq.heappop(oberts)

            # Si ja hem expandit aquest estat, passem al següent
            if seleccionades in tancats:
                continue

            # Si ja tenim k sondes, preparem la solució i les mètriques
            if fo.es_terminal(seleccionades):
                sondes_ordenades = sorted(seleccionades)
                cost_total = costos[seleccionades]

                solucio = _solucio(
                    "A*", sondes_ordenades, fo, temps_inicial,
                    cost_total=cost_total,
                    estats_expandits=expandits,
                    estats_generats=generats,
                    max_oberts=max_oberts,
                    estats_podats=podats,
                    cota_superior=cota_superior)

                return solucio

            # Marquem l'estat actual com a expandit
            tancats.add(seleccionades)
            expandits += 1

            # Busquem l'índex més gran de les sondes que ja tenim
            ultim_index = -1

            for sonda in seleccionades:
                index = self._idx[sonda]

                if index > ultim_index:
                    ultim_index = index

            # Només afegim sondes posteriors per evitar generar el mateix subconjunt en diferents ordres
            index_inici = ultim_index + 1

            # Mirem quantes sondes ens falten per arribar a k
            sondes_faltants = fo.k - len(seleccionades)

            # Limitem els successors per assegurar-nos que després quedin prou sondes per completar el subconjunt
            index_limit = len(self.sondes) - sondes_faltants + 1

            for sonda in self.sondes[index_inici:index_limit]:
                # Afegim una sonda nova sense modificar l'estat actual
                successor = seleccionades | {sonda}

                # g: cost que portem acumulat més el cost de la nova sonda
                cost_accio = fo.cost_accio(seleccionades, sonda)
                g = costos[seleccionades] + cost_accio

                # h: estimació del cost de les sondes que encara ens falten
                h = self.heuristica(successor)

                # f: estimació del cost total
                f = g + h

                # Si el cost estimat supera el de la solució voraç, no ens interessa continuar explorant aquest successor
                # Deixem un petit marge pels errors de precisió dels decimals
                if f > cota_superior + 1e-9:
                    podats += 1
                    continue

                # Guardem el cost acumulat del nou estat
                costos[successor] = g

                # Afegim el successor a la cua per explorar-lo més endavant
                heapq.heappush(oberts, (f, ordre, successor))

                ordre += 1
                generats += 1

            # Guardem el nombre màxim d'estats que hem tingut a la cua
            if len(oberts) > max_oberts:
                max_oberts = len(oberts)

        # Hem esgotat els estats oberts sense trobar cap solució
        raise RuntimeError("No s'ha trobat cap solució")
