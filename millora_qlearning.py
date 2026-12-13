"""Experiment: es pot millorar Q-learning respecte a la configuració per defecte?

La configuració per defecte (γ=0.95, 5000 episodis, ε_decay=0.995, taula Q a 0) arriba només al
~60 % de l'òptim, i curiosament EMPITJORA si s'afegeixen episodis. Diagnòstic:

  * Tots els costos són negatius com a recompensa i la taula Q comença a 0, de manera que
    qualsevol parell (estat, acció) NO visitat sembla millor (0) que un de visitat (< 0).
    L'espai d'estats són subconjunts de fins a 10 sondes entre 50 (~10^10), així que gairebé
    tot és "no visitat" i la política voraç final acaba triant quasi a l'atzar.
  * (Secundari) amb γ < 1 es maximitza una suma descomptada, no la puntuació que avaluem
    (suma sense descompte, veure src/objective.py).

Solució provada: inicialitzar Q(S, a) amb una cota informada en lloc de 0,
        Q0(S, a) = −( c(S, a) + h(S ∪ {a}) )
on c és el cost d'acció real i h l'heurística admissible H1 d'A* (suma dels menors (1−r)/k que
falten). Així els parells no visitats ja valen "el millor que podrien valer", i l'aprenentatge
només ha de corregir-ho amb la redundància. ATENCIÓ: això fa servir la mateixa informació de
domini que A*, per tant és un Q-learning "escalfat" i no comparable amb el Q-learning pur.

Aquest script NO modifica src/qlearning.py: defineix la subclasse QLearningInformat aquí.
Escriu results/qlearning_millora.csv i results/qlearning_millora_resum.csv.

Ús:
    python millora_qlearning.py                      # graella reduïda (ràpida)
    python millora_qlearning.py --graella-completa   # inclou 20000 i 50000 episodis (~6 min)
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from run_qlearning import carregar_candidates
from src.astar import AStar
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


class QLearningInformat(QLearning):
    """Q-learning amb la taula Q inicialitzada amb −(cost d'acció + heurística H1)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Índexs de les sondes ordenats de menor a major cost de rellevància (1 - r)
        self._ordre = np.argsort(1 - self._r)

    def _prior(self, state, actions) -> np.ndarray:
        """Valor inicial −(c(S,a) + h(S∪{a})) per a cada acció (vectoritzat)."""
        fo, k = self.fo, self.k
        idx = np.array([self._idx[a] for a in actions])
        sel = [self._idx[s] for s in state]

        # Cost d'acció c(S, a) = (1 - r_a)/k + λ·Σ_{j∈S}|ρ_aj| / C(k,2)
        red = self._rho[np.ix_(idx, sel)].sum(axis=1) if sel else np.zeros(len(idx))
        cost = (1 - self._r[idx]) * fo._w_rel + fo.lam * fo._w_red * red

        # Sondes que falten triar després d'afegir `a`; si cap, l'heurística és 0
        falten = k - len(state) - 1
        if falten <= 0:
            return -cost

        # h(S∪{a}) = suma dels `falten` menors (1 - r) entre les sondes lliures (sense a),
        # dividida per k. Calculem la suma de les falten+1 menors i, si `a` hi és, la treiem.
        lliures = [j for j in self._ordre if j not in sel]
        cost_rel = (1 - self._r)[lliures]
        suma_mes_una = cost_rel[: falten + 1].sum()
        suma_exacta = cost_rel[:falten].sum()
        pos = {j: p for p, j in enumerate(lliures)}
        h = np.array([
            (suma_mes_una - (1 - self._r)[j]) if pos[j] <= falten else suma_exacta
            for j in idx
        ])
        return -(cost + h * fo._w_rel)

    # Els dos accessos a la taula Q passen a usar el valor inicial informat quan no hi ha entrada
    def getQValue(self, state, action):
        return self.Q.get((state, action), float(self._prior(state, [action])[0]))

    def _qValues(self, state, actions):
        prior = self._prior(state, actions)
        return [self.Q.get((state, a), prior[i]) for i, a in enumerate(actions)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--graella-completa", action="store_true")
    args = ap.parse_args()

    res = Path(args.res)
    fo = FuncioObjectiu(carregar_candidates(res), lambda_redundancia=args.lam, k=args.k)
    optim = AStar(fo).seleccionar().puntuacio  # referència: A* és òptim

    # Graelles (γ, episodis, ε_decay); la primera combinació de "estàndard" és la per defecte
    if args.graella_completa:
        estandard = list(product([0.95, 1.0], [5000, 20000, 50000], [0.995, 0.9995]))
    else:
        estandard = list(product([0.95, 1.0], [5000, 20000], [0.995]))
    informat = list(product([0.95, 1.0], [1000, 5000], [0.995]))

    configs = [("estàndard", QLearning, *c) for c in estandard]
    configs += [("informat", QLearningInformat, *c) for c in informat]

    files = []
    for variant, classe, gamma, episodis, decay in configs:
        for llavor in range(args.seeds):
            agent = classe(fo, gamma=gamma, epsilon_decay=decay, seed=llavor)
            sol = agent.seleccionar(episodes=episodis, eval_every=0)
            files.append({
                "variant": variant, "gamma": gamma, "episodis": episodis, "eps_decay": decay,
                "llavor": llavor, "puntuacio": sol.puntuacio, "temps_s": sol.temps_s,
                "mida_taula_q": len(agent.Q), "sondes": ";".join(sol.sondes),
            })
        print(f"{variant} γ={gamma} episodis={episodis} ε_decay={decay} fet", flush=True)

    d = pd.DataFrame(files)
    d.to_csv(res / "qlearning_millora.csv", index=False)

    resum = (
        d.groupby(["variant", "gamma", "episodis", "eps_decay"])
        .agg(puntuacio_mitjana=("puntuacio", "mean"), puntuacio_std=("puntuacio", "std"),
             puntuacio_max=("puntuacio", "max"), temps_s=("temps_s", "mean"))
        .reset_index()
    )
    resum["percent_de_optim"] = 100 * resum.puntuacio_mitjana / optim
    resum.to_csv(res / "qlearning_millora_resum.csv", index=False)
    print(f"\nÒptim (A*): {optim:.4f}\n")
    print(resum.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
