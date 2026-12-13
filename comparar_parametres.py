"""Comparació dels mètodes variant λ i k (robustesa de la conclusió "voraç = òptim").

A comparar.py només s'avalua k=10 i λ=0.3. Aquí executem top-p, voraç, A* i (opcionalment)
Q-learning per a tota una graella de λ i k, i mirem:

  * si el voraç arriba sempre a l'òptim d'A* o hi ha casos on es queda curt;
  * quant perd top-p (només rellevància) quan augmenta el pes de la redundància;
  * (opcional) quina part de l'òptim aconsegueix Q-learning.

Llegeix results/candidates.csv i results/correlacions_abs.csv (generats per run_pipeline.py).
Escriu a results/comparacio/ :
    graella_parametres.csv     una fila per (k, λ, mètode)
    resum_graella.csv          diferència amb l'òptim per (k, λ)
    graella_diferencia_optim.png   diferència amb l'òptim de cada mètode segons λ

Ús:
    python comparar_parametres.py
    python comparar_parametres.py --ks 5 8 10 --lams 0 0.3 1 --qlearning
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from run_qlearning import carregar_candidates
from src.astar import AStar
from src.baselines import top_p, voraç
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


def executar_metodes(cand, k, lam, qlearning, llavors, episodis):
    """Executa tots els mètodes per a un (k, λ) i retorna una llista de files (diccionaris)."""
    fo = FuncioObjectiu(cand, lambda_redundancia=lam, k=k)
    solucions = [top_p(fo), voraç(fo), AStar(fo).seleccionar()]

    if qlearning:
        # Q-learning és estocàstic: en fem una execució per llavor i guardem cadascuna
        for llavor in range(llavors):
            solucions.append(QLearning(fo, seed=llavor).seleccionar(episodes=episodis))

    return [
        {
            "k": k, "lambda": lam, "metode": s.nom, "puntuacio": s.puntuacio,
            "rellevancia_mitjana": s.rellevancia_mitjana,
            "redundancia_mitjana": s.redundancia_mitjana,
            "temps_s": s.temps_s, "sondes": ";".join(sorted(s.sondes)),
        }
        for s in solucions
    ]


def resumir(graella: pd.DataFrame) -> pd.DataFrame:
    """Per a cada (k, λ): diferència de cada mètode amb A* (l'òptim) i si el voraç coincideix.

    Per a Q-learning s'agafa la mitjana de les llavors.
    """
    files = []
    for (k, lam), g in graella.groupby(["k", "lambda"]):
        punt = g.groupby("metode").puntuacio.mean()
        optim = punt["A*"]
        fila = {"k": k, "lambda": lam, "optim_astar": optim}
        for metode in punt.index:
            if metode != "A*":
                fila[f"dif_{metode}"] = punt[metode] - optim
        # El voraç és òptim si el seu subconjunt és el mateix que el d'A*
        sondes_voraç = g[g.metode == "voraç"].sondes.iloc[0]
        sondes_astar = g[g.metode == "A*"].sondes.iloc[0]
        fila["voraç_es_optim"] = sondes_voraç == sondes_astar
        files.append(fila)
    return pd.DataFrame(files)


def grafica(resum: pd.DataFrame, sortida: Path) -> None:
    """Una gràfica per k: diferència amb l'òptim (0 = òptim) de cada mètode segons λ."""
    ks = sorted(resum.k.unique())
    fig, eixos = plt.subplots(1, len(ks), figsize=(3.2 * len(ks), 3.6), sharey=True, squeeze=False)
    for ax, k in zip(eixos[0], ks):
        r = resum[resum.k == k].sort_values("lambda")
        for col in [c for c in r.columns if c.startswith("dif_")]:
            ax.plot(r["lambda"], r[col], marker="o", label=col.removeprefix("dif_"))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"k = {k}")
        ax.set_xlabel("λ")
        ax.grid(alpha=0.3)
    eixos[0][0].set_ylabel("Puntuació − òptim (A*)")
    eixos[0][0].legend(fontsize=8)
    fig.suptitle("Distància a l'òptim segons λ i k")
    fig.tight_layout()
    fig.savefig(sortida, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 7, 10])
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.1, 0.3, 0.5, 1.0])
    ap.add_argument("--qlearning", action="store_true", help="inclou també Q-learning (més lent)")
    ap.add_argument("--llavors", type=int, default=3)
    ap.add_argument("--episodis", type=int, default=5000)
    args = ap.parse_args()

    res = Path(args.res)
    out = res / "comparacio"
    out.mkdir(parents=True, exist_ok=True)
    cand = carregar_candidates(res)

    files = []
    for k in args.ks:
        for lam in args.lams:
            print(f"k={k} λ={lam} ...", flush=True)
            files += executar_metodes(cand, k, lam, args.qlearning, args.llavors, args.episodis)

    graella = pd.DataFrame(files)
    graella.to_csv(out / "graella_parametres.csv", index=False)
    resum = resumir(graella)
    resum.to_csv(out / "resum_graella.csv", index=False)
    grafica(resum, out / "graella_diferencia_optim.png")

    print("\nDiferència amb l'òptim (0 = òptim):")
    print(resum.round(4).to_string(index=False))
    n = int((~resum.voraç_es_optim).sum())
    print(f"\nEl voraç NO troba l'òptim en {n} de {len(resum)} combinacions (k, λ).")


if __name__ == "__main__":
    main()
