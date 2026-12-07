"""Executa Q-learning sobre les candidates ja generades i guarda mètriques.

No cal descarregar GSE48350: llegeix results/candidates.csv i
results/correlacions_abs.csv (generats per run_pipeline.py).

Ús:
    python run_qlearning.py --seeds 5 --episodes 5000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


def carregar_candidates(res: Path) -> ConjuntCandidates:
    c = pd.read_csv(res / "candidates.csv", index_col="sonda")
    corr = pd.read_csv(res / "correlacions_abs.csv", index_col=0)
    return ConjuntCandidates(
        sondes=list(c.index), valors_p=c["p"], rellevancia=c["rellevancia"], corr_abs=corr
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--eps-decay", type=float, default=0.995)
    ap.add_argument("--plot", action="store_true",
                    help="Guarda results/qlearning_entrenament_llavor0.png")
    args = ap.parse_args()

    res = Path(args.res)
    fo = FuncioObjectiu(carregar_candidates(res), lambda_redundancia=args.lam, k=args.k)

    files, corbes = [], []
    for seed in range(args.seeds):
        agent = QLearning(fo, alpha=args.alpha, gamma=args.gamma,
                          epsilon_decay=args.eps_decay, seed=seed)
        sol = agent.seleccionar(episodes=args.episodes)
        m = agent.getTrainingMetrics()
        files.append({
            "metode": "Q-learning", "llavor": seed,
            "puntuacio": sol.puntuacio,
            "rellevancia_mitjana": sol.rellevancia_mitjana,
            "redundancia_mitjana": sol.redundancia_mitjana,
            "temps_s": sol.temps_s,
            "episodis": m["episodes"],
            "mida_taula_q": m["qtable_size"],
            "s_per_episodi": m["seconds_per_episode"],
            "sondes": ";".join(sol.sondes),
        })
        for ep, sc in agent.policy_scores:
            corbes.append({"llavor": seed, "episodi": ep, "puntuacio_politica": sc})
        if args.plot and seed == 0:
            agent.plotTraining(path=str(res / "qlearning_entrenament_llavor0.png"))

    taula = pd.DataFrame(files)
    taula.to_csv(res / "qlearning.csv", index=False)
    pd.DataFrame(corbes).to_csv(res / "qlearning_convergencia.csv", index=False)
    print(taula.drop(columns="sondes").round(4).to_string(index=False))


if __name__ == "__main__":
    main()