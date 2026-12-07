"""Anàlisi dels resultats de Q-learning: estabilitat entre llavors i convergència.

Llegeix results/qlearning.csv i results/qlearning_convergencia.csv
(generats per run_qlearning.py) i imprimeix les xifres de la memòria.

Ús:
    python analisi_qlearning.py
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def jaccard(a: set[str], b: set[str]) -> float:
    """Solapament entre dos subconjunts: |A ∩ B| / |A ∪ B| (0 = cap en comú, 1 = iguals)."""
    return len(a & b) / len(a | b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    args = ap.parse_args()
    res = Path(args.res)

    d = pd.read_csv(res / "qlearning.csv")
    c = pd.read_csv(res / "qlearning_convergencia.csv")

    # --- Qualitat ---
    print("Puntuació:", d.puntuacio.agg(["mean", "std", "min", "max"]).round(4).to_dict())
    print("Mida mitjana de la taula Q:", round(d.mida_taula_q.mean()))
    print("Temps mitjà (s):", round(d.temps_s.mean(), 2))

    # --- Estabilitat entre llavors ---
    conjunts = [set(x.split(";")) for x in d.sondes]
    j = [jaccard(a, b) for a, b in combinations(conjunts, 2)]
    print(f"\nJaccard entre llavors: mitjana={np.mean(j):.3f} min={min(j):.3f} max={max(j):.3f}")
    freq = Counter(s for S in conjunts for s in S)
    n_llavors = len(conjunts)
    print("Sondes diferents triades:", len(freq))
    print(f"Sondes triades en les {n_llavors} llavors:", sum(v == n_llavors for v in freq.values()))

    # --- Convergència: puntuació de la política greedy per trams ---
    c["tram"] = pd.cut(c.episodi, [0, 1000, 2500, c.episodi.max()])
    print("\nPuntuació de la política greedy per trams d'episodis:")
    print(c.groupby("tram", observed=True).puntuacio_politica.agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
