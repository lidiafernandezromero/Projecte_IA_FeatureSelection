"""Executa la reducció de dimensionalitat i avalua les línies base.

Ús:
    python run_pipeline.py --data data/GSE48350_series_matrix.txt.gz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.baselines import aleatoria, top_p, voraç
from src.data_loader import carregar_hipocamp
from src.filters import generar_candidates
from src.objective import FuncioObjectiu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/GSE48350_series_matrix.txt.gz")
    ap.add_argument("--n-variancia", type=int, default=2000)
    ap.add_argument("--n-welch", type=int, default=50)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    ds = carregar_hipocamp(args.data)
    print(f"Hipocamp: {ds.X.shape[0]} mostres x {ds.X.shape[1]} sondes")
    print(ds.etiquetes.value_counts().to_string(), "\n")

    cand = generar_candidates(ds, args.n_variancia, args.n_welch)
    print(f"Candidates: {len(cand)} sondes")

    # Guardem les candidates perquè A* i Q-learning treballin sobre el mateix conjunt
    pd.DataFrame({"p": cand.valors_p, "rellevancia": cand.rellevancia}).to_csv(
        out / "candidates.csv", index_label="sonda"
    )
    cand.corr_abs.to_csv(out / "correlacions_abs.csv")

    fo = FuncioObjectiu(cand, lambda_redundancia=args.lam, k=args.k)
    solucions = [top_p(fo), voraç(fo), aleatoria(fo)]

    taula = pd.DataFrame(
        [
            {
                "metode": s.nom,
                "puntuacio": s.puntuacio,
                "rellevancia_mitjana": s.rellevancia_mitjana,
                "redundancia_mitjana": s.redundancia_mitjana,
                "temps_s": s.temps_s,
                "sondes": ";".join(s.sondes),
            }
            for s in solucions
        ]
    )
    taula.to_csv(out / "baselines.csv", index=False)
    print(taula.drop(columns="sondes").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
