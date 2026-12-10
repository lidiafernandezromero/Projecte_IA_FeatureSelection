import argparse
from pathlib import Path

import pandas as pd

from src.astar import AStar
from src.objective import FuncioObjectiu
from run_qlearning import carregar_candidates


def main() -> None:
    # Paràmetres de l'execució
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--out", default="astar.csv")
    args = ap.parse_args()

    res = Path(args.res)

    # Carreguem les sondes candidates
    candidates = carregar_candidates(res)

    # Comprovem els paràmetres
    if not 1 <= args.k <= len(candidates.sondes):
        ap.error("Nombre de sondes no vàlid")

    if args.lam < 0:
        ap.error("Lambda no pot ser negativa")

    # Inicialitzem la funció objectiu
    fo = FuncioObjectiu(
        candidates,
        lambda_redundancia=args.lam,
        k=args.k
    )

    # Executem A*
    print(f"Executant A* amb {len(candidates.sondes)} candidates")
    print(f"k = {args.k}, lambda = {args.lam}")

    agent = AStar(fo)
    sol = agent.seleccionar()

    # Recollim els resultats
    resultats = {
        "metode": sol.nom,
        "k": args.k,
        "lambda": args.lam,
        "puntuacio": sol.puntuacio,
        "rellevancia_mitjana": sol.rellevancia_mitjana,
        "redundancia_mitjana": sol.redundancia_mitjana,
        "temps_s": sol.temps_s,
        "cost_total": sol.extra["cost_total"],
        "estats_expandits": sol.extra["estats_expandits"],
        "estats_generats": sol.extra["estats_generats"],
        "max_oberts": sol.extra["max_oberts"],
        "sondes": ";".join(sol.sondes),
        "estats_podats": sol.extra["estats_podats"],
        "cota_superior": sol.extra["cota_superior"],
    }

    # Guardem els resultats en un CSV
    taula = pd.DataFrame([resultats])
    taula.to_csv(res / args.out, index=False)
    
    # Mostrem els resultats per pantalla
    print("\nResultats d'A*:")
    print(taula.drop(columns="sondes").round(4).to_string(index=False))
    print("\nSondes seleccionades:")
    print(", ".join(sol.sondes))


if __name__ == "__main__":
    main()