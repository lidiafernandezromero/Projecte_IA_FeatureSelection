"""Executa tot el projecte de principi a fi amb una sola ordre.

Passos (cadascun és l'script que ja existeix, executat amb el mateix intèrpret):
    1. run_pipeline.py        dades -> 50 candidates + línies base      (necessita data/*.gz)
    2. run_astar.py           A* amb k=10, λ=0.3
    3. run_qlearning.py       Q-learning amb 10 llavors
    4. comparar.py            taula i gràfiques de la comparació final
    5. comparar_parametres.py comparació variant λ i k (opcional, --parametres)
    6. millora_qlearning.py   experiment de millora de Q-learning (opcional, --millora)
    7. validacio_cv.py        validació amb classificador (opcional, --validacio)

Els passos opcionals tarden minuts, per això no s'executen per defecte.

Ús:
    python run_all.py                      # passos 1-4 (~1 min)
    python run_all.py --tot                # tots els passos
    python run_all.py --parametres --validacio
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

DADES = Path("data/GSE48350_series_matrix.txt.gz")


def executar(descripcio: str, *ordre: str) -> None:
    """Executa un script i atura tot si falla (els següents en depenen)."""
    print(f"\n=== {descripcio} ===", flush=True)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, *ordre], check=True)
    print(f"[{time.perf_counter() - t0:.1f} s]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parametres", action="store_true", help="barrido de λ i k")
    ap.add_argument("--millora", action="store_true", help="experiment de millora de Q-learning")
    ap.add_argument("--validacio", action="store_true", help="validació creuada amb classificador")
    ap.add_argument("--tot", action="store_true", help="tots els passos opcionals")
    args = ap.parse_args()

    if not DADES.exists():
        sys.exit(
            f"Falta {DADES}. Descarrega'l de "
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48350 i posa'l a data/."
        )

    executar("1. Dades, filtres i línies base", "run_pipeline.py")
    executar("2. A*", "run_astar.py")
    executar("3. Q-learning (10 llavors)", "run_qlearning.py", "--seeds", "10", "--plot")
    executar("4. Comparació final", "comparar.py")
    if args.parametres or args.tot:
        executar("5. Comparació variant λ i k", "comparar_parametres.py", "--qlearning")
    if args.millora or args.tot:
        executar("6. Millora de Q-learning", "millora_qlearning.py")
    if args.validacio or args.tot:
        executar("7. Validació creuada", "validacio_cv.py")
    print("\nTot fet. Resultats a results/ (comparació a results/comparacio/).")


if __name__ == "__main__":
    main()
