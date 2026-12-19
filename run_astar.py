import argparse
from pathlib import Path

import pandas as pd

from src.astar import AStar
from src.objective import FuncioObjectiu
from run_qlearning import carregar_candidates

def main() -> None:
    # Paràmetres que podem modificar des de la terminal
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", default="results")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--lam", type=float, default=0.3)
    parser.add_argument("--out", default="astar.csv")
    parametres = parser.parse_args()

    directori_resultats = Path(parametres.res)

    # Carreguem les sondes candidates dels CSV generats anteriorment
    candidates = carregar_candidates(directori_resultats)
    nombre_candidates = len(candidates.sondes)

    # Comprovem que no volem seleccionar més sondes de les que tenim
    if parametres.k < 1 or parametres.k > nombre_candidates:
        parser.error("Nombre de sondes no vàlid")

    # Lambda no pot tenir un valor negatiu
    if parametres.lam < 0:
        parser.error("Lambda no pot ser negativa")

    # Creem la funció objectiu amb els valors de k i lambda indicats
    fo = FuncioObjectiu(candidates, lambda_redundancia=parametres.lam, k=parametres.k)

    # Mostrem els paràmetres que utilitzarem durant l'execució
    print(f"Executant A* amb {nombre_candidates} candidates")
    print(f"k = {parametres.k}, lambda = {parametres.lam}")

    # Creem l'agent i executem la cerca A*
    agent = AStar(fo)
    solucio = agent.seleccionar()

    # Separem els noms de les sondes amb punts i comes per guardar-los al CSV
    sondes_csv = ";".join(solucio.sondes)

    # Recollim la puntuació, les mètriques i les sondes de la solució
    resultats = {
        "metode": solucio.nom,
        "k": parametres.k,
        "lambda": parametres.lam,
        "puntuacio": solucio.puntuacio,
        "rellevancia_mitjana": solucio.rellevancia_mitjana,
        "redundancia_mitjana": solucio.redundancia_mitjana,
        "temps_s": solucio.temps_s,
        "cost_total": solucio.extra["cost_total"],
        "estats_expandits": solucio.extra["estats_expandits"],
        "estats_generats": solucio.extra["estats_generats"],
        "max_oberts": solucio.extra["max_oberts"],
        "sondes": sondes_csv,
        "estats_podats": solucio.extra["estats_podats"],
        "cota_superior": solucio.extra["cota_superior"],
    }

    # Creem una taula amb els resultats i la guardem en un CSV
    taula = pd.DataFrame([resultats])
    fitxer_sortida = directori_resultats / parametres.out
    taula.to_csv(fitxer_sortida, index=False)

    # Traiem la columna de les sondes perquè la taula es pugui llegir millor per pantalla
    resum = taula.drop(columns="sondes")
    resum_arrodonit = resum.round(4)

    print("\nResultats d'A*:")
    print(resum_arrodonit.to_string(index=False))

    # Mostrem les sondes seleccionades per separat
    sondes_seleccionades = ", ".join(solucio.sondes)

    print("\nSondes seleccionades:")
    print(sondes_seleccionades)

if __name__ == "__main__":
    main()