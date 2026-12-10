"""Anàlisi dels resultats d'A*.

Compara les optimitzacions, l'escalabilitat i la influència
del paràmetre lambda a partir dels CSV de les execucions.

Ús:
    python analisi_astar.py
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Llegim els resultats de les diferents optimitzacions
def analisi_optimitzacions(res, grafiques):
    carpeta = res / "optimitzacions"

    # Comparem totes les versions amb k = 5
    fitxers = {
        "H1": carpeta / "astar_k5.csv",
        "H2": carpeta / "astar_k5_h2.csv",
        "H2 NumPy": carpeta / "astar_k5_h2_numpy.csv",
        "Ordenació": carpeta / "astar_k5_ordenat.csv",
        "Poda": carpeta / "astar_k5_poda.csv",
        "H3 NumPy": res / "escalabilitat" / "astar_k5_h3.csv"
    }

    resultats = []

    for versio, fitxer in fitxers.items():
        dades = pd.read_csv(fitxer)
        dades["versio"] = versio
        resultats.append(dades)

    d = pd.concat(resultats, ignore_index=True)

    columnes = [
        "versio", "puntuacio", "cost_total", "temps_s",
        "estats_expandits", "estats_generats", "max_oberts"
    ]

    print("\nComparació de les optimitzacions:")
    print(d[columnes].round(4).to_string(index=False))

    d[columnes].to_csv(
        grafiques / "comparacio_optimitzacions.csv", index=False
    )

    # Gràfiques de rendiment de les diferents versions
    metriques = {
        "temps_s": "Temps d'execució (s)",
        "estats_expandits": "Estats expandits",
        "estats_generats": "Estats generats",
        "max_oberts": "Màxim d'estats oberts"
    }

    for metrica, titol in metriques.items():
        plt.figure(figsize=(9, 5))
        plt.bar(d["versio"], d[metrica])
        plt.yscale("log")
        plt.ylabel(titol)
        plt.title(f"{titol} segons l'optimització (k = 5)")
        plt.xticks(rotation=20)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            grafiques / f"optimitzacions_{metrica}.png",
            dpi=200
        )
        plt.close()


# Analitzem el rendiment segons el nombre de sondes
def analisi_escalabilitat(res, grafiques):
    carpeta = res / "escalabilitat"

    resultats = []

    for fitxer in carpeta.glob("astar_k*_h3.csv"):
        resultats.append(pd.read_csv(fitxer))

    d = pd.concat(resultats, ignore_index=True)
    d = d.sort_values("k")

    columnes = [
        "k", "puntuacio", "rellevancia_mitjana",
        "redundancia_mitjana", "cost_total", "temps_s",
        "estats_expandits", "estats_generats",
        "max_oberts", "estats_podats"
    ]

    print("\nAnàlisi de l'escalabilitat:")
    print(d[columnes].round(4).to_string(index=False))

    d[columnes].to_csv(
        grafiques / "comparacio_escalabilitat.csv", index=False
    )

    metriques = {
        "temps_s": "Temps d'execució (s)",
        "estats_expandits": "Estats expandits"
    }

    for metrica, titol in metriques.items():
        plt.figure(figsize=(8, 5))
        plt.plot(d["k"], d[metrica], marker="o")
        plt.xlabel("Nombre de sondes seleccionades (k)")
        plt.ylabel(titol)
        plt.title(f"{titol} segons k")
        plt.xticks(d["k"])
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            grafiques / f"escalabilitat_{metrica}.png",
            dpi=200
        )
        plt.close()


# Analitzem la influència del paràmetre lambda
def analisi_lambda(res, grafiques):
    carpeta = res / "lambda"

    resultats = []

    for fitxer in carpeta.glob("astar_lambda*.csv"):
        resultats.append(pd.read_csv(fitxer))

    d = pd.concat(resultats, ignore_index=True)
    d = d.sort_values("lambda")

    # Diferència entre el cost voraç i el cost òptim
    d["millora_vorac"] = d["cota_superior"] - d["cost_total"]

    columnes = [
        "lambda", "puntuacio", "rellevancia_mitjana",
        "redundancia_mitjana", "cost_total", "temps_s",
        "estats_expandits", "estats_generats",
        "max_oberts", "estats_podats",
        "cota_superior", "millora_vorac"
    ]

    print("\nInfluència del paràmetre lambda:")
    print(d[columnes].round(4).to_string(index=False))

    d[columnes].to_csv(
        grafiques / "comparacio_lambda.csv", index=False
    )

    # Rellevància i redundància
    plt.figure(figsize=(8, 5))
    plt.plot(
        d["lambda"], d["rellevancia_mitjana"],
        marker="o", label="Rellevància"
    )
    plt.plot(
        d["lambda"], d["redundancia_mitjana"],
        marker="s", label="Redundància"
    )
    plt.xlabel("Lambda")
    plt.ylabel("Valor mitjà")
    plt.title("Rellevància i redundància segons lambda")
    plt.xticks(d["lambda"])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        grafiques / "lambda_rellevancia_redundancia.png",
        dpi=200
    )
    plt.close()

    # Temps d'execució
    plt.figure(figsize=(8, 5))
    plt.plot(d["lambda"], d["temps_s"], marker="o")
    plt.xlabel("Lambda")
    plt.ylabel("Temps d'execució (s)")
    plt.yscale("log")
    plt.title("Temps d'execució segons lambda")
    plt.xticks(d["lambda"])
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(grafiques / "lambda_temps.png", dpi=200)
    plt.close()

    # Millora respecte al mètode voraç
    plt.figure(figsize=(8, 5))
    plt.bar(
        d["lambda"].astype(str),
        d["millora_vorac"]
    )
    plt.xlabel("Lambda")
    plt.ylabel("Cost voraç - Cost A*")
    plt.title("Millora d'A* respecte al mètode voraç")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(grafiques / "lambda_millora_vorac.png", dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/astar")
    args = ap.parse_args()

    res = Path(args.res)
    grafiques = res / "grafiques"

    grafiques.mkdir(parents=True, exist_ok=True)

    # Executem les tres parts de l'anàlisi
    analisi_optimitzacions(res, grafiques)
    analisi_escalabilitat(res, grafiques)
    analisi_lambda(res, grafiques)

    print(f"\nResultats i gràfiques guardats a {grafiques}")


if __name__ == "__main__":
    main()