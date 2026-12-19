
"""Anàlisi dels resultats d'A*.

Comparem les diferents optimitzacions, com varia el rendiment
segons el nombre de sondes i com afecta el valor de lambda.

Utilitzem els CSV de les execucions anteriors, sense tornar a executar A*.

Ús:
    python analisi_astar.py
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Comparem el rendiment de les diferents versions d'A*
def analisi_optimitzacions(directori_resultats, grafiques):
    carpeta = directori_resultats / "optimitzacions"

    # Comparem totes les versions amb k = 5
    fitxers = {
        "H1": carpeta / "astar_k5.csv",
        "H2": carpeta / "astar_k5_h2.csv",
        "H2 NumPy": carpeta / "astar_k5_h2_numpy.csv",
        "Ordenació": carpeta / "astar_k5_ordenat.csv",
        "Poda": carpeta / "astar_k5_poda.csv",
        "H3 NumPy": directori_resultats / "escalabilitat" / "astar_k5_h3.csv"}

    resultats = []

    # Llegim cada CSV i indiquem a quina versió d'A* correspon
    for versio, fitxer in fitxers.items():
        dades = pd.read_csv(fitxer)
        dades["versio"] = versio
        resultats.append(dades)

    # Juntem els resultats de totes les versions en una sola taula
    taula = pd.concat(resultats, ignore_index=True)

    # Columnes que volem mostrar i guardar
    columnes = [
        "versio", "puntuacio", "cost_total", "temps_s",
        "estats_expandits", "estats_generats", "max_oberts"]

    # Mostrem els resultats per pantalla amb quatre decimals
    resum = taula[columnes]
    resum_arrodonit = resum.round(4)

    print("\nComparació de les optimitzacions:")
    print(resum_arrodonit.to_string(index=False))

    # Guardem els resultats sense arrodonir en un CSV
    resum.to_csv(grafiques / "comparacio_optimitzacions.csv", index=False)

    # Mètriques que volem representar a les gràfiques
    metriques = {
        "temps_s": "Temps d'execució (s)",
        "estats_expandits": "Estats expandits",
        "estats_generats": "Estats generats",
        "max_oberts": "Màxim d'estats oberts"}

    # Creem una gràfica de barres per a cada mètrica
    for metrica, titol in metriques.items():
        plt.figure(figsize=(9, 5))
        plt.bar(taula["versio"], taula[metrica])

        # Utilitzem una escala logarítmica perquè hi ha diferències molt grans entre algunes versions
        plt.yscale("log")
        plt.ylabel(titol)
        plt.title(f"{titol} segons l'optimització (k = 5)")
        plt.xticks(rotation=20)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        # Guardem la gràfica i la tanquem abans de crear-ne una altra
        plt.savefig(grafiques / f"optimitzacions_{metrica}.png", dpi=200)
        plt.close()

# Mirem com varia el rendiment d'A* segons el nombre de sondes que volem seleccionar
def analisi_escalabilitat(directori_resultats, grafiques):
    carpeta = directori_resultats / "escalabilitat"

    resultats = []

    # Llegim els CSV de les execucions amb H3 i diferents valors de k
    for fitxer in carpeta.glob("astar_k*_h3.csv"):
        dades = pd.read_csv(fitxer)
        resultats.append(dades)

    # Juntem els resultats i els ordenem de menor a major k
    taula = pd.concat(resultats, ignore_index=True)
    taula = taula.sort_values("k")

    columnes = [
        "k", "puntuacio", "rellevancia_mitjana",
        "redundancia_mitjana", "cost_total", "temps_s",
        "estats_expandits", "estats_generats",
        "max_oberts", "estats_podats"]

    # Mostrem els resultats per pantalla
    resum = taula[columnes]
    resum_arrodonit = resum.round(4)

    print("\nAnàlisi de l'escalabilitat:")
    print(resum_arrodonit.to_string(index=False))

    # Guardem els resultats sense arrodonir
    resum.to_csv(grafiques / "comparacio_escalabilitat.csv", index=False)

    # Comparem el temps i els estats expandits segons k
    metriques = {
        "temps_s": "Temps d'execució (s)",
        "estats_expandits": "Estats expandits"}

    # Creem una gràfica per veure com varia cada mètrica quan augmenta k
    for metrica, titol in metriques.items():
        plt.figure(figsize=(8, 5))
        plt.plot(taula["k"], taula[metrica], marker="o")
        plt.xlabel("Nombre de sondes seleccionades (k)")
        plt.ylabel(titol)
        plt.title(f"{titol} segons k")
        plt.xticks(taula["k"])
        plt.grid(alpha=0.3)
        plt.tight_layout()

        # Guardem la gràfica i la tanquem
        plt.savefig(grafiques / f"escalabilitat_{metrica}.png", dpi=200)
        plt.close()


# Mirem com afecta el valor de lambda a les solucions que obtenim
def analisi_lambda(directori_resultats, grafiques):
    carpeta = directori_resultats / "lambda"

    resultats = []

    # Llegim els CSV de les execucions amb diferents valors de lambda
    for fitxer in carpeta.glob("astar_lambda*.csv"):
        dades = pd.read_csv(fitxer)
        resultats.append(dades)

    # Juntem els resultats i els ordenem segons el valor de lambda
    taula = pd.concat(resultats, ignore_index=True)
    taula = taula.sort_values("lambda")

    # Calculem quant millora A* el cost del mètode voraç (si és 0, tenen el mateix cost)
    taula["millora_vorac"] = taula["cota_superior"] - taula["cost_total"]

    columnes = [
        "lambda", "puntuacio", "rellevancia_mitjana",
        "redundancia_mitjana", "cost_total", "temps_s",
        "estats_expandits", "estats_generats",
        "max_oberts", "estats_podats",
        "cota_superior", "millora_vorac"]

    # Mostrem els resultats per pantalla
    resum = taula[columnes]
    resum_arrodonit = resum.round(4)

    print("\nInfluència del paràmetre lambda:")
    print(resum_arrodonit.to_string(index=False))

    # Guardem els resultats sense arrodonir
    resum.to_csv(grafiques / "comparacio_lambda.csv", index=False)

    # Comparem com varien la rellevància i la redundància quan augmenta lambda
    plt.figure(figsize=(8, 5))
    plt.plot(taula["lambda"], taula["rellevancia_mitjana"], marker="o", label="Rellevància")
    plt.plot(taula["lambda"], taula["redundancia_mitjana"], marker="s", label="Redundància")
    plt.xlabel("Lambda")
    plt.ylabel("Valor mitjà")
    plt.title("Rellevància i redundància segons lambda")
    plt.xticks(taula["lambda"])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(grafiques / "lambda_rellevancia_redundancia.png", dpi=200)
    plt.close()

    # Mirem com afecta lambda al temps d'execució d'A*
    plt.figure(figsize=(8, 5))
    plt.plot(taula["lambda"], taula["temps_s"], marker="o")
    plt.xlabel("Lambda")
    plt.ylabel("Temps d'execució (s)")
    plt.yscale("log")
    plt.title("Temps d'execució segons lambda")
    plt.xticks(taula["lambda"])
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(grafiques / "lambda_temps.png", dpi=200)
    plt.close()

    # Mostrem quant millora A* el cost del mètode voraç per a cada lambda
    plt.figure(figsize=(8, 5))
    plt.bar(taula["lambda"].astype(str), taula["millora_vorac"])
    plt.xlabel("Lambda")
    plt.ylabel("Cost voraç - Cost A*")
    plt.title("Millora d'A* respecte al mètode voraç")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(grafiques / "lambda_millora_vorac.png", dpi=200)
    plt.close()

def main() -> None:
    # Permetem indicar on es troben els CSV de les execucions
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", default="results/astar")
    parametres = parser.parse_args()

    directori_resultats = Path(parametres.res)
    grafiques = directori_resultats / "grafiques"

    # Creem la carpeta on guardarem els CSV i les gràfiques si encara no existeix
    grafiques.mkdir(parents=True, exist_ok=True)

    # Executem les tres parts de l'anàlisi
    analisi_optimitzacions(directori_resultats, grafiques)
    analisi_escalabilitat(directori_resultats, grafiques)
    analisi_lambda(directori_resultats, grafiques)

    print(f"\nResultats i gràfiques guardats a {grafiques}")

if __name__ == "__main__":
    main()
