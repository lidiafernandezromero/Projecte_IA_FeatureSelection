"""Comparació final dels mètodes (objectius 6 i 7): qualitat i redundància.

Llegeix els CSV que ja han generat les execucions anteriors (no torna a executar
cap algorisme):

    results/baselines.csv      -> top-p, voraç i aleatòria  (run_pipeline.py)
    results/astar.csv          -> A* amb k=10, lambda=0.3   (run_astar.py)
    results/qlearning.csv      -> Q-learning, una fila per llavor (run_qlearning.py)
    results/candidates.csv     -> rellevància de les 50 sondes candidates
    results/correlacions_abs.csv -> |ρ| entre les sondes candidates

i genera a results/comparacio/ :

    comparacio_metodes.csv     taula resum (puntuació, rellevància, redundància, temps)
    solapament_jaccard.csv     solapament entre els subconjunts triats per cada mètode
    sondes_frequents.csv       quantes vegades surt cada sonda entre els mètodes
    puntuacio.png              puntuació per mètode (amb desviació per Q-learning)
    rellevancia_redundancia.png  compromís rellevància / redundància
    solapament_jaccard.png     mapa de calor del solapament

Ús:
    python comparar.py
    python comparar.py --lam 0.3 --k 10 --res results
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ordre fix dels mètodes a les taules i gràfiques (de més simple a més elaborat)
ORDRE = ["aleatòria", "top-p", "voraç", "Q-learning", "A*"]


# --------------------------------------------------------------------------- #
# Mètriques d'un subconjunt (les mateixes fórmules que src/objective.py)
# --------------------------------------------------------------------------- #
def metriques_subconjunt(S, rellevancia: pd.Series, rho: pd.DataFrame, lam: float):
    """Retorna (rellevància mitjana, redundància mitjana, puntuació) d'un subconjunt S.

    puntuació = mitjana(r) - λ · mitjana_parelles(|ρ|)
    """
    S = list(S)
    rel = float(np.mean([rellevancia[s] for s in S]))
    red = float(np.mean([rho.at[a, b] for a, b in combinations(S, 2)]))
    return rel, red, rel - lam * red


def jaccard(a: set[str], b: set[str]) -> float:
    """Solapament entre dos subconjunts: |A ∩ B| / |A ∪ B| (0 = cap en comú, 1 = iguals)."""
    return len(a & b) / len(a | b)


# --------------------------------------------------------------------------- #
# Càrrega dels resultats
# --------------------------------------------------------------------------- #
def carregar_resultats(res: Path) -> dict[str, pd.DataFrame]:
    """Llegeix els CSV de resultats i els retorna en un diccionari per mètode.

    Cada DataFrame té una fila per execució; només Q-learning en té més d'una (una per llavor).
    """
    base = pd.read_csv(res / "baselines.csv").set_index("metode")
    astar = pd.read_csv(res / "astar.csv")
    ql = pd.read_csv(res / "qlearning.csv")
    return {
        "top-p": base.loc[["top-p"]],
        "voraç": base.loc[["voraç"]],
        "aleatòria": base.loc[["aleatòria"]],
        "A*": astar,
        "Q-learning": ql,
    }


def mostra_aleatoria(rellevancia, rho, lam, k, repeticions=1000, llavor=0):
    """Estadístics de `repeticions` subconjunts aleatoris: dict amb mitjanes i desviació.

    La fila d'"aleatòria" de baselines.csv només guarda el primer subconjunt, que és
    una sola mostra (poc representativa); per això recalculem aquí les mitjanes amb
    la mateixa llavor i el mateix nombre de repeticions que src/baselines.py.
    """
    rng = random.Random(llavor)
    sondes = list(rellevancia.index)
    mats = np.array([
        metriques_subconjunt(rng.sample(sondes, k), rellevancia, rho, lam)
        for _ in range(repeticions)
    ])  # columnes: rel, red, punt
    return {
        "rellevancia_mitjana": mats[:, 0].mean(),
        "redundancia_mitjana": mats[:, 1].mean(),
        "puntuacio": mats[:, 2].mean(),
        "puntuacio_std": mats[:, 2].std(ddof=0),
        "puntuacio_max": mats[:, 2].max(),
    }


# --------------------------------------------------------------------------- #
# Taula resum
# --------------------------------------------------------------------------- #
def taula_resum(dades, rellevancia, rho, lam, k) -> pd.DataFrame:
    """Construeix la taula amb una fila per mètode.

    Per a Q-learning s'agrega sobre les llavors (mitjana i desviació); per a la resta
    només hi ha una execució i la desviació és 0. Les mètriques es RECALCULEM a partir
    de les sondes triades, de manera que tots els mètodes s'avaluen amb la mateixa
    funció (i detectem possibles incoherències amb els CSV originals).
    """
    files = []
    for metode in ORDRE:
        d = dades[metode]
        mats = np.array(
            [metriques_subconjunt(s.split(";"), rellevancia, rho, lam) for s in d.sondes]
        )  # columnes: rel, red, punt
        fila = {
            "metode": metode,
            "execucions": len(d),
            "rellevancia_mitjana": mats[:, 0].mean(),
            "redundancia_mitjana": mats[:, 1].mean(),
            "puntuacio": mats[:, 2].mean(),
            "puntuacio_std": mats[:, 2].std(ddof=0),
            "puntuacio_max": mats[:, 2].max(),
            "temps_s": d.temps_s.mean(),
        }
        files.append(fila)

    t = pd.DataFrame(files).set_index("metode")

    # L'aleatòria s'avalua amb 1000 mostres, no amb una de sola (veure mostra_aleatoria)
    for col, valor in mostra_aleatoria(rellevancia, rho, lam, k).items():
        t.loc["aleatòria", col] = valor

    # Distància a l'òptim: A* és òptim (heurística admissible), per tant és la referència
    optim = t.loc["A*", "puntuacio"]
    t["diferencia_vs_optim"] = t.puntuacio - optim
    t["percent_de_optim"] = 100 * t.puntuacio / optim
    # Millora respecte a l'aleatòria (a quant guanya cada mètode a no fer res d'intel·ligent)
    t["millora_vs_aleatoria"] = t.puntuacio - t.loc["aleatòria", "puntuacio"]
    return t.reset_index()


def solapaments(dades) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Matriu de Jaccard entre els subconjunts dels mètodes.

    Per a Q-learning, com que hi ha 10 llavors, s'utilitza el subconjunt de la millor
    llavor (la de màxima puntuació) perquè és el que es proposaria com a solució final.
    """
    conjunts = {}
    for metode in ORDRE:
        d = dades[metode]
        fila = d.loc[d.puntuacio.idxmax()] if len(d) > 1 else d.iloc[0]
        conjunts[metode] = set(fila.sondes.split(";"))
    m = pd.DataFrame(
        [[jaccard(conjunts[a], conjunts[b]) for b in ORDRE] for a in ORDRE],
        index=ORDRE, columns=ORDRE,
    )
    return m, conjunts


# --------------------------------------------------------------------------- #
# Gràfiques
# --------------------------------------------------------------------------- #
def grafica_puntuacio(t: pd.DataFrame, sortida: Path) -> None:
    """Barres de la puntuació per mètode; la barra d'error és la desviació entre llavors."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(t.metode, t.puntuacio, yerr=t.puntuacio_std, capsize=4, color="#4C72B0")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Puntuació (més alta = millor)")
    ax.set_title("Qualitat del subconjunt triat per cada mètode")
    for i, v in enumerate(t.puntuacio):
        ax.text(i, v + (0.005 if v >= 0 else -0.015), f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(sortida, dpi=150)
    plt.close(fig)


def grafica_compromis(t: pd.DataFrame, sortida: Path) -> None:
    """Dispersió rellevància (eix y) vs redundància (eix x): a dalt-esquerra és millor."""
    fig, ax = plt.subplots(figsize=(6, 5))
    # A* i voraç cauen al mateix punt (trien el mateix subconjunt): desplacem les etiquetes
    # en direccions oposades perquè no se solapin
    desplacament = {"A*": (6, -14), "voraç": (-38, 8)}
    for _, f in t.iterrows():
        ax.scatter(f.redundancia_mitjana, f.rellevancia_mitjana, s=80)
        ax.annotate(f.metode, (f.redundancia_mitjana, f.rellevancia_mitjana),
                    textcoords="offset points", xytext=desplacament.get(f.metode, (6, 4)),
                    fontsize=9)
    ax.set_xlabel("Redundància mitjana |ρ| (menys és millor)")
    ax.set_ylabel("Rellevància mitjana r (més és millor)")
    ax.set_title("Compromís rellevància / redundància")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(sortida, dpi=150)
    plt.close(fig)


def grafica_jaccard(m: pd.DataFrame, sortida: Path) -> None:
    """Mapa de calor del solapament (Jaccard) entre els subconjunts dels mètodes."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(m.values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(m)), m.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(m)), m.index)
    for i in range(len(m)):
        for j in range(len(m)):
            ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if m.values[i, j] > 0.6 else "black")
    ax.set_title("Solapament (Jaccard) entre subconjunts")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(sortida, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Programa principal
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results", help="directori amb els CSV de resultats")
    ap.add_argument("--lam", type=float, default=0.3, help="λ usada a les execucions")
    ap.add_argument("--k", type=int, default=10, help="mida del subconjunt")
    args = ap.parse_args()

    res = Path(args.res)
    out = res / "comparacio"
    out.mkdir(parents=True, exist_ok=True)

    # Rellevància de cada candidata i matriu de correlacions absolutes (guardades per run_pipeline.py)
    rellevancia = pd.read_csv(res / "candidates.csv", index_col="sonda").rellevancia
    rho = pd.read_csv(res / "correlacions_abs.csv", index_col=0)

    dades = carregar_resultats(res)

    # 1) Taula resum de qualitat i redundància
    t = taula_resum(dades, rellevancia, rho, args.lam, args.k)
    t.to_csv(out / "comparacio_metodes.csv", index=False)
    print("Comparació dels mètodes (k={}, λ={}):".format(args.k, args.lam))
    print(t.round(4).to_string(index=False))

    # 2) Solapament entre els subconjunts triats
    m, conjunts = solapaments(dades)
    m.to_csv(out / "solapament_jaccard.csv")
    print("\nSolapament (Jaccard) entre mètodes (Q-learning = millor llavor):")
    print(m.round(2).to_string())

    # 3) Sondes més escollides: les que surten a molts mètodes són les més robustes
    freq = Counter(s for S in conjunts.values() for s in S)
    f = pd.DataFrame(freq.most_common(), columns=["sonda", "metodes_que_la_trien"])
    f["rellevancia"] = f.sonda.map(rellevancia)
    f.to_csv(out / "sondes_frequents.csv", index=False)
    comuns = [s for s, n in freq.items() if n == len(ORDRE)]
    print(f"\nSondes triades per tots els mètodes ({len(comuns)}): {', '.join(sorted(comuns))}")

    # 4) Gràfiques
    grafica_puntuacio(t, out / "puntuacio.png")
    grafica_compromis(t, out / "rellevancia_redundancia.png")
    grafica_jaccard(m, out / "solapament_jaccard.png")
    print(f"\nTaules i gràfiques desades a {out}/")


if __name__ == "__main__":
    main()
