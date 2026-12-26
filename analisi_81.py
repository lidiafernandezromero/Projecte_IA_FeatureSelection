"""Apartat 8.1: comparació de les sondes seleccionades.

Aquest script fa tres coses:
    1. Boxplots per veure si les sondes canvien entre Alzheimer i Control.
    2. Una taula amb el valor p i la mitjana de cada grup.
    3. Comprovar amb una regressió logística si les sondes permeten classificar les mostres.

Ús:   python analisi_81.py

Resultats a results/apartat_81/:
    boxplots.png       expressió Alzheimer vs Control de les 10 sondes d'A*
    taula_sondes.csv   valor p de Welch i mitjanes per grup
    classificacio.csv  accuracy, sensibilitat i especificitat
"""
# Llibreries generals
import gzip
import re
import warnings
from dataclasses import replace
from pathlib import Path

# Llibreries per als gràfics i les dades
import matplotlib
# Per desar les figures sense obrir cap finestra
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# Del classificador i la validació creuada (scikit-learn)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Funcions del nostre projecte
from src.astar import AStar
from src.baselines import top_p
from src.data_loader import GRUP_ALZHEIMER, GRUP_CONTROL, carregar_hipocamp
from src.filters import ConjuntCandidates, FiltreWelch
from src.objective import FuncioObjectiu
from src.qlearning import QLearning

# Fitxer de dades d'entrada i carpeta on es guarden els resultats
DADES = Path("data/GSE48350_series_matrix.txt.gz")
SORTIDA = Path("results/apartat_81")


def generar_candidates(ds):
    """Els mateixos filtres de src/filters.py (2.000 per variància, 50 per Welch).

    La imputació es fa amb NumPy: amb 54.675 columnes, la de pandas és molt lenta.
    """
    # Passem la taula a NumPy (files = mostres, columnes = sondes)
    v = ds.X.to_numpy(dtype=float)
    # Si falta algun valor, hi posem la mediana de la sonda
    v = np.where(np.isnan(v), np.nanmedian(v, axis=0), v)
    X = pd.DataFrame(v, index=ds.X.index, columns=ds.X.columns).dropna(axis=1)
    # Primer filtre: les 2.000 sondes que més varien
    sondes = X.var(axis=0).nlargest(2000).index
    # Segon filtre: les 50 sondes amb el valor p de Welch més baix
    welch = FiltreWelch(50)
    ds2 = welch.aplicar(replace(ds, X=X[sondes]))
    # Calculem la rellevància i les correlacions de les 50 candidates
    return ConjuntCandidates.construir(ds2, welch.valors_p)


def llegir_edats(ruta):
    """Edat de cada mostra segons les metadades de GEO (NaN si no hi és)."""
    # ids: codi de cada mostra, edats: edat de cada mostra
    ids, edats = [], {}
    with gzip.open(ruta, "rt", encoding="utf-8") as f:
        for linia in f:
            # Separem la línia per tabuladors i traiem les cometes
            camps = [c.strip().strip('"') for c in linia.rstrip("\n").split("\t")]
            if camps[0] == "!Sample_geo_accession":
                ids = camps[1:]
            elif camps[0] == "!Sample_characteristics_ch1":
                for gsm, valor in zip(ids, camps[1:]):
                    # Busquem textos del tipus "age (yrs): 85" i ens quedem amb el número
                    m = re.match(r"\s*age[^:]*:\s*(\d+)", valor, re.I)
                    if m:
                        edats[gsm] = int(m.group(1))
            # Aquí comença la matriu d'expressió, ja no cal llegir més
            elif camps[0] == "!series_matrix_table_begin":
                break
    return pd.Series(edats, dtype=float)


def boxplots(ds, sondes, p):
    # 10 gràfics: 2 files i 5 columnes, un per sonda
    fig, eixos = plt.subplots(2, 5, figsize=(12, 5.5))
    for eix, sonda in zip(eixos.flat, sondes):
        # Valors d'aquesta sonda separats en Control i Alzheimer
        grups = [ds.X.loc[ds.etiquetes == g, sonda].dropna()
                 for g in (GRUP_CONTROL, GRUP_ALZHEIMER)]
        # No dibuixem els atípics perquè ja es veuen tots els punts
        eix.boxplot(grups, showfliers=False, widths=0.6)
        for i, valors in enumerate(grups, start=1):  # cada punt és una mostra
            # Movem una mica els punts en horitzontal perquè no se superposin
            x = np.random.default_rng(i).normal(i, 0.06, len(valors))
            eix.scatter(x, valors, s=9, alpha=0.6)
        eix.set_xticks([1, 2], ["Control", "Alzheimer"])
        eix.set_title(f"{sonda}\np = {p[sonda]:.1e}", fontsize=9)
    for eix in eixos[:, 0]:
        eix.set_ylabel("Expressió")
    fig.tight_layout()
    fig.savefig(SORTIDA / "boxplots.png", dpi=200)
    plt.close(fig)


def classificar(ds, folds=5, repeticions=5):
    """CV estratificada: les sondes es tornen a triar dins de cada fold (sense fuita)."""
    # 0 = Control, 1 = Alzheimer
    y = (ds.etiquetes == GRUP_ALZHEIMER).astype(int).to_numpy()
    # 5 particions repetides 5 vegades, mantenint la proporció de cada grup
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeticions, random_state=0)
    files = []
    # tr = mostres per entrenar, te = mostres de test
    for n, (tr, te) in enumerate(cv.split(ds.X, y)):
        ds_tr = replace(ds, X=ds.X.iloc[tr], etiquetes=ds.etiquetes.iloc[tr],
                        titols=ds.titols.iloc[tr])
        # Les candidates es calculen només amb les mostres d'entrenament.
        # Si féssim servir totes les mostres hi hauria fuita d'informació (data leakage).
        cand = generar_candidates(ds_tr)
        # Mateixos paràmetres que a la resta del projecte
        fo = FuncioObjectiu(cand, lambda_redundancia=0.3, k=10)
        # Cada mètode tria les seves 10 sondes
        seleccions = {
            "top-p": top_p(fo).sondes,
            "A*": AStar(fo).seleccionar().sondes,
            "Q-learning": QLearning(fo, seed=n).seleccionar(eval_every=0).sondes,
        }
        for metode, S in seleccions.items():
            # Els valors que falten s'omplen amb la mediana d'entrenament
            mediana = ds_tr.X[S].median()
            # Estandarditzem les dades i apliquem la regressió logística
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(ds_tr.X[S].fillna(mediana), y[tr])
            pred = model.predict(ds.X.iloc[te][S].fillna(mediana))
            # Matriu de confusió: encerts i errors de cada grup
            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            # accuracy: encerts totals
            # sensibilitat: malalts ben detectats
            # especificitat: sans ben detectats
            files.append({"metode": metode,
                          "accuracy": (tp + tn) / len(te),
                          "sensibilitat": tp / (tp + fn),
                          "especificitat": tn / (tn + fp)})
        print(f"fold {n + 1}/{folds * repeticions}", flush=True)
    # Mitjana de les 25 proves per a cada mètode
    return pd.DataFrame(files).groupby("metode").mean()


def main():
    # Amaguem els avisos per no omplir la terminal
    warnings.filterwarnings("ignore")
    SORTIDA.mkdir(parents=True, exist_ok=True)
    ds = carregar_hipocamp(DADES)
    # Per als gràfics fem servir les sondes d'A* amb totes les mostres
    cand = generar_candidates(ds)
    sondes = AStar(FuncioObjectiu(cand, lambda_redundancia=0.3, k=10)).seleccionar().sondes
    # Les ordenem de menor a major valor p
    sondes = sorted(sondes, key=lambda s: cand.valors_p[s])

    boxplots(ds, sondes, cand.valors_p)
    mitjanes = ds.X[sondes].groupby(ds.etiquetes).mean().T
    mitjanes.insert(0, "valor_p", cand.valors_p[sondes])
    mitjanes.to_csv(SORTIDA / "taula_sondes.csv", index_label="sonda")

    # Classificació amb totes les mostres
    res = classificar(ds).assign(mostres="totes")

    # Comprovació de l'edat: repetim només amb controls d'edat comparable
    edats = llegir_edats(DADES).reindex(ds.X.index)
    if edats.notna().all():
        print("\nEdat per grup:")
        print(edats.groupby(ds.etiquetes).describe().round(1).to_string())
        # Ens quedem amb els controls que tenen com a mínim
        # l'edat del malalt més jove
        minim = edats[ds.etiquetes == GRUP_ALZHEIMER].min()
        m = (ds.etiquetes == GRUP_ALZHEIMER) | (edats >= minim)
        sub = replace(ds, X=ds.X[m], etiquetes=ds.etiquetes[m], titols=ds.titols[m])
        print(f"\nRepetim amb edat >= {minim:.0f}: {sub.etiquetes.value_counts().to_dict()}")
        res = pd.concat([res, classificar(sub).assign(mostres=f"edat >= {minim:.0f}")])
    else:
        print("\n[avís] No s'ha pogut llegir l'edat de totes les mostres.")

    res.to_csv(SORTIDA / "classificacio.csv")
    print("\n" + res.round(3).to_string())


# Només s'executa si cridem aquest fitxer directament
if __name__ == "__main__":
    main()