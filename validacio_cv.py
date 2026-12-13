"""Validació externa: les sondes triades serveixen per separar Alzheimer de Control?

La funció objectiu només mesura rellevància estadística (Welch) i redundància, però no diu
res sobre si el subconjunt triat PREDIU el grup. Aquí ho comprovem amb un classificador
(regressió logística) i validació creuada estratificada repetida.

IMPORTANT (evitar fuita d'informació): els filtres de variància i Welch fan servir les
etiquetes. Si els calculéssim amb TOTES les mostres abans de la validació creuada, les
sondes ja haurien "vist" les mostres de test i la precisió sortiria inflada. Per això, DINS
de cada fold:
    1. es calculen les 50 candidates només amb les mostres d'entrenament;
    2. cada mètode (top-p, voraç, A*, Q-learning, aleatòria) tria 10 sondes;
    3. s'entrena el classificador amb les mostres d'entrenament i s'avalua amb les de test.
Com a referència afegim "50 candidates" (sense seleccionar) i "etiquetes barrejades" (hauria de
donar AUC ≈ 0.5: comprova que el procediment no té fuites).

Només 62 mostres (19 AD + 43 control): els resultats són sorollosos, per això es reporten
mitjana i desviació sobre molts folds.

Requereix data/GSE48350_series_matrix.txt.gz. Ús:
    python validacio_cv.py                  # 5 folds x 5 repeticions
    python validacio_cv.py --repeticions 2  # més ràpid
Escriu results/validacio_cv.csv (un resultat per fold) i results/validacio_cv_resum.csv.
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from millora_qlearning import QLearningInformat
from src.astar import AStar
from src.baselines import aleatoria, top_p, voraç
from src.data_loader import GRUP_ALZHEIMER, carregar_hipocamp
from src.filters import generar_candidates
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


def seleccions(cand, k: int, lam: float, llavor: int) -> dict[str, list[str]]:
    """Subconjunt triat per cada mètode a partir de les candidates d'un fold."""
    fo = FuncioObjectiu(cand, lambda_redundancia=lam, k=k)
    return {
        "aleatòria": aleatoria(fo, llavor=llavor, repeticions=1).sondes,
        "top-p": top_p(fo).sondes,
        "voraç": voraç(fo).sondes,
        "A*": AStar(fo).seleccionar().sondes,
        "Q-learning": QLearning(fo, seed=llavor).seleccionar(eval_every=0).sondes,
        "Q-learning informat": QLearningInformat(fo, seed=llavor)
        .seleccionar(episodes=1000, eval_every=0).sondes,
        "50 candidates": list(cand.sondes),
    }


def avaluar(sondes, X_tr, y_tr, X_te, y_te) -> tuple[float, float]:
    """Entrena una regressió logística amb `sondes` i retorna (AUC, exactitud balancejada)."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_tr[sondes], y_tr)
    prob = model.predict_proba(X_te[sondes])[:, 1]
    return roc_auc_score(y_te, prob), balanced_accuracy_score(y_te, prob > 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/GSE48350_series_matrix.txt.gz")
    ap.add_argument("--res", default="results")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeticions", type=int, default=5)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")  # avisos de convergència de sklearn, no rellevants aquí

    ds = carregar_hipocamp(args.data)
    y = (ds.etiquetes == GRUP_ALZHEIMER).astype(int).to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeticions, random_state=0)
    rng = np.random.default_rng(0)

    files = []
    for n, (tr, te) in enumerate(cv.split(ds.X, y)):
        # 1) Candidates calculades NOMÉS amb les mostres d'entrenament (sense fuita)
        ds_tr = replace(ds, X=ds.X.iloc[tr], etiquetes=ds.etiquetes.iloc[tr],
                        titols=ds.titols.iloc[tr])
        cand = generar_candidates(ds_tr)
        # Imputació amb la mediana d'entrenament, com fa FiltreVariancia
        X_tr = ds_tr.X[cand.sondes]
        X_te = ds.X.iloc[te][cand.sondes].fillna(X_tr.median())
        y_tr, y_te = y[tr], y[te]

        # 2) Cada mètode tria les seves sondes i 3) s'avalua al test
        for metode, S in seleccions(cand, args.k, args.lam, llavor=n).items():
            auc, acc = avaluar(S, X_tr, y_tr, X_te, y_te)
            files.append({"fold": n, "metode": metode, "auc": auc, "exactitud_balancejada": acc})

        # Control negatiu: mateixes sondes que A* però amb les etiquetes d'entrenament barrejades
        S = seleccions(cand, args.k, args.lam, llavor=n)["A*"]
        auc, acc = avaluar(S, X_tr, rng.permutation(y_tr), X_te, y_te)
        files.append({"fold": n, "metode": "etiquetes barrejades", "auc": auc,
                      "exactitud_balancejada": acc})
        print(f"fold {n + 1}/{cv.get_n_splits()} fet", flush=True)

    d = pd.DataFrame(files)
    d.to_csv(Path(args.res) / "validacio_cv.csv", index=False)
    resum = d.groupby("metode").agg(
        auc_mitjana=("auc", "mean"), auc_std=("auc", "std"),
        exactitud_mitjana=("exactitud_balancejada", "mean"),
        exactitud_std=("exactitud_balancejada", "std"),
    ).sort_values("auc_mitjana", ascending=False)
    resum.to_csv(Path(args.res) / "validacio_cv_resum.csv")
    print("\nValidació creuada (AUC i exactitud balancejada al test):")
    print(resum.round(3).to_string())


if __name__ == "__main__":
    main()
