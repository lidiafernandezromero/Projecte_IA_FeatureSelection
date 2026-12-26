"""Filtres de reducció de dimensionalitat (objectiu 2) i conjunt de candidates.

Pipeline: 54.675 sondes -> FiltreVariancia (2.000) -> FiltreWelch (50).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from .data_loader import GRUP_ALZHEIMER, GRUP_CONTROL, Dataset


# Classe base: tots els filtres han de tenir el mètode aplicar()
class FiltreSondes(ABC):
    """Interfície comuna: aplicar(Dataset) -> Dataset."""

    @abstractmethod
    def aplicar(self, ds: Dataset) -> Dataset: ...


class FiltreVariancia(FiltreSondes):
    """Es queda amb les `n` sondes de més variància entre mostres."""

    def __init__(self, n: int = 2000):
        self.n = n

    def aplicar(self, ds: Dataset) -> Dataset:
        X = ds.X.copy()
        # Imputació amb la mediana de cada sonda (per si hi ha valors absents)
        X = X.fillna(X.median())
        X = X.dropna(axis=1)
        # Variància alta = el valor canvia molt entre mostres
        sondes = X.var(axis=0).nlargest(self.n).index
        return replace(ds, X=X[sondes])


class FiltreWelch(FiltreSondes):
    """Prova t de Welch Alzheimer vs Control; es queda amb les `n` de menor p."""

    def __init__(self, n: int = 50):
        self.n = n
        self.valors_p: pd.Series | None = None

    def calcular_p(self, ds: Dataset) -> pd.Series:
        # Separem les mostres en els dos grups
        ad = ds.X.loc[ds.etiquetes == GRUP_ALZHEIMER]
        ctrl = ds.X.loc[ds.etiquetes == GRUP_CONTROL]
        # equal_var=False és el que fa que sigui la prova de Welch
        res = ttest_ind(ad, ctrl, axis=0, equal_var=False, nan_policy="omit")
        return pd.Series(res.pvalue, index=ds.X.columns).dropna()

    def aplicar(self, ds: Dataset) -> Dataset:
        self.valors_p = self.calcular_p(ds)
        # Ens quedem les sondes amb el valor p més petit
        sondes = self.valors_p.nsmallest(self.n).index
        return replace(ds, X=ds.X[sondes])


# Aquí guardem tot el que necessiten els algorismes sobre les candidates
@dataclass
class ConjuntCandidates:
    """Les sondes candidates amb rellevància normalitzada i correlacions.

    rellevancia : r_i in [0,1], derivada de -log10(p) amb normalització min-max.
    corr_abs    : matriu |correlació de Pearson| entre totes les parelles.
    """

    sondes: list[str]
    valors_p: pd.Series
    rellevancia: pd.Series
    corr_abs: pd.DataFrame

    @classmethod
    def construir(cls, ds: Dataset, valors_p: pd.Series) -> "ConjuntCandidates":
        sondes = list(ds.X.columns)
        p = valors_p.loc[sondes].clip(lower=1e-300)  # evita log10(0)
        # Amb -log10, un valor p més petit dona un número més gran
        r = -np.log10(p)
        # Normalitzem entre 0 (la menys rellevant) i 1 (la més rellevant)
        rang = r.max() - r.min()
        r = (r - r.min()) / rang if rang > 0 else r * 0.0
        # Correlació en valor absolut: tant la positiva com la negativa
        # indiquen informació repetida
        corr = ds.X[sondes].corr().abs().fillna(0.0)
        return cls(sondes=sondes, valors_p=p, rellevancia=r, corr_abs=corr)

    def __len__(self) -> int:
        return len(self.sondes)

    def submostra(self, sondes: list[str]) -> "ConjuntCandidates":
        """Subconjunt reduït de candidates (útil per validar A* en espais petits)."""
        return ConjuntCandidates(
            sondes=list(sondes),
            valors_p=self.valors_p.loc[sondes],
            rellevancia=self.rellevancia.loc[sondes],
            corr_abs=self.corr_abs.loc[sondes, sondes],
        )


def generar_candidates(
    ds: Dataset, n_variancia: int = 2000, n_welch: int = 50
) -> ConjuntCandidates:
    """Pipeline complet de reducció de dimensionalitat."""
    # Primer el filtre de variància (no mira els grups)
    ds1 = FiltreVariancia(n_variancia).aplicar(ds)
    # Després el de Welch (sí que fa servir les etiquetes)
    welch = FiltreWelch(n_welch)
    ds2 = welch.aplicar(ds1)
    return ConjuntCandidates.construir(ds2, welch.valors_p)