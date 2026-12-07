"""Càrrega del dataset GSE48350 i selecció de les mostres de l'hipocamp.

Objectiu 1 de l'avantprojecte: preparar i comprendre les dades biològiques.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

GRUP_ALZHEIMER = "Alzheimer"
GRUP_CONTROL = "Control"


@dataclass
class Dataset:
    """Matriu d'expressió (files = mostres, columnes = sondes) + etiquetes."""

    X: pd.DataFrame          # (n_mostres, n_sondes)
    etiquetes: pd.Series     # index = GSM, valors = "Alzheimer" / "Control"
    titols: pd.Series        # index = GSM, valors = títol original GEO

    def __post_init__(self) -> None:
        if not self.X.index.equals(self.etiquetes.index):
            raise ValueError("Les mostres de X i de les etiquetes no coincideixen.")


def obtenir_regio(titol: str) -> str:
    """Identifica la regió cerebral a partir del títol de la mostra GEO."""
    t = titol.lower()
    if "hippocampus" in t:
        return "Hipocamp"
    if "entorhinalcortex" in t or "entorhinal cortex" in t:
        return "Còrtex entorrinal"
    if "superiorfrontalgyrus" in t or "superior frontal gyrus" in t:
        return "Còrtex frontal superior"
    if "postcentralgyrus" in t or "post-central gyrus" in t:
        return "Gir postcentral"
    return "Altres"


def obtenir_grup(titol: str) -> str:
    """Classificació provisional Alzheimer/Control a partir del títol GEO.

    Segueix el criteri del notebook: '_ad_' o acabat en '_ad' => Alzheimer;
    la resta de mostres amb 'indiv' => Control.
    """
    t = titol.lower()
    if "_ad_" in t or t.endswith("_ad"):
        return GRUP_ALZHEIMER
    if "indiv" in t:
        return GRUP_CONTROL
    return "Revisar"


def llegir_metadades(ruta: Path) -> pd.DataFrame:
    """Llegeix només les línies de metadades (sense carregar la matriu)."""
    ids, titols = None, None
    with gzip.open(ruta, "rt", encoding="utf-8") as f:
        for linia in f:
            if linia.startswith("!Sample_geo_accession\t"):
                ids = linia.rstrip().split("\t")[1:]
            elif linia.startswith("!Sample_title\t"):
                titols = linia.rstrip().split("\t")[1:]
            if ids is not None and titols is not None:
                break
    if ids is None or titols is None:
        raise ValueError("No s'han trobat les metadades al fitxer series_matrix.")

    meta = pd.DataFrame({"GSM": ids, "title": titols})
    meta["GSM"] = meta["GSM"].str.strip().str.strip('"')
    meta["title"] = meta["title"].str.strip().str.strip('"')
    meta["regio"] = meta["title"].apply(obtenir_regio)
    meta["grup"] = meta["title"].apply(obtenir_grup)
    return meta


def carregar_hipocamp(ruta: str | Path = "data/GSE48350_series_matrix.txt.gz") -> Dataset:
    """Carrega GSE48350 i retorna el Dataset de l'hipocamp (62 mostres esperades)."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No es troba {ruta}. Descarrega GSE48350_series_matrix.txt.gz de GEO "
            "(https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48350) a la carpeta data/."
        )

    meta = llegir_metadades(ruta)

    df = pd.read_csv(ruta, sep="\t", comment="!", compression="gzip")
    df.columns = [str(c).strip().strip('"') for c in df.columns]

    meta_hip = meta[meta["regio"] == "Hipocamp"]
    gsm = [g for g in meta_hip["GSM"] if g in df.columns]

    X = df.set_index("ID_REF")[gsm].apply(pd.to_numeric, errors="coerce").T
    X.index.name = "GSM"

    meta_hip = meta_hip.set_index("GSM").loc[gsm]
    ds = Dataset(X=X, etiquetes=meta_hip["grup"], titols=meta_hip["title"])
    validar(ds)
    return ds


def validar(ds: Dataset) -> None:
    """Comprovacions de qualitat (secció 3.1 de l'avantprojecte)."""
    grups_estranys = set(ds.etiquetes.unique()) - {GRUP_ALZHEIMER, GRUP_CONTROL}
    if grups_estranys:
        raise ValueError(f"Mostres amb etiqueta no reconeguda: {grups_estranys}")
    n_nan = int(ds.X.isna().sum().sum())
    if n_nan:
        print(f"[avís] {n_nan} valors absents a la matriu (s'imputaran amb la mediana).")
