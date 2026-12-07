# IA aplicada a l'expressió gènica: A* vs Q-learning

Projecte d'Intel·ligència Artificial (Grup F00). Comparem **A\*** i **Q-learning** en la
selecció de 10 sondes d'expressió gènica (dataset públic **GSE48350**, hipocamp:
19 Alzheimer + 43 control) que siguin rellevants i poc redundants.

> Les sondes seleccionades mostren patrons diferents entre grups, però **no** impliquen
> causalitat ni són biomarcadors clínics validats.

## Estat actual

| Part | Estat |
|---|---|
| Càrrega de dades i mostres de l'hipocamp | ✅ `src/data_loader.py` |
| Reducció de dimensionalitat (variància → Welch) | ✅ `src/filters.py` |
| Funció objectiu comuna (puntuació / cost / recompensa) | ✅ `src/objective.py` |
| Línies base (top-p, voraç, aleatòria) | ✅ `src/baselines.py` |
| A\* | ⏳ pendent |
| Q-learning | ✅ `src/qlearning.py` (+ `run_qlearning.py`) (+ `tests/test_qlearning.py`) |
| Avaluador / informe | ⏳ pendent |

## Estructura

```
src/            data_loader, filters, objective, baselines
tests/          proves amb dades sintètiques
notebooks/      exploració inicial (RegionsCerebrals.ipynb)
data/           aquí va GSE48350_series_matrix.txt.gz (no es puja a git)
results/        candidates.csv, correlacions_abs.csv, baselines.csv
run_pipeline.py
```

## Ús

```bash
pip install -r requirements.txt
# Descarrega GSE48350_series_matrix.txt.gz de
# https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48350  ->  data/
python run_pipeline.py
python run_qlearning.py --seeds 10 --plot   # CSV y gráfica en results/
pytest
```

## Funció objectiu (interfície pels qui implementen A\* i Q-learning)

```python
from src.data_loader import carregar_hipocamp
from src.filters import generar_candidates
from src.objective import FuncioObjectiu

cand = generar_candidates(carregar_hipocamp())   # 50 sondes candidates
fo = FuncioObjectiu(cand, lambda_redundancia=0.3, k=10)

fo.puntuacio(S)             # a maximitzar: mitjana(r) - λ·mitjana(|ρ|)
fo.cost_accio(S, i)         # A*: cost d'afegir i a S (frozenset)
fo.heuristica(S)            # A*: h(S), admissible
fo.recompensa_accio(S, i)   # Q-learning: -cost_accio
fo.es_terminal(S)           # |S| == k
```

**Coherència:** per a |S| = k, `cost_subconjunt(S) = 1 − puntuacio(S)` i és independent
de l'ordre d'inserció, de manera que A\*, Q-learning i les línies base optimitzen
exactament el mateix objectiu. Respecte a l'avantprojecte, el cost és
`(1−rᵢ)/k + λ·Σ|ρᵢⱼ|/C(k,2)` (només canvien les constants de normalització).

## Equip
Latifa Amlal · Irene Cozar · Lidia Fernández · Maria Farelo
