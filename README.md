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
| A\* |  ✅ `src/astar.py` (+ `run_astar.py`) (+ `tests/test_astar.py`) |
| Anàlisi d'A\* | ✅ `analisi_astar.py` |
| Q-learning | ✅ `src/qlearning.py` (+ `run_qlearning.py`) (+ `tests/test_qlearning.py`) |
| Comparació final (qualitat i redundància) | ✅ `comparar.py` (+ `tests/test_comparar.py`) |
| Robustesa (λ i k), millora de Q-learning, validació amb classificador | ✅ `comparar_parametres.py`, `millora_qlearning.py`, `validacio_cv.py` |

## Estructura

```
src/            data_loader, filters, objective, baselines, astar, qlearning
tests/          proves amb dades sintètiques
notebooks/      exploració inicial (RegionsCerebrals.ipynb)
data/           aquí va GSE48350_series_matrix.txt.gz (no es puja a git)
results/        resultats de les execucions
    astar/
        optimitzacions/     comparació de les versions d'A*
        escalabilitat/      execucions amb diferents valors de k
        lambda/             execucions amb diferents valors de lambda
        grafiques/          taules i gràfiques de l'anàlisi
    comparacio/             taula i gràfiques de la comparació final (comparar.py)
run_pipeline.py
run_astar.py
run_qlearning.py
analisi_astar.py
analisi_qlearning.py
comparar.py
comparar_parametres.py
millora_qlearning.py
validacio_cv.py
run_all.py
```

## Ús

```bash
pip install -r requirements.txt
# Descarrega GSE48350_series_matrix.txt.gz de
# https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48350  ->  data/
python run_pipeline.py
python run_astar.py
python analisi_astar.py
python run_qlearning.py --seeds 10 --plot   # CSV y gráfica en results/
python comparar.py                          # comparació final -> results/comparacio/
python run_all.py                           # tot el bàsic d'una vegada (~1 min)
python run_all.py --tot                     # + barrido λ/k, millora Q-learning i validació (~15 min)
python -m pytest -v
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


## A*
La cerca A* selecciona un subconjunt de k sondes entre lescandidates, minimitzant el cost de la funció objectiu.

### Execució
```bash
python run_astar.py --k 10 --lam 0.3 --out astar.csv
```

| Paràmetre | Descripció                     | Valor per defecte |
-----------------------------------------------------------------
| `--res`   | Directori de resultats         | `results`         |
| `--k`     | Nombre de sondes a seleccionar | 10                |
| `--lam`   | Pes de la redundància          | 0.3               |
| `--out`   | Nom del CSV de sortida         | `astar.csv`       |

### Heurístiques
S'han implementat diferents versions de l'heurística:
- H1: només considera la rellevància.
- H2: incorpora la redundància respecte a les sondes seleccionades.
- H2 NumPy: versió vectoritzada de H2.
- H3 NumPy: adapta H2 a l'ordre de generació dels successors.

Per defecte s'utilitza H3 NumPy. Es pot canviar l'heurística modificant el mètode `heuristica()` de `src/astar.py`.
També s'ha implementat la generació ordenada de successors i la poda mitjançant una cota superior obtinguda amb el mètode voraç.

### Anàlisi de resultats
```bash
python analisi_astar.py
```

L'script llegeix els CSV de les execucions anteriors i genera les taules i gràfiques a `results/astar/grafiques/`, sense tornar a executar A*.
S'analitzen les optimitzacions, l'escalabilitat segons k i la influència del paràmetre lambda.

### Tests
```bash
python -m pytest tests/test_astar.py -v
```

Es comprova la validesa de les solucions, l'optimalitat mitjançant força bruta, les mètriques de cerca, les heurístiques i la poda.