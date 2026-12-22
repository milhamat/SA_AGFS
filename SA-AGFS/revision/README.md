# Code of the reported run (version used in the paper)

- `revision_run.py`: runs all strategies, ablations and checks per outer fold (writes `rev_outputs2/tasks/*.pkl`
  and `flow_*.json`); `run_revision.bat` is the Windows launcher used for the paper.
- `aggregate.py`: builds `summary.csv`, `table7.csv`-`table10_all.csv` and the fold-level files from the tasks.
- `figures.py`: draws Figures 1-5.
- `export_folds.py` / `export_folds.bat`: writes `folds_<survey>.csv` (fold assignment with hashed cluster
  identifiers) and checks the fold sizes against the run. Run it with scikit-learn 1.6.1: newer versions
  produce different splits.
- `check_config_equivalence.py`: loads every survey with the loaders of `revision_run.py` and with
  `sa_agfs.data.load_survey` + `../datasets_config.py`, and reports any difference in candidate values,
  categorical/numeric split, outcome, clusters, weights, regions or record counts. Run from the SA-AGFS
  folder with the survey files in `data/`: `python revision/check_config_equivalence.py`.

Data settings of the run (identical in `../datasets_config.py`):

| | Bangladesh DHS 2017-18 | Thailand MICS 2022 | Indonesia SSGI 2024 |
|---|---|---|---|
| file | `BDKR7RFL.DTA` | `final_data_mics_thai22.csv` | `SSGI24.csv` (`;`, decimal comma) |
| outcome | `HW70 < -200`; `HW70` missing or ≥ 9996 excluded | `stunting == 1` | `P1202A == 1`; `P1202A` not in {1, 2} excluded |
| candidates | 30 (23 categorical) | 19 (18 categorical; `HH7A` numeric) | 24 (16 categorical) |
| non-response codes | `M19` ≥ 9996, `V437`/`V438` ≥ 9994 → missing | none | none |
| clusters (grouped folds) | `v001` | none (record-level folds) | `PSU` |
| weights (check f) | `v005` / mean | none | `w_ind_final` / mean |
| regions (check g) | `v024` | `HH7A` | `P101` |

`revision_run.py` expects this working-folder layout (as on the authors' machine):

```
work/
├── revision_run.py, aggregate.py, figures.py, export_folds.py, run_revision.bat
├── SA-AGFS/                          the package folder of this repository
├── Bangladesh 2017-18/BDKR7RDT/BDKR7RFL.DTA
├── final_data_mics_thai22.csv
└── SSGI24.csv
```

The survey files are not redistributed. The package in `../sa_agfs` (`run.py`) is the cleaned implementation
of the same method and reads the same data through `../datasets_config.py`.
