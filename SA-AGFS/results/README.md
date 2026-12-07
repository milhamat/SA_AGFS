# Results of the paper (non-identifying)

After `python run.py all` on the real data, copy these files from `outputs/` into this folder and commit them. They contain no survey values: only metrics, question codes, fold numbers and hashed cluster identifiers.

- `fold_assignments_DHS_2017.csv`, `fold_assignments_MICS_2022.csv`, `fold_assignments_SSGI_2024.csv`
- `results_per_fold.csv`, `selected_variables_per_fold.json`, `sa_agfs_curves.json`
- `sensitivity_per_fold.csv`, `ssgi_rule_reference_per_fold.csv`
- `table*.csv`, `tableS*.csv`, `k_agreement.csv`, `size_grids.csv`, `paper_numbers.json`
- `fig*.png`

The tables and figures can then be checked without access to the microdata:

```bash
python run.py tables --out results
python run.py figures --out results
```

TODO (authors): add the files after the final run.
