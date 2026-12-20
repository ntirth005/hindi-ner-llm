# Results folder

**Inputs**: saved from Kaggle runs and kept as they came. If you rerun the notebooks, `tools/fetch_raw.py --kaggle-user` replaces the two CSV files with yours (see [`docs/REPRODUCE.md`](../docs/REPRODUCE.md)).

| File | From | What it holds |
|---|---|---|
| `bakeoff_result.csv` | notebook 01 | 7 models with no training, 300 validation sentences |
| `pilot_summary.csv` | notebook 03 | learning-rate pilot: 12 training runs on 5,000 rows |
| `raw/` (not in git) | `tools/fetch_raw.py` and Kaggle downloads | per-run metrics and scored answers |

**Built by scripts**: don't edit these by hand.

| File | Built by | What it holds |
|---|---|---|
| `all_results.csv` | `tools/make_results_csv.py` | the scores of every stage in one table |
| `paired_differences.csv` | same | score gaps with 95% intervals |
| `loss_curves.csv` | same | training and validation loss by step |
| `graphs.html` | `tools/make_graphs.py` | the interactive graphs |
| `figures/` | `tools/export_figures.js` | the same graphs as SVG images |
| `error_analysis.csv` | `tools/error_analysis.py` | mistake counts per model |
| `error_examples_<model>.md` | same | sample mistakes with full sentences |
| `test_by_type.csv` | `tools/report_extras.py` | untrained and fine-tuned precision, recall, F1 by type |
| `test_cost.csv` | same | tokens per test sentence and inference time |

**Other:** `stage1_data_analysis.txt` is the printed output of `src/data_analysis.py`.

**Finding one stage in `all_results.csv`**: filter on two columns.

| Stage | `system` | `split` |
|---|---|---|
| Bake-off | `untrained-*` | `validation-300-bakeoff` |
| Pilot, before training | `untrained-zero-shot` | `validation-300` |
| Pilot, learning rate | `lr-sweep-*` | `validation-300` |
| Pilot, best learning rate and the rank / batch / dropout runs | `fine-tuned-5k*` | `validation-300` |
| Trained on 30,000 rows | `fine-tuned-30k` | `validation-300`, `validation-2000`, `test` |
| Second training seed | `fine-tuned-30k-seed1` | `validation-2000`, `test` |
| Untrained comparison | `untrained-*` | `test` |
