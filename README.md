# TourMT-Hi

**Tourism-domain machine translation for English→Hindi, English→Maithili and Hindi→English.**

Open MT models are usually judged on general-domain benchmarks such as FLORES-200. Travellers, guides and
tourism sites need something else: hotel listings, temple timings, ticket prices, getting around. TourMT-Hi asks:

1. **Domain gap:** how much do open MT models (NLLB-200, IndicTrans2) degrade on tourism text compared with
   general-domain text?
2. **Fine-tuning:** does LoRA fine-tuning on tourism data reduce the gap, and does it matter whether the data is
   something the model has **already seen** (arm A) or **new** in-domain text (arm B)?
3. **Transfer to Maithili:** does an adapter trained on English→Hindi help or hurt Maithili, a closely related,
   low-resource language?

> **Status (Dec 2026):** work in progress. Fine-tuning and the FLORES / IN22 evaluations are done (below).
> The TourMT-Hi tourism test set (Wikivoyage, 20 Indian destinations, human-checked Hindi and Maithili
> references) is being annotated and will be released here, together with a preprint, in early 2027.

## Preliminary results

IndicTrans2-200M (base) vs LoRA fine-tuned on 13,754 tourism pairs. LoRA rows are the mean of 3 seeds.
`Hindi leak` = share of Maithili outputs identified as Hindi (lower is better).

**English→Hindi**

| System | FLORES chrF++ | FLORES COMET | IN22-tourism chrF++ | IN22-tourism COMET |
|---|---|---|---|---|
| NLLB-600M | 54.46 | 0.800 | 49.67 | 0.803 |
| IndicTrans2-200M | 58.89 | 0.814 | 53.88 | 0.819 |
| + LoRA arm A (seen data) | 58.32 | 0.809 | 53.53 | 0.821 |
| + LoRA arm B (new data) | 58.77 | 0.813 | 53.63 | 0.820 |

**English→Maithili** (the adapters were trained on English→Hindi only)

| System | FLORES chrF++ | Hindi leak | IN22-tourism chrF++ | Hindi leak |
|---|---|---|---|---|
| IndicTrans2-200M | 50.31 | 0.9% | 47.11 | 0.6% |
| + LoRA arm A (seen data) | 47.84 | 5.3% | 44.64 | 4.7% |
| + LoRA arm B (new data) | 50.81 | 1.4% | 46.39 | 1.4% |

Early observations (to be confirmed on the TourMT-Hi test set):
- chrF++ is about 5 points lower on IN22 tourism text than on FLORES, but COMET does not drop. Different test
  sets, so not a direct comparison.
- Re-feeding data the model has already seen (arm A) slightly hurts English→Hindi on FLORES and clearly hurts
  Maithili, with more Hindi leaking into the output. New in-domain data (arm B) keeps the model stable.

Full tables: [`results/results.csv`](results/results.csv), significance tests (paired bootstrap, 1,000 samples):
[`results/significance.csv`](results/significance.csv), FLORES split by source:
[`results/flores_by_source.csv`](results/flores_by_source.csv).

## Data

| Set | Directions | Sentences | Notes |
|---|---|---|---|
| FLORES-200 devtest | en-hi, en-mai, hi-en | 1,012 | general domain |
| IN22 tourism subset | en-hi, en-mai | 169 | 2 sentences removed for overlap with training data |
| **TourMT-Hi test** *(coming soon)* | en-hi, en-mai, hi-en | up to 448 | English Wikivoyage, 20 destinations, references checked by native speakers |
| Arm A (fine-tuning) | en-hi | 13,754 + 500 dev | tourism-like pairs from ILCI and Samanantar (already in IndicTrans2's training data) |
| Arm B (fine-tuning) | en-hi | 13,754 + 500 dev | new Wikivoyage India pages (not test destinations), Hindi by IndicTrans2-1B |

All fine-tuning data is checked against every test set for exact and near-duplicate (8-gram) overlap.

## Layout

```
configs/    one YAML file per experiment
src/        scripts (translate.py, evaluate.py, ...)
data/       tourism test set and fine-tuning scripts
outputs/    system translations (one folder per run)
results/    metric tables (CSV)
notebooks/  Colab launchers and analysis
tests/      quick tests that run without a GPU
```

## Running an experiment

Every result comes from one command:

```bash
pip install -r requirements.txt
python src/translate.py --config configs/nllb600m_flores-devtest_en-hi.yaml
```

Add `--limit 20` for a quick test. Outputs go to `outputs/<run_name>/` together with the exact
config and package versions used.

FLORES+ (`openlanguagedata/flores_plus`) and IndicTrans2 models are gated on Hugging Face:
accept their terms and log in (`huggingface-cli login`) first.

## Tests

```bash
python -m pytest tests/
```

## Licences

- Code: [MIT](LICENSE).
- Wikivoyage-derived data (tourism test set, arm B): CC BY-SA 4.0.
- NLLB-200 models: CC BY-NC 4.0 (non-commercial).

## Citation

If you use this code or the test set, please cite it (GitHub's "Cite this repository" button, or
[`CITATION.cff`](CITATION.cff)). A paper citation will be added when the preprint is out.
