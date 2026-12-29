# Reproduce the figures

Run these commands from the repository root. The scripts redraw five PDF files from the [tensor](../tensor_records.json) and [aggregate tables](../paired_check/figure_data/). They require no raw recordings or network connection after installation.

```sh
python -m pip install -r validation/requirements.txt
python figures/draw_heatmap_en.py
python figures/draw_english_figures.py
```

## Reading the tensor

[The diagram](tensor_axes_en.pdf) shows the three indices of a tensor entry $T_{ijk}$. Index $i$ selects a dataset, $j$ a sensor and signal representation, and $k$ an entropy estimator. The dimensions are 21 × 114 × 6. A coordinate may have several records under different analysis conditions.

[The three-page heatmap](tensor_heatmap_en.pdf) groups signal representations by sensor within each dataset. Each percentage is the mean of the eligible-window fractions across participants or source recordings, with equal weight per source. Where values differ, adjacent numbers show the minimum and maximum across representations and conditions. They do not form a confidence interval.

| Symbol or color | Meaning |
| --- | --- |
| Light green to dark blue | Positive percentages up to 100%. The scale starts just above zero (`0+`). |
| Yellow `0` | The denominator was known and positive. No window qualified. |
| Gray `—` | No calculation was recorded for this combination. |
| Lilac `?` | A calculation was recorded but the fraction was unknown. A question mark next to a number indicates that some records had known values and others did not. |

The columns show permutation entropy (PE), dispersion entropy (DE), sample entropy (SampEn), fuzzy entropy (FuzzyEn), multiscale entropy (MSE) and refined composite multiscale dispersion entropy (RCMDE). The sensor rows include electrocardiography (ECG), photoplethysmography (PPG), electrodermal activity (EDA) and respiration. Heart rate and noise controls appear where available. WildPPG denotes the Hugging Face subset. The [interactive heatmap](../tensor_heatmap_en.html) provides further detail.

## Reading the comparisons

Points show estimates and horizontal lines show 95% confidence intervals.

- The [PE comparison](pe_contrasts_en.pdf) shows eligibility for 60-second Nurse Stress windows in panel A. Panel B shows the mean within-participant difference in normalized PE for WESAD (stress minus baseline, 15 participants). The reported limits come from `reported_ci_low` and `reported_ci_high` in `wesad_eda_contrasts.csv`.
- [E4 eligibility](../paired_check/figures/e4_coverage_en.pdf) compares the PPG waveform, intervals derived from detected peaks and device-reported interbeat intervals on the same 60-second grid. It uses the participant means in `e4_raw_60s.csv`.
- The [WESAD plot](../paired_check/figures/wesad_eda_en.pdf) uses the same stress-minus-baseline differences with limits from 2,000 participant resamples (`ci_low` and `ci_high`). The [analysis notes](../paired_check/README.md) describe the supplied tables.
