# Reading the tensor

The [JSON file](tensor_records.json) stores one list per analysis condition. The array `fields` gives the order of the 49 values in each record. All indices are one-based. `axes.datasets` identifies the source, `axes.sensors` the sensing principle and output series, and `axes.methods` the estimator family.

```python
import json
from pathlib import Path

tensor = json.loads(Path("tensor_records.json").read_bytes())
for values in tensor["records"]:
    row = dict(zip(tensor["fields"], values, strict=True))
    if row["i"] == 18 and row["k"] == 1 and row["duration"] == 60 and row["variant"] == "baseline":
        print(row["j"], row["status"], row["eligible_source_fraction_mean"])
```

## Coordinates and conditions

| Key | Interpretation |
| --- | --- |
| `i` | Dataset index in the registry below |
| `j` | Output series. The pair `idea_id` and `representation` identifies a channel category and the form of its signal. A waveform and its derived intervals have separate indices. |
| `k` | Entropy estimator family |
| `analysis_cohort` | Within-dataset analysis stratum. The EDABE test stratum belongs to the registry. The four independent evaluation datasets are reported separately. |
| `duration` | Window duration in seconds. A null duration indicates segments defined by counts or events. |
| `variant` | Processing condition. `baseline` denotes the reference processing. Random and block missingness variants remove 5% or 20% of samples under the corresponding protocol. |
| `scale` | Coarse-graining factor. The single-scale estimators use 1. The multiscale estimators use 2 to 5. |
| `snr_db` | Signal-to-noise ratio in decibels when specified |

A triple `(i, j, k)` can have several records. A missing triple has no calculation. The 144 observed dataset–series pairs occupy 816 of the 14,364 possible coordinates. Use `status` to distinguish these three outcomes within the 10,723 calculated records.

| Status | Records | Meaning |
| --- | ---: | --- |
| `positive` | 2,717 | At least one window met the eligibility criteria |
| `zero` | 7,882 | No window qualified among the windows assessed, with a known positive denominator |
| `unknown` | 124 | Eligibility could not be determined from the available information |

A zero eligibility fraction does not imply zero entropy. The [heatmap](figures/README.md) groups representations by sensing principle. Each group displays the range of the condition-specific fractions, including sensitivity analyses. The [offline explorer](tensor_heatmap_en.html) gives the individual values.

## Counts and estimates

- `sources` counts contributing participants or source recordings for a condition. `evaluations` gives the denominator. Scheduled windows in RELAX include unobserved windows. `observed_evaluations` counts windows with observations.
- `finite`, `supported` and `technical` count windows with a finite estimate, enough valid samples or patterns for the estimator, and adequate signal quality, respectively. `eligible` counts windows meeting all requirements. `unknown_gate_evaluations` counts windows whose eligibility decision is missing. The counts should not be added together.
- For each criterion, `*_source_fraction_mean` gives equal weight to sources with a defined fraction. `*_fraction_sources` counts these sources. `*_ci_low` and `*_ci_high` give the confidence limits. `*_pooled_window_fraction` instead gives equal weight to windows. Fractions are in the range 0 to 1. The figures use percentages.
- `mean_source_finite`, `mean_source_supported` and `mean_source_eligible` give the corresponding entropy means across sources. `sources_with_*_value` counts sources with an estimate at that stage. Values are in the units of the respective estimator. Null indicates missing or inapplicable information.
- The same source may contribute to many conditions. The records cannot be treated as independent observations.

## Estimator families

- PE — permutation entropy
- DE — dispersion entropy
- SampEn — sample entropy
- FuzzyEn — fuzzy entropy
- MSE — multiscale entropy
- RCMDE — refined composite multiscale dispersion entropy

## Dataset index

The links point to the dataset providers. The method column lists the calculations represented in the tensor. A missing method indicates a gap in coverage. The final table has no time series.

| Index | Dataset | Output series | Methods |
| ---: | --- | ---: | --- |
| 1 | [BIDMC](<https://physionet.org/content/bidmc/1.0.0/>) | 4 | PE, SampEn, FuzzyEn |
| 2 | [WF-PPG](<https://springernature.figshare.com/articles/dataset/WF-PPG_A_Wrist-finger_Dual-Channel_Dataset_for_Studying_the_Impact_of_Contact_Pressure_on_PPG_Morphology/27011998>) | 3 | PE, SampEn, FuzzyEn |
| 3 | [Wearable Device](<https://physionet.org/content/wearable-device-dataset/1.0.1/>) | 3 | PE, SampEn, FuzzyEn |
| 4 | [WESAD](<https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection>) | 4 | PE, SampEn, FuzzyEn |
| 5 | [BUT QDB](<https://physionet.org/content/butqdb/1.0.0/>) | 2 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 6 | [MIT-BIH NSTDB](<https://physionet.org/content/nstdb/1.0.0/>) | 6 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 7 | [PTT PPG](<https://physionet.org/content/pulse-transit-time-ppg/1.1.0/>) | 14 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 8 | [ScientISST MOVE](<https://physionet.org/content/scientisst-move-biosignals/1.0.1/>) | 14 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 9 | [EDABE](<https://data.mendeley.com/datasets/w8fxrg4pv5/2>) | 2 | PE, SampEn, FuzzyEn |
| 10 | [MARSH](<https://zenodo.org/records/3673924>) | 11 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 11 | [QoL Stress](<https://zenodo.org/records/20757481>) | 5 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 12 | [UNIVERSE](<https://zenodo.org/records/10371068>) | 11 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 13 | [Wearable Exam Stress](<https://physionet.org/content/wearable-exam-stress/1.0.0/>) | 6 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 14 | [PPG-DaLiA](<https://archive.ics.uci.edu/dataset/495/ppg+dalia>) | 10 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 15 | [GalaxyPPG](<https://zenodo.org/records/14635823>) | 8 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 16 | [WildPPG · Hugging Face subset](<https://huggingface.co/datasets/eth-siplab/WildPPG>) | 4 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 17 | [RELAX](<https://zenodo.org/records/20701999>) | 1 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 18 | [Nurse Stress](<https://doi.org/10.5061/dryad.5hqbzkh6f>) | 6 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 19 | [BlueGreenPPG](<https://data.mendeley.com/datasets/6m8kmdv8ys/1>) | 21 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 20 | [YAAD](<https://repository.adu.ac.ae/items/a4c46c7b-6dc4-4269-aa6e-54073d8aa695/full>) | 9 | PE, DE, SampEn, FuzzyEn, MSE, RCMDE |
| 21 | [psychological_state_dataset](<https://www.kaggle.com/datasets/ziya07/psychological-state-identification-dataset>) | 0 | No time series |

See the [evaluation data sources](validation/DATA_SOURCES.txt) for the four datasets outside the registry.

## Local reconstruction

The [reconstruction guide](rebuild/README.md) lists the expected raw input formats and interpretation of rebuilt records. Candidate files add a separate `reconstruction` object with the profile, selected IDs and a partial-run flag. These fields are outside the record arrays. The 49-field ordering is the same in both files.
