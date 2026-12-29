# Paired windows and signal quality

## Reproduce the waveform and interval comparisons

Run from the repository root in the Python environment specified by [the requirements file](../validation/requirements.txt). Replace ARCHIVES with the directory containing the relevant ZIP files.

The [input manifest](supplement/source_archives.json) links to each original dataset and records the expected sizes and SHA-256 checksums. Obtain the data from the repositories under their respective terms. The scripts recognize renamed ZIP files by size and checksum. Each archive is read in sequence. The scripts write aggregate results to a separate directory, leaving the supplied tables in [figure_data](figure_data/) available for comparison.

```sh
python paired_check/analysis/reanalyze_e4.py --archives ARCHIVES --out paired_check/computed
python paired_check/analysis/butqdb_control.py --archives ARCHIVES --out paired_check/computed
```

To analyze one E4 dataset, add `--dataset` and one of the following names in quotes. Use a separate output directory for each run.

- UNIVERSE, both ZIP files
- Wearable Exam Stress
- GalaxyPPG
- Nurse Stress

The [E4 protocol](supplement/e4_raw_protocol.json) specifies the 60-second grid, filtering, timing conventions, eligibility criteria and resampling parameters. The three outputs are the photoplethysmographic waveform, investigator-derived pulse intervals and device-reported interbeat intervals. Permutation entropy uses consecutive triples with chronological tie breaking and is divided by the natural logarithm of six.

## Interpret the aggregate tables

- **e4_raw_60s.csv** gives window counts and eligibility for each output. The mean of participant fractions assigns equal weight to each contributing participant. The pooled fraction assigns equal weight to each window with a known eligibility decision. A missing or unusable device clock can leave a decision unknown.
- **e4_raw_paired.csv** counts minutes in which both interval series, only one series or neither series qualified. Unknown decisions are counted separately. The difference is the detector fraction minus the device fraction on minutes with known outcomes for both series.
- **e4_raw_sensitivity.csv** varies the interval coverage threshold while keeping the other criteria fixed.
- **butqdb_raw_control.csv** reports complete minutes within each electrocardiogram quality class in the Brno University of Technology ECG Quality Database (BUT QDB). Waveform eligibility alone cannot establish whether individual beats can be detected.

## Electrodermal activity

The two electrodermal activity tables are provided as aggregate results. The optical and electrocardiographic scripts above do not reconstruct the underlying participant and window data for these tables.

- **wesad_eda_contrasts.csv** gives within-participant stress-minus-baseline differences in normalized permutation entropy. The columns `ci_low` and `ci_high` contain percentile limits from 2,000 participant resamples. The reported_ci_low and reported_ci_high fields contain the limits of a separate bootstrap estimate used in the two-panel figure. Both estimates use the same participants and mean differences. Their endpoints can differ beyond rounding.
- **edabe_eligibility.csv** summarizes the EDABE test split for the fixed eligibility rule. A 60-second window must have a finite estimate, a valid interval of width at most 0.20, observations for at least half of the window and at least three patterns. The target refers to the mean of the ten source fractions. This separate test does not overwrite the unknown eligibility of the EDABE tensor record with the same number of windows.
