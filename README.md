# Wearable biosensors and entropy estimation

How often can an entropy estimator be applied to a physiological signal? A sensor can produce several time series. A pulse waveform, intervals between detected peaks and intervals exported by a device may have different usable windows even when they cover the same period.

This repository provides the numerical tensor, an offline explorer, aggregate results and analysis code for *Eligibility of Wearable Biosensor Signals for Entropy Estimation Across Sensing Principles and Signal Representations. A Tensor Approach*.

[Explore the heatmap](tensor_heatmap_en.html) · [Printable heatmap](figures/tensor_heatmap_en.pdf) · [Tensor structure](figures/tensor_axes_en.pdf) · [Field guide](DATA.md)

Download the repository and open `tensor_heatmap_en.html` locally in a browser. Choose a dataset and estimator, then select a cell to inspect window counts and analysis conditions. The HTML file contains the data for the interactive view. Keep the other files beside it for links to the printable figure and full tensor.

## Scope

We examined **25 datasets**. The tensor registry contains 20 datasets of physiological time series and one table of simulated features. The latter has no time series and contributes no calculated cells. Four separate datasets were used to compare pulse-derived and electrocardiographic estimates.

- **21 × 114 × 6** coordinates identify a dataset, a sensing principle with an output series, and an entropy estimator family. The tensor holds 10,723 records in 816 occupied cells. The [field guide](DATA.md) explains the different meanings of zero, unknown eligibility and an empty cell.
- **25 matched pairs from nine datasets** yield 450 comparisons across six estimators and three window durations. For permutation entropy in 60-second windows, the mean eligible fraction across datasets was 99.13% for waveforms and 78.14% for intervals. Every dataset received equal weight.
- **Four separate evaluation datasets** contain 162 participants. At least one paired minute was available for 151 participants, including 17 of 20 in the two wrist datasets. Similar estimates of entropy can occur when event counts differ substantially.

| Evaluation dataset | Participants with paired minutes | Paired minutes | Minutes with entropy difference ≤ 0.05 | Of these, event counts differed by ≥ 10 |
| --- | ---: | ---: | ---: | ---: |
| WRIST | 7/8 | 92 | 88 | 58 |
| IEEE Signal Processing Cup | 10/12 | 35 | 15 | 6 |
| CapnoBase | 42/42 | 313 | 173 | 3 |
| MIMIC PERform | 92/100 | 671 | 381 | 26 |

The table reports absolute differences in normalized permutation entropy and event counts. The last column is conditional on the preceding column. Minutes from the same participant are correlated. The four datasets differ in recording conditions and reference annotations. Interpret their estimates separately. These comparisons do not establish performance during a work shift.

## Verify the supplied results

Run commands from the repository root. The first check uses only the Python standard library and works offline. The validation and figure scripts use a Python 3.13 environment. Raw reconstruction has its own Python 3.14 environment.

```sh
python verify.py
```

This checks the [tensor checksum](tensor_records.sha256), matches all heatmap entries to the tensor, recomputes the equal-dataset summaries from the matched pairs and checks evaluation counts against the table above.

## Construct a tensor from local recordings

The [reconstruction guide](rebuild/README.md) describes the 20 input datasets, preprocessing, estimator definitions and limits of verification. The scripts compute their own values from raw archives. The reference tensor is used for comparison only. See the [full-run verification](rebuild/VERIFICATION.md) for coverage, exact agreement and numerical tolerances.

1. Obtain the datasets you want to process from the [dataset index](DATA.md#dataset-index). Keep the original ZIP and RAR files outside the repository. The two UNIVERSE archives belong to one dataset. The descriptive feature table has no time series and requires no input.
2. Use a separate environment for reconstruction. Python 3.14 was used for these scripts. For datasets 10 and 19, install libarchive's `bsdtar` or use a Windows `tar.exe` with RAR support. For the independent evaluation and figure scripts below, use their separate dependency files.
3. From the repository root, install the dependencies and copy the configuration template.

```sh
python -m pip install -r rebuild/requirements.txt
python -c "from shutil import copyfile; copyfile('rebuild/config.example.json', 'config.local.json')"
```

Edit `config.local.json` before running the code. Replace `INSERT YOUR DATA DIRECTORY HERE` with the directory containing your own archives. Replace `INSERT YOUR OUTPUT DIRECTORY HERE` with a separate writable directory. The example below shows the two directory settings. Keep the other keys from the template.

```json
{
  "data_dir": "../recordings",
  "output_dir": "../reconstruction"
}
```

Paths are relative to the **configuration file**. Use forward slashes on Windows or double each backslash in JSON. Set `files` for local filenames or subdirectories. A single absolute file path is also accepted. List the desired IDs in `datasets` or pass `--only` on the command line. `bootstrap_replicates` sets the number of source resamples, the development masks use `seed`, and `bootstrap_seed` controls the single source-resampling stream. Keep the defaults for replication.

### Test one dataset

```sh
python -m unittest discover -s rebuild -t .
python -m rebuild check --config config.local.json --only 1
python -m rebuild run --config config.local.json --only 1 --smoke
```

The first command runs without any recordings. For the complete release, omit the dataset filter. The last one uses a small sample from BIDMC. The output is labeled `partial_tensor.json`. A smoke run checks code paths and does not estimate the full study results.

### Rebuild and compare

```sh
python -m rebuild check --config config.local.json --hashes
python -m rebuild run --config config.local.json --resume
python -m rebuild.audit ../reconstruction/run/tensor_records.json --output ../reconstruction/audit
```

Adjust the last two paths to your output folder. The program processes one dataset at a time. For all 20 inputs use a new output folder or add the same resume option after a partial run. Nested archives are streamed through temporary files removed on exit. Resume reuses completed dataset checkpoints if the input metadata, settings and program still match. Optional `--hashes` on the run also checks every input digest and records it in the checkpoints. A full run is computationally expensive. Add `--cuda` to the run command for optional acceleration. See the reconstruction guide for requirements. The `--pe-only` option restricts estimation to permutation entropy. Confidence limits for subsets can differ because resampling follows the complete condition order.

The comparison checks both missing and extra conditions and every record field. Exit status 1 reports differences. The program never fills missing estimates from the reference. For a complete reconstructed tensor, reproduce the paired summaries in a separate output directory.

```sh
python validation/matched_tensor.py --tensor ../reconstruction/run/tensor_records.json --out ../reconstruction/matched
```

## From the supplied tensor and summary tables

Use a separate Python 3.13 environment here. The commands below regenerate the matched results in `validation/results`, the English plots and the LaTeX table rows. They overwrite the corresponding generated files. Running them requires no participant recordings.

```sh
python -m pip install -r validation/requirements.txt
python validation/matched_tensor.py
python validation/figures_tables.py
python validation/transfer_figures.py
python figures/draw_heatmap_en.py
python figures/draw_english_figures.py
python verify.py
```

The [eligibility difference plot](validation/gap_en.pdf) displays paired comparisons and the [event-count plot](validation/transfer_en.pdf) displays the four evaluation datasets. The [figure guide](figures/README.md) gives the legend and explains each comparison. The [matched summary](validation/results/matched_summary.csv) includes all 18 estimator–duration combinations and estimates after leaving out one dataset at a time.

### Independent evaluation from original recordings

Obtain the four evaluation archives under the [providers' terms](validation/DATA_SOURCES.txt). The [input manifest](validation/transfer_inputs.json) lists the expected filenames and checksums. Keep the archives outside the repository. Replace `ARCHIVES` with their directory.

```sh
python validation/wrist_reference.py ARCHIVES/wrist-ppg-during-exercise-1.0.0.zip --out computed
python validation/external_transfer.py ARCHIVES --out computed
```

Compare the eight resulting CSV files with the corresponding files in [validation/results](validation/results/). The two commands use the same WRIST participants. They give matching main point estimates. Confidence limits can vary slightly because the bootstrap draws are consumed in different orders. The [analysis plan](validation/transfer_plan.json) describes the scenarios. Electrocardiographic reference events in IEEE and MIMIC PERform were detected algorithmically.

See the [paired analysis instructions](paired_check/README.md) for the four Empatica E4 datasets and the Brno University of Technology ECG Quality Database. The paired analyses apply their own time grids and eligibility rules. Their denominators can differ from those of the tensor. The WESAD and EDABE tables in that directory summarize separate analyses. The raw tensor readers for these datasets are in [development.py](rebuild/development.py).

## Data access and attribution

The [condition-level tensor](tensor_records.json) and the reconstruction programs are distributed without raw recordings or participant-level time series. Keep the local configuration, input data, checkpoints and temporary outputs outside version control.

The [dataset index](DATA.md#dataset-index) links to the original repositories. Cite the original datasets and follow their access and reuse conditions. The independent evaluation sources and publication identifiers are listed in [DATA_SOURCES.txt](validation/DATA_SOURCES.txt).
