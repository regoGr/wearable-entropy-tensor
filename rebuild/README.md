# Reconstructing the entropy tensor

This implementation starts with original recordings and creates condition-level records with the same 49 fields and index definitions as the accompanying tensor. The construction code reads [schema.json](schema.json) for the coordinate registry and field names. It never reads precomputed values, support counts or eligibility decisions. Only the separate comparison command reads the reference tensor. See [the main README](../README.md#construct-a-tensor-from-local-recordings) for installation and examples.

## Scope and reproducibility

The full run processes 20 physiological datasets. It uses a fixed order for source bootstrap draws. Full-run confidence limits therefore require all preceding conditions, even if a particular dataset is analyzed in isolation. A subset, a smoke test or a PE-only run may have different limits. See the [verification report](VERIFICATION.md) for the numerical checks.

Recompute the paper's reported comparisons from the supplied JSON with `python validation/matched_tensor.py`. Use the alternative input option in the main README to analyze a newly computed tensor. Always retain a comparison report with any results derived from a reconstruction.

## Environment and input layout

Use a clean CPython 3.14 environment and install [requirements.txt](requirements.txt). NumPy, SciPy, pandas and Numba handle signals and entropy estimation. PyArrow reads RELAX Parquet files. OpenPyXL reads BlueGreenPPG workbooks. For RAR inputs use a libarchive build that reads both RAR releases, available as `bsdtar` or `tar.exe` on the command search path. No external data transfer occurs during processing.

[config.example.json](config.example.json) lists all filename settings. [inputs.json](inputs.json) identifies input archives by byte length and SHA-256 digest. Each entry in `files` is an array of filenames. For UNIVERSE supply the two archives in the listed order. Paths relative to `data_dir` may contain subdirectories, for example `["additional/20_YAAD_original.zip"]`. Keep the local configuration out of version control. File names may differ across distributors. A repacked archive can have identical contents but a different hash. Check the internal layout before using such a file. Never use untrusted pickle files. Use the cited releases and verify checksums, particularly for WESAD and PPG-DaLiA.

The dataset IDs below follow [the registry](../DATA.md#dataset-index). Keep member names and directory structures as distributed.

| ID | Dataset | Members and analysis units |
|---:|---|---|
| 1 | BIDMC | Signal CSVs with WFDB headers. Use lead II and PLETH at 125 Hz. Group records belonging to the same source from the header. |
| 2 | WF-PPG | Preprocessed CSVs. Interpolate within each complete window at 100 Hz. Analyze chest ECG, wrist and finger pulse intervals. |
| 3 | Wearable Device | EDA.csv and tags.csv per task. Exclude the duplicate STRESS recording S02. Apply task-local decomposition. |
| 4 | WESAD | Subject pickle, wrist EDA and BVP and official 700 Hz labels. Use inward-rounded intervals in baseline and stress only. |
| 5 | BUT QDB | Stream 16-bit ECG in 30-minute blocks aligned to the 30, 60 and 120 s grids. The first three digits define the source cluster. Only the first block of an original record supplies missingness controls. |
| 6 | NSTDB | Interleaved WFDB 212 files for two ECG leads at six noise levels and the three two-channel noise controls. |
| 7 | PTT-PPG | WFDB 212 files grouped by subject across activities. Use ECG and six optical channels. |
| 8 | ScientISST MOVE | Use the digital and physical extrema in the EDF header. Compute the gain before scaling the integer samples. Read chest, forearm and wrist files separately. |
| 9 | EDABE | Semicolon-delimited training files and the separate test split. Training uses raw and expert-reconstructed EDA. The test stratum contributes only 60-second raw EDA permutation entropy. |
| 10 | MARSH | Anchor each recording to the duration of the impedance signal at 250 Hz. Infer the other grids from channel lengths. Compute annotation differences in native index units, with nonpositive differences marked missing. |
| 11 | QoL Stress | Analyze ECG at 250 Hz, native conductance exports and the two Fitbit heart-rate clocks. Keep conflicting values for the same timestamp as a gap. Short ECG segments retain their original duration. |
| 12 | UNIVERSE | Read two ZIP archives with Empatica exports and separate labeled lab tasks. Use the ten named tasks in LAB_TASKS. Read the signal block between the two copies of its index. Restore gaps on the 64 Hz task clock before assigning EDA and BVP samples to physical windows. For repeated device headers, map offsets to the initial epoch and collapse identical events. Conflicting intervals remain missing. |
| 13 | Wearable Exam Stress | Nested Data.zip. Read BVP, EDA and device IBI per participant and examination. |
| 14 | PPG-DaLiA | Read the subject files inside data.zip. Process chest ECG and respiration and wrist BVP and EDA. Deduplicate identical supplied R peaks before computing the reference intervals. |
| 15 | GalaxyPPG | Mark the Galaxy Watch status code −999 as missing before any interpolation. Resample each device on its own clock. Preserve long gaps and conflicting timestamps. Use Polar phone timestamps with the study offset, E4 microseconds and Galaxy Watch milliseconds. |
| 16 | WildPPG | WildPPG.mat. Analyze 200-sample arrays by participant and recording site. Do not infer a duration. |
| 17 | RELAX | Use four study periods of 7, 14, 14 and 7 days starting at 23:00 UTC on 25 February and 3 March, and at 22:00 UTC on 7 and 21 April 2024. Exclude the gap between March and April. Count scheduled but empty windows in the denominator. Use the first observed minute per day for the loss experiment. |
| 18 | Nurse Stress | Read one nested session archive at a time. Merge identical physical windows based on participant, representation, absolute start and duration. Count each first-minute control once. Normalize explicit repeated IBI headers. |
| 19 | BlueGreenPPG | Map experiments through Subjects.xlsx. Sort participants by numerical ID for source resampling. Calculate raw signal estimates on the 500 Hz export grid. Retain only named interval columns and preserve missing rows inside the recorded extent. |
| 20 | YAAD | Separate the two acquisition modes. Analyze all 5,000 samples as the supplied segment. Keep 128 and 256 Hz ECG sensitivity calculations distinct. For the 128 Hz GSR window, omit the first five seconds of neutral baseline before windowing. |
| 21 | Simulated descriptive features | Registry entry only. No archive, windows or estimates. |

## Estimation choices

- Within a recording, form complete, nonoverlapping 30, 60 and 120 second windows where the series supports a physical clock. Retain original segment lengths for the specified exports. Read counts of overlapping analysis conditions as repeated measurements.
- Derive peaks in the source window with fourth-order Butterworth filtering. For cardiac series use a minimum separation of 0.30 seconds. Use adjacent peaks within the interior of the same window and test intervals against 0.30–2.00 seconds. The respiratory branch uses 1–10 seconds. Resample waveforms at 25 Hz. The local filtering implementation excludes one second from each edge in the waveform and derived interval branches. Device intervals on an event clock must have both endpoints inside the trimmed window. A nonpositive time increment or a gap longer than 1.5 times the next interval (with a 0.3 s floor) inserts a missing marker. Supplied segments with no physical clock remain separate.
- For EDA, retain raw, tonic and residual series at 4 Hz when available. The task-based branch applies a common gate to the three representations. In the exploratory branch, resample each physical window separately, trim one second on both sides, and calculate the 0.05 Hz low-pass tonic component and residual. Any missing sample precludes the decomposition. Retain that window in the denominator. See [signals.py](signals.py) for the implemented thresholds. Unknown technical decisions remain null throughout aggregation.
- Apply the specified 5% or 20% missingness perturbation to a selected window of each eligible source segment. In the development strata the first eligible 60-second probe uses 5% random and 20% block loss, with exclusion, interpolation and time compression grouped within the same condition. In the exploratory strata use both fractions for random and contiguous loss. Preserve gaps for template formation. The random seed for each exploratory mask is the little-endian integer represented by the first eight bytes of the SHA-256 digest of the concatenated representation, record, loss type and fraction. WildPPG uses participant and site in place of representation and record. RELAX uses the participant, phase and day record. The development strata use the separate configuration seed.
- [estimators.py](estimators.py) implements normalized permutation entropy of order three with stable ties, dispersion entropy with six classes, sample entropy and centered fuzzy entropy of order two, multiscale entropy and refined composite multiscale dispersion entropy at scales 2–5. The tolerance for template matching is 0.2 times the population standard deviation of the original analysis window. A finite estimate and adequate support are evaluated separately.
- Each source contributes one fraction per condition. Report the unweighted mean of those fractions and the pooled count ratio separately. For means of entropy, average available values within each source, then across sources with values. Report percentile intervals by resampling sources with replacement when at least five sources are available. Leave the limits null for smaller groups. Initialize one NumPy generator with bootstrap_seed = 20261116. Sort conditions by dataset, analysis cohort, representation, modality, duration, variant, method name, scale and signal-to-noise ratio, placing missing values last. Modality is fixed within each representation. Sort sources within each condition, then draw 2,000 bootstrap samples independently for observed, finite, supported, technical and eligible fractions in that order. Skip undefined fractions and groups with fewer than five sources without consuming draws. Report the 2.5th and 97.5th percentiles. For full definitions see [aggregate.py](aggregate.py) and [DATA.md](../DATA.md).

## Running safely and interpreting results

Use a dedicated output directory with space for intermediate files. A full run covers millions of windows. The pair counts for sample and fuzzy entropy grow quadratically with window length. Processing long streams in batches limits memory use. Set NUMBA_NUM_THREADS to limit parallel calculations and ENTROPY_FILTER_THREADS to set the number of BUTQDB filtering threads (default 4). Results are saved after each dataset. Only one dataset is active at any point. Inner ZIP files and serialized arrays use scoped temporary streams. The streams are closed automatically even after exceptions. No uncompressed dataset directory is retained. The original archives are opened read-only.

| Command or option | Behavior |
|---|---|
| `check` | Check expected file sizes. Add `--hashes` for SHA-256 verification. |
| `run` | Build per-dataset checkpoints and a combined tensor. Add `--hashes` to require the manifest hashes. |
| `--only 1 3` | Override the configuration selection with IDs 1 and 3. The same option filters reference rows in the comparison. |
| `--smoke` | Limit the input per dataset. Test the readers and estimator paths. Counts and estimates are deliberately partial. |
| `--pe-only` | Use only order-three permutation entropy. Pass the same filter to the comparison. |
| `--cuda` | Accelerate double-precision sample and fuzzy template comparisons for longer inputs. CPU mode is the default. |
| `--resume` | Reuse matching checkpoints, rerunning incomplete datasets. Keep input layout and settings unchanged. Use a new output directory after editing the code or replacing archives. |
| `compare` | Write one CSV line per differing field, missing condition or extra condition. Provide a fresh output filename. The absolute tolerance defaults to 1e-8 and can be changed with `--atol`. |

The output subdirectories are `run`, `run-pe`, `smoke` and `smoke-pe`. The combined tensor of a subset or diagnostic run is named `partial_tensor.json`. Completed results use `tensor_records.json`. The generated checksum and run metadata stay in that output directory. Checkpoints contain local per-source sufficient statistics in sorted order without source names. Keep them private. Running `--resume` combines only datasets in the current selection.

Example for the three development datasets with IDs 1, 2 and 3, assuming the example output path in the main README.

```sh
python -m rebuild run --config config.local.json --only 1 2 3 --pe-only --resume
python -m rebuild compare ../reconstruction/run-pe/partial_tensor.json --only 1 2 3 --pe-only --output ../reconstruction/pe-differences.csv
```

Each difference must be interpreted before replacing a result or using it in a new analysis. An unknown gate, a known zero and an uncomputed coordinate are separate outcomes. The separate workflow for independent evaluation and common-minute checks remains in the companion directories.

## Optional GPU computation

The optional CUDA path requires an NVIDIA GPU compatible with compute capability 8.0 or later, the CUDA driver and the NVRTC runtime compiler with its built-in libraries. It compiles the bundled pairwise.cu locally. Set ENTROPY_NVRTC to the full path of the NVRTC shared library if it cannot be found automatically. The CPU and GPU paths apply the same template, gate and aggregation rules. Floating-point reductions can differ in the last digits.

## Full audit

Run the audit from the repository root after building the full tensor. Choose a new directory for each report.

```sh
python -m rebuild.audit ../reconstruction/run/tensor_records.json --output ../reconstruction/audit
```

The report includes every tested condition in records.csv, a by-dataset table, SHA-256 digests, exact and numerical match counts and a separate file of differences. The default absolute tolerance for floating-point results is 1e-8. No relative tolerance is used. Counts, statuses, coordinates and missing values must agree exactly. Use --atol 0 to require identical numerical values.
