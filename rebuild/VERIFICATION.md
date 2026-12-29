# Verification against the study tensor

All 20 physiological datasets were processed from their original archives. All 21 archive sizes and SHA-256 digests matched [the input manifest](inputs.json). UNIVERSE consists of two archives. The descriptive registry entry supplies no physiological measurements.

## Results

| Check | Result |
|---|---:|
| Complete record keys | 10,723 |
| Missing, unexpected or duplicate keys | 0 |
| Fields per record | 49 |
| Records agreeing under the comparison rule | 10,723 |
| Numerically identical records without a tolerance | 7,168 |
| Records differing only within floating-point tolerance | 3,555 |
| Largest absolute floating-point difference | 7.31747996e-13 |
| Identical eligibility statuses | 10,723 |
| Matching occupied tensor cells | 816 |
| Matched waveform and interval comparisons | 450 |
| Matched dataset-level summaries | 162 |
| Matched method and duration summaries | 18 |

The comparison used a composite key of dataset, representation, estimator, cohort, duration, variant, scale and signal-to-noise ratio. It required exact agreement of coordinates, labels, counts, statuses and missing values. Floating-point estimates, proportions and confidence limits were compared with an absolute tolerance of 1e-8 and no relative tolerance. All 10,723 records also passed an additional comparison at an absolute tolerance of 1e-12. The [dataset-level results](verification_by_dataset.csv) include both exact and tolerance-based matches.

The reference is the tensor used in the article. The calculation reads only the schema and local input archives. Source-level counts and sums determine the final estimates. The independent audit reads the two tensors after the computation. The input archives and intermediate source-level statistics remain local.

The 113,368,420 scheduled evaluations include repeated methods and scales. Of these, 65,210,476 have observations and 48,157,944 correspond to scheduled RELAX windows without observations. These counts are dependent and cannot be interpreted as independent sample sizes.

## How to repeat the check

Use the [reconstruction guide](README.md) and keep the default seeds and 2,000 bootstrap replicates. The full computation was checked with CPython 3.14, the pinned dependencies, CPU estimators and optional double-precision CUDA pair comparisons for longer windows. Platform-specific rounding can change the number of exact decimal matches. The source order, missingness controls and aggregation rules do not depend on the execution order of dataset runs.

Run the two commands below from the repository root after reconstructing the tensor. Replace the example output paths with your own.

~~~sh
python -m rebuild.audit ../reconstruction/run/tensor_records.json --output ../reconstruction/audit
python validation/matched_tensor.py --tensor ../reconstruction/run/tensor_records.json --out ../reconstruction/matched
~~~

The reference SHA-256 digest is `689187e71dba9420dfc849ff880bcffed8cde4b15aaa23e597ccee506613705f`. The row-level audit is the numerical check. A file digest also depends on serialization and on whether the reconstruction metadata are included.
