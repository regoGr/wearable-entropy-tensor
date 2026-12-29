"""Command-line interface for local reconstruction and independent comparison."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import csv
import json
import math
import os
import tempfile
from collections import Counter
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    tmp = path.with_suffix(path.suffix+".partial")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def fingerprint(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4*1024**2), b""):
            h.update(b)
    return h.hexdigest()


def package_id():
    paths = sorted(HERE.glob("*.py")) + [HERE/"schema.json", HERE/"pairwise.cu"]
    return sha256("".join(fingerprint(p) for p in paths).encode()).hexdigest()


def resolve(base, name):
    if not name or "INSERT YOUR" in name:
        raise ValueError("Set data_dir and output_dir in a local copy of config.example.json.")
    return (base / Path(name).expanduser()).resolve()


def setup(args):
    file = args.config.resolve()
    cfg = load(file)
    data = resolve(file.parent, cfg["data_dir"])
    out = resolve(file.parent, cfg["output_dir"])
    if out in (ROOT, HERE, data) or out.is_relative_to(HERE):
        raise ValueError("Choose a separate output directory. Keep input and output apart.")
    indices = args.only or cfg["datasets"]
    if not indices or len(set(indices)) != len(indices) or not set(indices) <= set(range(1, 21)):
        raise ValueError("Select distinct physiological datasets 1 through 20.")
    inputs = {}
    for i in sorted(indices):
        files = cfg["files"][str(i)]
        if not isinstance(files, list) or len(files) != (2 if i == 12 else 1):
            raise ValueError(f"Check file list for dataset {i}. UNIVERSE needs two archives.")
        inputs[i] = [resolve(data, name) for name in files]
    if len({p for l in inputs.values() for p in l}) != sum(map(len, inputs.values())):
        raise ValueError("The same input file is listed twice.")
    if int(cfg["bootstrap_replicates"]) < 1:
        raise ValueError("bootstrap_replicates must be positive")
    return cfg, out, inputs


def check(args):
    _, _, inputs = setup(args)
    reference = load(HERE/"inputs.json")
    failures = []
    for i, paths in inputs.items():
        for f, meta in zip(paths, reference[str(i)]):
            state = "missing"
            if f.is_file():
                state = "size differs" if f.stat().st_size != meta["bytes"] else "size OK"
                if args.hashes:
                    state = "hash OK" if fingerprint(f) == meta["sha256"] else "hash differs"
            print(f"{i:02} {f.name}  {state}", flush=True)
            if not state.endswith("OK"):
                failures.append(i)
    return int(bool(failures))


def run(args):
    from . import development, waveforms, wearables
    from .aggregate import combine, tensor
    from .batch import BatchedCollector
    cfg, out, files = setup(args)
    profile = ("smoke" if args.smoke else "run") + ("-pe" if args.pe_only else "")
    run_dir = out/profile
    missing = [str(f) for v in files.values() for f in v if not f.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files\n"+"\n".join(missing))
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(run_dir.iterdir()):
        raise FileExistsError("Use a fresh output directory or add --resume for the same analysis.")
    code = package_id()
    expected = load(HERE/"inputs.json")
    stats = {}
    manifest = []
    bootstrap_seed = int(cfg.get("bootstrap_seed", 20261116))
    for i, paths in files.items():
        meta = dict(dataset=i, program=code, mode=profile, seed=int(cfg["seed"]),
                    bootstrap_seed=bootstrap_seed, cuda=args.cuda,
                    bootstrap_replicates=int(cfg["bootstrap_replicates"]),
                    inputs=[dict(size=p.stat().st_size, modified_ns=p.stat().st_mtime_ns,
                                 sha256=fingerprint(p) if args.hashes else None) for p in paths])
        if args.hashes and any(item["sha256"] != original["sha256"]
                               for item, original in zip(meta["inputs"], expected[str(i)])):
            raise ValueError(f"Archive hash differs for dataset {i}. Verify the release before processing.")
        checkpoint = run_dir/f"dataset-{i:02}.json"
        if args.resume and checkpoint.exists():
            report = load(checkpoint)
            if report["metadata"] != meta:
                raise ValueError(f"Inputs, settings or code changed for {i}. Use a fresh output directory.")
        else:
            print(f"Processing dataset {i:02}", flush=True)
            acc = BatchedCollector(i, seed=meta["seed"], repeats=meta["bootstrap_replicates"],
                                   smoke=args.smoke, pe_only=args.pe_only, use_cuda=args.cuda)
            module = development if i in (1, 2, 3, 4, 9) else (
                waveforms if i in (5, 6, 7, 8, 10, 14, 19, 20) else wearables)
            # Set the spool directory for one archive at a time and remove it on exit.
            previous = tempfile.tempdir
            with tempfile.TemporaryDirectory(prefix="stream-", dir=run_dir) as temp:
                try:
                    tempfile.tempdir = temp
                    module.run(paths, acc)
                finally:
                    tempfile.tempdir = previous
            acc.flush()
            if not acc.stats:
                raise ValueError(f"No source observations for dataset {i}")
            # Keep sufficient statistics in source order, without source names.
            report = dict(metadata=meta, groups=[
                (key, [v[z] for z in sorted(v, key=str)]) for key, v in acc.stats.items()])
            if acc.device is not None:
                acc.device.close()
            write(checkpoint, report)
            del acc
        for key, rows in report["groups"]:
            if key[0] != i or tuple(key) in stats:
                raise ValueError("Checkpoint has duplicate or mislabelled keys")
            stats[tuple(key)] = rows
        manifest.append(meta)
        print(f"Dataset {i:02}  {len(report['groups'])} conditions", flush=True)
    print("Computing source bootstrap intervals", flush=True)
    result = tensor(list(combine(stats, int(cfg["bootstrap_replicates"]), bootstrap_seed)))
    result["reconstruction"] = dict(profile=profile, datasets=list(files),
                                    partial=args.smoke or args.pe_only or len(files) != 20)
    if not result["reconstruction"]["partial"]:
        counts = result["counts"]
        if (counts["occupied"], counts["records"]) != (816, 10723):
            print("Coverage differs from the reference. Review the comparison before interpretation.",
                  file=sys.stderr)
    target = run_dir/("partial_tensor.json" if result["reconstruction"]["partial"] else "tensor_records.json")
    if (target.resolve() == ROOT/"tensor_records.json" or target.is_symlink()):
        raise ValueError("Output cannot replace the reference tensor")
    write(target, result)
    write(run_dir/"run_metadata.json", manifest)
    (run_dir/(target.stem+".sha256")).write_text(f"{fingerprint(target)}  {target.name}\n", encoding="ascii")
    print(target, result["counts"])
    return 0


def indexed(obj):
    keys = ["i", "j", "k", "analysis_cohort", "duration", "variant", "scale", "snr_db"]
    out = {}
    for row in obj["records"]:
        entry = dict(zip(obj["fields"], row, strict=True))
        coord = tuple(entry[k] for k in keys)
        if coord in out:
            raise ValueError("Repeated coordinate and condition")
        out[coord] = entry
    return keys, out


def equal(x, y, atol):
    if type(x) is int or type(y) is int or isinstance(x, bool) or isinstance(y, bool):
        return x == y
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return math.isclose(x, y, rel_tol=0., abs_tol=atol)
    return x == y


def compare(args):
    if not math.isfinite(args.atol) or args.atol < 0:
        raise ValueError("Use a finite, nonnegative absolute tolerance")
    source, candidate = load(args.reference), load(args.candidate)
    if source["axes"] != candidate["axes"] or source["fields"] != candidate["fields"]:
        raise ValueError("Axis labels or tensor fields differ")
    names, ref = indexed(source)
    _, tested = indexed(candidate)
    ref_n = len(ref)
    if args.only:
        ref = {k: v for k, v in ref.items() if k[0] in args.only}
        tested = {k: v for k, v in tested.items() if k[0] in args.only}
    if args.pe_only:
        ref = {k: v for k, v in ref.items() if k[2] == 1}
        tested = {k: v for k, v in tested.items() if k[2] == 1}
    if not ref:
        raise ValueError("No reference conditions selected")
    if args.output.suffix.lower() != ".csv" or args.output.resolve() in (
            args.reference.resolve(), args.candidate.resolve()):
        raise ValueError("Choose a separate CSV output file")
    counts = Counter()
    fields = Counter()
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(names+["field", "reference", "candidate"])
        for key in sorted(ref.keys() | tested.keys(), key=str):
            if key not in ref or key not in tested:
                what = "missing" if key in ref else "extra"
                counts[what] += 1
                rows.writerow([*key, what, int(key in ref), int(key in tested)])
                continue
            diffs = []
            for label, x in ref[key].items():
                y = tested[key][label]
                if not equal(x, y, args.atol):
                    diffs.append(label)
                    fields[label] += 1
                    rows.writerow([*key, label, x, y])
            counts["different" if diffs else "matching"] += 1
    print(json.dumps(dict(reference_conditions=ref_n, selected_conditions=len(ref),
                          compared=len(tested), rows=counts, differences_by_field=fields), indent=2))
    return 1 if (counts["different"] or counts["missing"] or counts["extra"]) else 0


def main():
    parser = ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "run", "compare"):
        p = cmds.add_parser(name)
        p.add_argument("--only", type=int, choices=range(1, 21), nargs="+", metavar="ID")
        if name != "compare":
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--hashes", action="store_true", help="Read all input bytes for SHA-256")
        if name == "run":
            p.add_argument("--cuda", action="store_true", help="Use optional CUDA acceleration for long series")
            p.add_argument("--smoke", action="store_true", help="Read a limited source sample per dataset")
            p.add_argument("--resume", action="store_true", help="Reuse compatible dataset checkpoints")
        if name in ("run", "compare"):
            p.add_argument("--pe-only", action="store_true", help="Restrict to permutation entropy")
        if name == "compare":
            p.add_argument("candidate", type=Path)
            p.add_argument("--reference", type=Path, default=ROOT/"tensor_records.json")
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--atol", type=float, default=1e-8)
    args = parser.parse_args()
    return {"check": check, "run": run, "compare": compare}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())
