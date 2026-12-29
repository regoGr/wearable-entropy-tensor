"""Shared integrity checks, tabular output and order-three permutation entropy."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PE_LOG = np.log(6)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(out, name, rows):
    require(bool(rows), f"No rows for {name}")
    with (out / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pe3(values,links=None):
    """Return normalized permutation entropy and the number of contiguous valid triples."""
    finite=np.isfinite(values)
    keep=finite[:-2]&finite[1:-1]&finite[2:]
    if links is not None:
        keep &= links[:-1]&links[1:]
    a,b,c=values[:-2][keep],values[1:-1][keep],values[2:][keep]
    n=len(a)
    if not n:
        return None,0
    # The three pair comparisons encode every order of three. Original
    # position breaks ties, so the earliest equal element ranks first.
    code=(a>b).astype(np.uint8)+2*(b>c)+4*(a>c)
    counts=np.bincount(code)
    f=counts[counts>0]/n
    return max(0.0,float(-sum(f*np.log(f))/PE_LOG)),n


def source_archive(directory, name):
    """Match a complete release by byte length and SHA-256, regardless of local filename."""
    info = json.loads((ROOT / "supplement" / "source_archives.json").read_text(encoding="utf-8"))[name]
    preferred = directory / name
    candidates = [preferred] if preferred.is_file() else []
    candidates += sorted(p for p in directory.iterdir() if p.is_file() and p != preferred
                         and p.suffix.lower() == ".zip" and p.stat().st_size == info["bytes"])
    for path in candidates:
        if path.stat().st_size == info["bytes"] and sha(path) == info["sha256"]:
            return path, info["sha256"]
    raise ValueError(f"Missing or modified {name}. See {info['source']}")
