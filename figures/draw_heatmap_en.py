"""Render the three-sheet eligibility map from tensor_records.json."""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
METHODS = ("PE", "DE", "SampEn", "FuzzyEn", "MSE", "RCMDE")
CORE = ("ECG", "PPG", "EDA", "RESP")
LABELS = {"ECG": "ECG electrodes", "PPG": "Optical pulse sensor", "EDA": "EDA electrodes",
          "RESP": "Respiratory sensor", "HR": "Heart rate", "NOISE": "Noise control"}
INK, MUTED = "#183743", "#385464"
GREY, LILAC, AMBER = "#ECEEF0", "#E4DBEF", "#F7D397"
RAMP = ("#E8F3EE", "#BDDDD3", "#75B9AC", "#398883", "#18546A")


def rgb(hexcode):
    return tuple(int(hexcode[i:i+2], 16) for i in (1, 3, 5))


def face(value):
    if value == 0:
        return AMBER
    if not 0 < value <= 1:
        raise ValueError("Eligibility fraction outside [0,1]")
    pos = value*4
    idx = min(3, int(pos))
    a, b = map(rgb, RAMP[idx:idx+2])
    channels = [round(x+(y-x)*(pos-idx)) for x, y in zip(a, b)]
    return "#" + "".join(f"{v:02x}" for v in channels)


def text_color(bg):
    def linear(a):
        c = a/255
        return c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4
    def luminance(color):
        return sum(q*linear(c) for q, c in zip((.2126, .7152, .0722), rgb(color)))
    level = luminance(bg)
    return "#FFFFFF" if 1.05/(level+.05) > (level+.05)/(luminance(INK)+.05) else INK


def label(fraction):
    percent = fraction*100
    if percent in (0, 100):
        return str(int(percent))
    if percent < .1:
        return "<0.1"
    if percent > 99.9:
        return ">99.9"
    return f"{percent:.1f}".rstrip("0").rstrip(".")


def encode(values):
    if not values:
        return [("—", GREY)]
    known = [p for p in values if p is not None]
    result = []
    if known:
        fractions = sorted({min(known), max(known)})
        result.extend((label(p), face(p)) for p in fractions)
    if len(known) != len(values):
        result.append(("?", LILAC))
    return result


def read_tensor(path):
    tensor = json.loads(path.read_bytes())
    axes = tensor["axes"]
    if tuple(m["id"] for m in axes["methods"]) != METHODS:
        raise ValueError("Unexpected estimator order")
    datasets = {r["id"]: {"n": r["i"], "name": r["name"]} for r in axes["datasets"]}
    ids = {r["i"]: r["id"] for r in axes["datasets"]}
    ideas = {r["j"]: r["idea_id"] for r in axes["sensors"]}
    cells, details = defaultdict(list), defaultdict(set)
    for values in tensor["records"]:
        row = dict(zip(tensor["fields"], values, strict=True))
        ds, idea = ids[row["i"]], ideas[row["j"]]
        if idea not in LABELS:
            raise ValueError(f"Unknown sensor: {idea}")
        cells[ds, idea, METHODS[row["k"]-1]].append(row["eligible_source_fraction_mean"])
        details[ds].add(idea)
    if len(ids) != 21 or sum(map(len, cells.values())) != tensor["counts"]["records"]:
        raise ValueError("Incomplete tensor")
    return {"datasets": datasets}, cells, details


def overview(path, data, cells, details, *, sensors=LABELS, heading="Dataset / sensor",
             value_title="Eligible windows, %"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    datasets = sorted(data["datasets"], key=lambda d: data["datasets"][d]["n"])
    groups = [datasets[i:i+7] for i in range(0, len(datasets), 7)]
    meta = {"Title": value_title, "CreationDate": None}
    with PdfPages(path, metadata=meta) as pdf:
        for batch in groups:
            fig = plt.figure(figsize=(6.45, 7.90))
            ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 6.45), ylim=(7.90, 0))
            ax.set_axis_off()
            def tx(x, y, string, size, *, bold=False, color=INK, align="left"):
                ax.text(x, y, string, fontsize=size, color=color,
                        weight="bold" if bold else "normal", ha=align, va="center")
            def rect(x, y, width, height, color):
                ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="none"))
            def rule(y):
                ax.plot([.015, 6.43], [y, y], lw=.62, color="#98ADB6", solid_capstyle="butt")
            tx(.015, .145, value_title, 8.1, bold=True)
            for j, (symbol, color) in enumerate(zip(("0+", "25", "50", "75", "100"), RAMP)):
                x = 1.89 + j * .558
                rect(x, .035, .55, .22, color)
                tx(x+.275, .146, symbol, 8, color=text_color(color), align="center")
            for j, (symbol, color) in enumerate([("0", AMBER), ("—", GREY), ("?", LILAC)]):
                x = 4.942 + j * .502
                rect(x, .035, .481, .22, color)
                tx(x+.2405, .146, symbol, 8, bold=True, align="center")
            x0, cw = 1.82, .771
            tx(.015, .461, heading, 8.25, bold=True)
            for j, method in enumerate(METHODS):
                tx(x0+(j+.5)*cw, .461, method, 8.55, bold=True, align="center")
            rule(.595)
            y = .615
            rows = {ds: list(CORE) + [p for p in ("HR", "NOISE") if p in details.get(ds, set())]
                    for ds in batch}
            dy = (7.83-y-.247*len(batch))/sum(map(len, rows.values()))
            for ds in batch:
                d = data["datasets"][ds]
                name = "WildPPG" if d["n"] == 16 else d["name"]
                tx(.015, y+.127, f"{d['n']:02d}  {name}", 9.1, bold=True)
                y += .232
                for idea in rows[ds]:
                    tx(.04, y+dy/2, sensors[idea], 7.65, color=MUTED)
                    for j, method in enumerate(METHODS):
                        parts = encode(cells.get((ds, idea, method), []))
                        width = (cw-.017)/len(parts)
                        for position, (string, color) in enumerate(parts):
                            left = x0+j*cw+position*width
                            rect(left+.0035, y+.0075, width-.007, dy-.015, color)
                            size = (8.0, 7.0, 5.6)[len(parts)-1]
                            tx(left+width/2, y+dy/2, string, size,
                               color=text_color(color), bold=string in ("0", "?"), align="center")
                    y += dy
                y += .015
            if abs(y-7.83) > 1e-5:
                raise ValueError("Unexpected layout height")
            rule(7.843)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    overview(HERE/"tensor_heatmap_en.pdf", *read_tensor(HERE.parent/"tensor_records.json"))
