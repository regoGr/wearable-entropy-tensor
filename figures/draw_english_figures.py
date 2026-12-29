"""Draw the tensor schematic, PE contrasts and paired comparisons from aggregate data."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

FIGURES = Path(__file__).resolve().parent
ROOT = FIGURES.parent
PAIRED = ROOT / "paired_check"
INK = "#193548"
MUTED = "#486273"
TEAL = "#007772"
BLUE = "#265790"
RUST = "#9E4926"
DATASETS = ("Nurse Stress", "UNIVERSE", "Wearable Exam Stress", "GalaxyPPG")
PULSE_OUTPUTS = (
    ("PPG waveform", "PPG waveform", TEAL, "o"),
    ("Investigator-derived pulse intervals", "Peak-derived intervals", BLUE, "s"),
    ("Device-reported interbeat intervals", "Device intervals", RUST, "^"),
)
EDA_OUTPUTS = {
    "Raw electrodermal activity": "Raw EDA",
    "Task-local tonic component": "Tonic component",
    "Task-local residual": "Residual",
}


def save(fig, path, title):
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def tensor_axes(path=FIGURES/"tensor_axes_en.pdf", labels=("Dataset", "Sensor and series", "Entropy estimator"),
                title="Three axes of the entropy tensor"):
    tensor = json.loads((ROOT / "tensor_records.json").read_bytes())
    sizes = [len(tensor["axes"][name]) for name in ("datasets", "sensors", "methods")]
    if sizes != [21,114,6]:
        raise ValueError("Unexpected tensor shape")
    fig = plt.figure(figsize=(7, 1.97))
    ax = fig.add_axes([0,0,1,1], xlim=(0,7), ylim=(0,1.97))
    ax.set_axis_off()
    widths = (2.16, 2.31, 2.16)
    left = .035
    centers = []
    for caption, idx, size, width, color in zip(labels, "ijk", sizes, widths, (TEAL,BLUE,RUST), strict=True):
        x = left+width/2
        centers.append(x)
        ax.add_patch(Rectangle((left,1.115), width,.80, facecolor="#f5f8f9", edgecolor="#b4c7ce",lw=.75))
        ax.plot([left,left+width],[1.91,1.91],lw=2.25,color=color,solid_capstyle="butt")
        ax.text(x,1.657,caption,ha="center",va="center",color=INK,weight="bold",fontsize=10.75)
        ax.text(x,1.315,rf"${idx}=1,\ldots,{size}$",ha="center",va="center",color=color,fontsize=11.2)
        left+=width+.15
    ax.add_patch(Rectangle((2.40,.045),2.20,.524,facecolor="#e8f2f1",edgecolor="#81a8a2",lw=.85))
    ax.text(3.5,.307,r"$T_{ijk}$",ha="center",va="center",color=INK,fontsize=15)
    for x, end, color in zip(centers,(2.65,3.50,4.35),(TEAL,BLUE,RUST),strict=True):
        ax.annotate("",xy=(end,.565),xytext=(x,1.115),
                    arrowprops=dict(arrowstyle="-|>",color=color,shrinkA=.6,shrinkB=.6,lw=1.2))
    save(fig, path, title)


def read_rows(filename, keys):
    with (PAIRED / "figure_data" / filename).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {tuple(row[k] for k in keys): row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate entries in {filename}")
    return indexed


def nurse_estimates():
    tensor = json.loads((ROOT / "tensor_records.json").read_bytes())
    channels = {58: "E4_BVP_wave_25Hz", 57: "E4_BVP_interval", 61: "E4_vendor_IBI_interval"}
    names = {s["j"]: s["representation"] for s in tensor["axes"]["sensors"]}
    if any(names[j] != name for j, name in channels.items()):
        raise ValueError("Unexpected representation in the Nurse Stress slice")
    matched = {}
    for values in tensor["records"]:
        i, j, k = values[:3]
        if i != 18 or j not in channels or k != 1:
            continue
        row = dict(zip(tensor["fields"], values, strict=True))
        if (row["duration"], row["variant"], row["scale"]) != (60, "baseline", 1):
            continue
        if j in matched or row["eligible_fraction_sources"] != 15:
            raise ValueError(f"Unexpected source count or duplicate row for channel {j}")
        matched[j] = tuple(100 * row[f] for f in
                           ("eligible_source_fraction_mean", "eligible_ci_low", "eligible_ci_high"))
    return [matched[j] for j in channels]


def format_tick(x, _):
    return f"{x:g}".replace("-", "−")


def style_axis(ax, label, xlim, ticks):
    ax.set(xlabel=label, xlim=xlim, xticks=ticks)
    ax.tick_params(axis="both", length=0, labelcolor=INK, pad=4.5)
    ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
    ax.grid(axis="x", color="#DCE5EB", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    if xlim[0] < 0 < xlim[1] and xlim[0] == -xlim[1]:
        ax.axvline(0, color="#66808F", lw=0.95, zorder=1)


def reported_contrasts(eda):
    reported = [(round(float(r["mean_stress_minus_baseline"]), 3),
                   float(r["reported_ci_low"]), float(r["reported_ci_high"])) for r in eda]
    fig = plt.figure(figsize=(6.55, 3.75))
    panels = (
        ("A   Nurse Stress", "Eligible windows (%)", 0.665,
         [o[1] for o in PULSE_OUTPUTS], nurse_estimates(), TEAL, (-3, 103), [0, 25, 50, 75, 100], 2),
        ("B   WESAD", "Normalized PE difference",
         0.17, list(EDA_OUTPUTS.values()), reported, BLUE, (-0.133, 0.133),
         [-0.10, -0.05, 0, 0.05, 0.10], 3),
    )
    for heading, label, bottom, series, values, color, limits, ticks, digits in panels:
        fig.text(0.013, bottom + 0.269, heading, weight="bold", size=10.4)
        ax = fig.add_axes([0.245, bottom, 0.435, 0.235])
        style_axis(ax, label, limits, ticks)
        ax.set_xlabel(label, fontsize=8.4)
        ax.set(ylim=(-0.55, 2.55), yticks=(2, 1, 0), yticklabels=series)
        ax.tick_params(labelsize=8.6)
        ax.text(1.05, 1.095, "Estimate [95% CI]", transform=ax.transAxes, size=8.4,
                color=MUTED, va="center")
        for y, (mean, lo, hi) in zip((2, 1, 0), values, strict=True):
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="o", color=color,
                        markersize=5, capsize=3.2, lw=1.45)
            number = f"{mean:.{digits}f}  [{lo:.{digits}f}, {hi:.{digits}f}]"
            ax.text(1.05, y, number.replace("-", "−"), transform=ax.get_yaxis_transform(),
                    va="center", size=8.45)
    save(fig, FIGURES / "pe_contrasts_en.pdf", "Estimates in Nurse Stress and WESAD")


def optical_coverage(rows):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    fig.subplots_adjust(left=0.259, right=0.974, top=0.82, bottom=0.185)
    style_axis(ax, "Eligible windows (%)", (-2.4, 103.2), [0, 25, 50, 75, 100])
    ax.set(ylim=(-0.48, 3.48), yticks=range(4), yticklabels=list(reversed(DATASETS)))
    for i, name in enumerate(DATASETS):
        y = 3 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.47, y + 0.47, color="#F3F7F9", zorder=0)
        for j, (output, label, color, marker) in enumerate(PULSE_OUTPUTS):
            row = rows[name, output]
            mean, lo, hi = (100 * float(row[k]) for k in ("source_mean_fraction", "ci_low", "ci_high"))
            level = y + (1 - j) * 0.232
            ax.hlines(level, lo, hi, color=color, lw=1.2)
            ax.plot(mean, level, marker=marker, ms=5, color=color, linestyle="none",
                    label=label if i == 0 else "_nolegend_")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.985), ncols=3, frameon=False,
               fontsize=9.2, handletextpad=0.25, columnspacing=1.1)
    save(fig, PAIRED / "figures" / "e4_coverage_en.pdf", "Eligibility by optical signal representation")


def replayed_eda(eda):
    fig, ax = plt.subplots(figsize=(6.5, 2.38))
    fig.subplots_adjust(left=0.245, right=0.961, top=0.955, bottom=0.27)
    style_axis(ax, "Mean normalized PE difference",
               (-0.133, 0.133), [-0.12, -0.08, -0.04, 0, 0.04, 0.08, 0.12])
    ax.set(yticks=[2, 1, 0], ylim=(-0.53, 2.53), yticklabels=list(EDA_OUTPUTS.values()))
    for y, row in zip((2, 1, 0), eda, strict=True):
        mean, lo, hi = (float(row[k]) for k in ("mean_stress_minus_baseline", "ci_low", "ci_high"))
        ax.hlines(y, lo, hi, color=BLUE, lw=1.3)
        ax.plot(mean, y, "o", color=BLUE, ms=5.5)
    save(fig, PAIRED / "figures" / "wesad_eda_en.pdf", "Re-estimated WESAD confidence intervals")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.6, "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    coverage = read_rows("e4_raw_60s.csv", ("dataset", "output"))
    if set(coverage) != {(name, output[0]) for name in DATASETS for output in PULSE_OUTPUTS}:
        raise ValueError("Unexpected datasets or optical representations")
    rows = read_rows("wesad_eda_contrasts.csv", ("representation",))
    eda = [rows[key,] for key in EDA_OUTPUTS]
    if len(rows) != len(eda) or any(int(r["n_paired_sources"]) != 15 for r in eda):
        raise ValueError("Expected three WESAD contrasts based on 15 paired participants")
    tensor_axes()
    reported_contrasts(eda)
    optical_coverage(coverage)
    replayed_eda(eda)


if __name__ == "__main__":
    main()
