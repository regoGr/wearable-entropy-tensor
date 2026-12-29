"""Generate the waveform comparison figure and LaTeX rows from aggregate data."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
ORDER = ["PE", "DE", "SampEn", "FuzzyEn", "MSE", "RCMDE"]
INK, TEAL, RUST = "#19384A", "#006F70", "#A94422"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":9,
                     "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK})


def draw(source):
    fig,axes = plt.subplots(1, 3, figsize=(7.3,3.34),sharey=True)
    fig.subplots_adjust(left=.109,right=.985,top=.782,bottom=.216,wspace=.16)
    for ax,t in zip(axes,[30,60,120],strict=True):
        for n,method in enumerate(ORDER):
            y = 5-n
            frame = source[(source.duration==t)&(source.method==method)].sort_values("i")
            if n%2==0:
                ax.axhspan(y-.49,y+.49,color="#F2F6F7",zorder=-1)
            for jitter, value in enumerate(frame.difference_pp):
                ax.scatter(value, y+(jitter-4)*.061, s=10, facecolor=TEAL, alpha=.61, linewidth=0)
            ax.scatter(frame.difference_pp.mean(),y,s=37,marker="D",color=RUST,
                       edgecolor="white",linewidth=.65,zorder=5,clip_on=False)
        ax.set(xlim=(-3,103),ylim=(-.5,5.5),xticks=[0,25,50,75,100],yticks=range(6),
               yticklabels=ORDER[::-1])
        ax.set_title(str(t)+" s",fontweight="bold",fontsize=9.5,color=INK)
        ax.tick_params(length=0,pad=3,labelsize=8.1)
        ax.grid(axis="x",lw=.55,color="#BBCBCD",alpha=.75)
        ax.set_axisbelow(True)
        for edge in ax.spines.values():
            edge.set_visible(False)
    labels = ["Dataset","Mean"]
    fig.legend([Line2D([],[],marker=marker,markersize=size,color=color,linestyle="None")
                for marker,size,color in [("o",5,TEAL),("D",5.4,RUST)]],labels,ncol=2,loc="upper center",
               frameon=False,handletextpad=.3,columnspacing=1.9)
    fig.text(.54,.046, "Difference in eligibility fractions, percentage points",ha="center",fontsize=9.1)
    fig.savefig(BASE/"gap_en.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def make_tables(summary, wrist):
    def num(x,digits=2):
        if pd.isna(x):
            return r"\textemdash"
        val = f"{x:.{digits}f}"
        return val
    def write(name,rows):
        text = "\\newcommand{\\"+name+"}{%\n"
        text += "\n".join(" & ".join(r)+r"\\" for r in rows)
        (BASE/f"{name}_en.tex").write_text(text+"\n}\n",encoding="utf-8")
    rows=[]
    for m in ORDER:
        d = summary.loc[m]
        ref = d.loc[60]
        span = num(ref.loo_min_pp)+"--"+num(ref.loo_max_pp)
        rows.append([m,num(ref.wave_percent),*[num(d.loc[t,"interval_percent"]) for t in (30,60,120)],
                     num(ref.difference_pp),span])
    write("MatchedRows",rows)
    labels = {
        "main":"Primary analysis, 60 s",
        "30s":"30 s windows", "120s":"120 s windows",
        "reference_all":"No RR duration filter",
        "lower025":"Lower bound of 0.25 s",
        "omit_ties":"Tied triples excluded",
        "coverage60":"Coverage of at least 60\\%",
        "coverage90":"Coverage of at least 90\\%",
        "prominence60":"Peak prominence threshold doubled",
        "inverted":"Reversed polarity",
        "nominal":"Nominal sampling clock",
        "moving":"Two moving averages",
        "moving_sep":"With minimum peak spacing"}
    if set(labels)!=set(wrist.index):
        raise ValueError("Unexpected sensitivity scenarios")
    rows=[]
    for name,label in labels.items():
        r=wrist.loc[name]
        rows.append([label,str(int(r.n_contributors)),
                     f"{int(r.n_joint)}/{int(r.n_all)}",num(r.absolute,4),num(r.naive,4),num(r.excess,4)])
    write("WristRows",rows)


if __name__ == "__main__":
    draw(pd.read_csv(RESULTS / "matched_datasets.csv"))
    make_tables(pd.read_csv(RESULTS / "matched_summary.csv").set_index(["method", "duration"]),
                pd.read_csv(RESULTS / "wrist_summary.csv").set_index("scenario"))
