"""Make a one-column vector figure directly from the locked primary outcomes."""
from pathlib import Path
from collections import Counter
import gzip
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = json.loads(gzip.decompress((ROOT/"results/pilot/conditional/nli_other_kitchen_100.json.gz").read_bytes()))
    raw = json.loads((ROOT/"results/pilot/retail/nli_other_kitchen.json").read_bytes())
    pop = raw["positives"]
    masses = Counter((n,2*tp/(pop+ret)) for seed,n,h,l,tp,ret,bad in rows)
    n = sum(r[1]<=256 for r in rows)
    bad = sum(r[-1] for r in rows if r[1]<=256)
    missed = sum(r[-1] for r in rows)-bad
    assert len(rows)==4096 and (n,bad,missed)==(697,69,15)
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                         "axes.linewidth":.55,"text.color":"#182e3f","axes.labelcolor":"#182e3f",
                         "axes.edgecolor":"#596b79","xtick.color":"#334959","ytick.color":"#334959"})
    fig = plt.figure(figsize=(3.38,1.89))
    ax = fig.add_axes([.155,.237,.822,.600])
    ax.set(xlim=(32,480),ylim=(.906,.999),xticks=[64,128,192,256,320,384,448],
           yticks=[.91,.93,.95,.97,.99])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.axvspan(32,256,color="#e6f2f3")
    ax.axvspan(256,480,color="#f2f3f5")
    ax.axvline(256,color="#19344a",lw=.8)
    ax.axhline(.95,color="#a64212",ls=(0,(3,2)),lw=.8)
    for fail in (False,True):
        dots = [(x,y,c) for (x,y),c in masses.items() if (y<.95)==fail]
        xs,ys,counts = zip(*dots)
        ax.scatter(xs,ys,s=[3+v*.23 for v in counts],color="#c34917" if fail else "#106377",
                   marker="^" if fail else "o",alpha=.86 if fail else .64,linewidths=0)
    for x,title,note in ((144,"Serve","69 misses / 697"),(368,"Recompute","15 misses / 3,399")):
        ax.text(x,1.014,title,ha="center",weight="bold",color="#11354b",fontsize=8.6)
        ax.text(x,1.003,note,ha="center",fontsize=7.7)
    ax.set_xlabel("Distinct reference keys queried",labelpad=2)
    ax.set_ylabel(r"Candidate $F_1$",labelpad=1)
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(length=2,pad=2,labelsize=7.6)
    ax.text(471,.946,"Target 0.95",va="top",ha="right",fontsize=7.5,color="#963914")
    fig.savefig(ROOT/"paper/conditional.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(ROOT/"paper/check-conditional.png",dpi=215)
    plt.close(fig)


if __name__=="__main__":
    main()
