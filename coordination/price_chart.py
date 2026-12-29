"""Render the two frozen cost diagnostics from counts."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter

root=Path(__file__).resolve().parents[1]
a=root/"results/pilot/challenge_audit"
grid=json.loads((a/"phase_grid.json").read_bytes())["studies"]["9/10"]["cells"]
with (a/"service_by_setting.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==76 and len(grid)==7
plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8.2,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
                     "axes.edgecolor":"#5e6871","xtick.major.width":.5,"ytick.major.width":.5,
                     "xtick.minor.visible":False,"ytick.minor.visible":False})
fig,(l,r)=plt.subplots(1,2,figsize=(7.03,2.40),gridspec_kw={"width_ratios":[1,1.09]})
fig.subplots_adjust(.086,.204,.985,.88,.30)
navy,teal,orange,gray="#20456B","#00796D","#AD4710","#555969"
for ax in (l,r):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E0E4E8",lw=.55)
    ax.tick_params(length=2.4,pad=3,labelsize=7.5)
l.set_title("Unit join at the boundary",loc="left",fontsize=9,weight="bold")
for arm,color,mark,name in [('literal',gray,'s','All or census'),('credit',orange,'^','Correct once'),('carry',teal,'o','Keep correcting')]:
    l.loglog([d['n'] for d in grid],[d["fixed"][arm] for d in grid],color=color,marker=mark,
             label=name,ms=4.1,lw=1.3,ls="--" if arm=="credit" else "-",mfc='white' if arm=="literal" else color)
l.loglog([d["n"] for d in grid],[d["best"]["credit"]["cost"] for d in grid],color=navy,
         label="Correct once, grid",lw=1.1,marker='d',ms=3.5,ls=':')
l.set_xlabel("Keys",labelpad=1)
l.set_ylabel("Expected probes",labelpad=1)
l.set_xticks([1e3,1e5,1e7,1e8])
l.set_yticks([1e3,1e5,1e7,1e8])
l.minorticks_off()
l.legend(loc="upper left",bbox_to_anchor=(0,1.01),fontsize=7,frameon=False,
         handlelength=1.7,borderpad=.15,handletextpad=.45,labelspacing=.24)
r.set_title("Observed prices on weighted joins",loc="left",fontsize=9,weight="bold")
r.axvspan(0,1,color="#E1F1EB",lw=0)
r.axvline(0,color=teal,ls='--',lw=.65)
r.axhline(1,color=gray,lw=.65)
for group,color,mark,label in [('prior',navy,'o','Earlier (68)'),('decoder',orange,'x','Decoder (4)'),('moma',teal,'^','MoMA (4)')]:
    points=[((float(x["positive_fraction"])-float(x["boundary"]))*int(x["keys"])**(1/3),float(x["carry_ratio_to_commit"])) for x in rows if x['group']==group]
    r.scatter(*zip(*points),s=16 if group=='prior' else 31,marker=mark,color=color,linewidths=1,alpha=.8,label=label)
r.set_xscale('symlog',linthresh=1,linscale=.85,base=10)
r.set_xticks([-20,-5,-1,0,1,4],['−20','−5','−1','0','1','4'])
r.set_ylim(-.035,1.12)
r.set_xlabel(r"Scaled prevalence gap  $(\theta-\gamma)n^{1/3}$",labelpad=2)
r.set_ylabel("Carry / Commit",labelpad=1)
r.legend(loc='lower left',fontsize=7.1,frameon=False,borderpad=.4,handlelength=1.1,handletextpad=.45)
r.minorticks_off()
fig.savefig(root/'paper'/'prices.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(root/'coordination'/'price_preview.png',dpi=156)

