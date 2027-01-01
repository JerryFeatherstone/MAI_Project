"""Draw both archived comparisons for the standalone report from aggregate fold data."""
from pathlib import Path
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd


def plot_history(out=Path("results/final")):
    out.mkdir(exist_ok=True,parents=True)
    ink,teal,blue,orange="#143447","#008878","#3E74AB","#BA5D24"
    plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":"white",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#C1CED5","axes.titleweight":"bold","axes.titlepad":10,
                         "text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink})
    train=pd.read_csv("results/learning_curves.csv")
    fig,axes=plt.subplots(1,4,figsize=(12.3,3.25),layout="constrained",sharey=True)
    for i,(ax,name) in enumerate(zip(axes,["2D CNN","2.5D Fusion","3D CNN","3D Fusion"])):
        h=train[train.Model==name]
        m=h.groupby("Epoch")[["Train","Validation"]].median()
        ax.axvline(14,color=orange,lw=1.25,ls=":",label="Epoch 14")
        for _,t in h.groupby("Fold"):
            ax.plot(t.Epoch,t.Validation,color=teal,alpha=.18,lw=1)
        ax.plot(m.index,m.Train,color=ink,ls="--",lw=1.4,label="Train")
        ax.plot(m.index,m.Validation,color=teal,lw=2,label="Monitor")
        ax.set(title=name,xlabel="Epoch",xlim=(0,h.Epoch.max()+1))
        ax.grid(axis="y",alpha=.14)
        if not i:
            ax.set_ylabel("Weighted BCE")
            ax.legend(frameon=False,fontsize=8)
    fig.savefig(out/"historical_loss.png",dpi=155)
    plt.close(fig)
    records=pd.read_csv("results/film_placement/paired_folds.csv")
    fig,axes=plt.subplots(1,2,figsize=(11.8,3.05),layout="constrained")
    for ax,tag,title in zip(axes,["G − E","G − L"],["Global minus dual early","Global minus local early"]):
        d=records.loc[records.Group==tag].pivot(index="Fold",columns="Seed",values="Delta AUC")
        ax.axhline(0,lw=.9,color=ink)
        for offset,seed,color in zip([-.21,0,.21],d.columns,[blue,teal,orange]):
            ax.bar(d.index+offset,d[seed],width=.18,color=color,label=str(seed))
        ax.scatter(d.index,d.mean(axis=1),s=255,marker="_",lw=2.8,color=ink,label="Mean",zorder=3)
        ax.set(title=title,xticks=np.arange(1,6),xlabel="Outer fold",ylim=(-.085,.14))
        ax.grid(axis="y",alpha=.13)
    axes[0].set_ylabel("Change in validation AUC")
    axes[0].legend(frameon=False,ncol=2,fontsize=8,loc="upper left")
    fig.savefig(out/"historical_placement.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plot_history()
