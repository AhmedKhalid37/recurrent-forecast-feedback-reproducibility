"""Plot the study summaries from cached CSVs.

OpenAI Codex adapted the original plotting routines to support vector figures.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("RNN", "LSTM", "GRU", "ESN", "N-HiTS", "PatchTST")
TASKS = {"mg": "Mackey–Glass", "electricity": "Electricity"}


def save(fig, out, name, extension):
    metadata = {"CreationDate": None, "ModDate": None} if extension == ".pdf" else None
    fig.savefig(out / (name + extension), dpi=180, metadata=metadata)


def lead_error_figure(out, curves, extension):
    styles = {
        "RNN": ("#0072B2", "-"), "LSTM": ("#D55E00", "-"), "GRU": ("#009E73", "-"),
        "ESN": ("#CC79A7", "-"), "N-HiTS": ("#E69F00", "--"), "PatchTST": ("#56B4E9", "--"),
        "Persistence": ("#7F7F7F", ":"), "Training mean": ("#8C564B", ":"),
        "Daily seasonal naive": ("#000000", "-."),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    test = curves[curves.split.eq("test")]
    for ax, (dataset, title) in zip(axes, (("electricity", "Electricity"), ("mg", "Mackey–Glass"))):
        for model, group in test[test.dataset.eq(dataset)].groupby("architecture"):
            mean_by_lead = group.groupby("lead").nrmse.mean()
            color, linestyle = styles[model]
            ax.plot(mean_by_lead.index, mean_by_lead.values, color=color, linestyle=linestyle,
                    marker="o", markersize=2, label=model)
        ax.set(title=title, xlabel="Forecast lead", ylabel="Test NRMSE")
    handles = {line.get_label(): line for ax in axes for line in ax.lines}
    ordered = [handles[model] for model in styles if model in handles]
    fig.legend(handles=ordered, loc="outside upper center", ncols=5, frameon=False)
    save(fig, out, "lead_errors", extension)
    plt.close(fig)


def figures(out, main, curves, pairs, extension=".pdf"):
    if not main.empty and main.architecture.isin(MODELS[:3]).any():
        sub=main[main.architecture.isin(MODELS[:3])]
        fig, axes=plt.subplots(1,2,figsize=(9,3.4),layout="constrained")
        for ax,(task,group) in zip(axes,sub.groupby("dataset")):
            for model,b in group.groupby("architecture"):
                means=b.groupby(["seed","forcing"]).test_rmse_rollout_norm.mean().unstack().reindex(columns=["always","scheduled","never"])
                ax.errorbar(["Observed", "Scheduled", "Self-fed"],means.mean(),yerr=means.std(ddof=1) if len(means)>1 else None,marker="o",capsize=3,label=model)
            ax.set(title=TASKS[task],ylabel="Test NRMSE")
            ax.legend(frameon=False)
        save(fig, out, "feedback", extension)
        plt.close(fig)
        sub=main[main.architecture.eq("ESN")]
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.2),layout="constrained")
        for ax,(task,g) in zip(axes,sub.groupby("dataset")):
            for i,(seed,b) in enumerate(g.groupby("seed")):
                ax.plot(b.esn_size+i*10,b.test_rmse_rollout_norm,"o",label=str(seed),alpha=.8)
            ax.set(title=TASKS[task],ylabel="Test NRMSE (log)",xlabel="Reservoir units",yscale="log",xticks=sorted(g.esn_size.unique()))
        h,l=axes[-1].get_legend_handles_labels()
        fig.legend(h,l,loc="outside upper center",ncols=len(l),frameon=False)
        save(fig, out, "esn", extension)
        plt.close(fig)
    lead_error_figure(out, curves, extension)
    if len(pairs) and "t_low" in pairs:
        fig,axes=plt.subplots(1,2,figsize=(9.4,3),layout="constrained")
        for ax,(task,g) in zip(axes,pairs.groupby("dataset")):
            ax.axvline(0,c=".3",lw=.7)
            ax.errorbar(g["mean"],g.architecture,xerr=g["mean"]-g["t_low"],fmt="o",capsize=3)
            ax.set(title=f"{TASKS[task]} vs {g.reference.iloc[0]}",xlabel="Paired test NRMSE difference")
        save(fig, out, "paired", extension)
        plt.close(fig)
