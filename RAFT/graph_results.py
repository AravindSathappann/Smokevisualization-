import pandas as pd
import matplotlib.pyplot as plt
import os

# Load CSV
csv_path = "higher_alpha_finetuning_results"
df = pd.read_csv(csv_path)

os.makedirs("results", exist_ok=True)

print(df["phase"].unique())
print(df.groupby("phase")["epoch"].count())
print(df.groupby(["fold", "phase"])[["normalized_epe", "nrmse", "std_ratio"]].count())

print(
    df.pivot_table(
        index="epoch",
        columns="phase",
        values="normalized_epe"
    )
)


def plot_kfold_metric(df, metric, title, output_path):
    plt.figure(figsize=(13, 7))

    folds = sorted(df["fold"].unique())

    # Plot each fold
    for fold in folds:
        fold_data = df[df["fold"] == fold]

        # Training
        train = (
            fold_data[fold_data["phase"] == "training"]
            .sort_values("epoch")
        )

        plt.plot(
            train["epoch"],
            train[metric],
            marker="o",
            linestyle="-",
            label=f"Fold {fold} Training"
        )

        # Validation
        val = (
            fold_data[fold_data["phase"] == "validation"]
            .sort_values("epoch")
        )

        plt.plot(
            val["epoch"],
            val[metric],
            marker="o",
            linestyle="--",
            label=f"Fold {fold} Validation"
        )

    # Average validation across folds
    val_avg = (
        df[df["phase"] == "validation"]
        .groupby("epoch")[metric]
        .mean()
    )

    plt.plot(
        val_avg.index,
        val_avg.values,
        color="black",
        linewidth=3,
        marker="s",
        label="Average Validation",
        zorder=10
    )

    # Formatting
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.title(title, fontsize=14)

    plt.xticks(sorted(df["epoch"].unique()))
    plt.grid(True, alpha=0.3)

    plt.legend(
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    plt.tight_layout()

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

# Standard deviation ratio
plot_kfold_metric(
    df,
    metric="normalized_epe",
    title="K-Fold Training and Validation Normalized EPE",
    output_path=f"results/nepe_kfold_{csv_path}.png"
)

# NRMSE
plot_kfold_metric(
    df,
    metric="nrmse",
    title="K-Fold Training and Validation NRMSE",
    output_path=f"results/nrmse_kfold_{csv_path}.png"
)

# Standard deviation ratio
plot_kfold_metric(
    df,
    metric="std_ratio",
    title="K-Fold Training and Validation Standard Deviation Ratio",
    output_path=f"results/std_ratio_kfold_{csv_path}.png"
)