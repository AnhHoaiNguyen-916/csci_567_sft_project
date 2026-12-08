import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/mean_test_acc_vs_retraining_size.csv")

print(df[["method", "trainable_params"]].drop_duplicates().to_string(index=False)) # Testing purpose

test_acc_stats = (
    df.groupby(["method", "n_train"])["test_acc"]
    .agg(["mean", "std"])  # Compute the mean & standard deviation of `test_acc`
    .reset_index()         # Flatten the grouped index back into columns
)

# Replace `NaN` values in the `std` column with `0.0`
test_acc_stats["std"] = test_acc_stats["std"].fillna(0.0)

# Create a Matplotlib figure
figure = plt.figure(figsize=(8, 6))

for method_name in test_acc_stats["method"].unique():
    # Filter to this particular looped method, then sort by `n_train` with ascending order
    df_each_method = test_acc_stats[test_acc_stats["method"] == method_name].sort_values(by="n_train")

    # Plot mean test accuracy with std error bars: 
    plt.errorbar(
        x=df_each_method["n_train"],
        y=df_each_method["mean"],
        yerr=df_each_method["std"],
        marker='o',
        capsize=5,
        label=method_name,
    )

plt.xlabel("Retraining Set Size (N)")
plt.ylabel("Test Accuracy")
plt.title("CIFAR-10-C + CIFAR-FLIP: SFT vs. FFT")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.4) # easier to track the data points

plt.savefig("results/laptop_M4_GPU_lr_1e-3_results.pdf", dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved plot to results/laptop_M4_GPU_lr_1e-3_results.pdf")