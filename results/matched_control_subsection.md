### Matched trainable-parameter control

**Methods.** We adapted the original RobustBench Standard WideResNet-28-10 checkpoint (corruptions threat model) to severity-5 defocus blur and the label reversal \(y \mapsto 9-y\). Each arm updated 6,410 parameters. Early-block tuning used 6,410 selected convolution weights, classifier tuning used all 6,410 classifier parameters, and split tuning used 3,205 parameters at each location. We held the sparse masks fixed across seeds. For each repository seed (0, 1, 2), we reused the original 500 training, 500 validation, and 2,000 test images across the three placements. We used Adam with weight decay of 0.0001, batch size 16, frozen BatchNorm statistics, and a budget of 16 epochs per learning rate. Each method searched the same rates (0.001, 0.0001, and 0.00001). We chose the rate and epoch with the highest validation accuracy, kept the first candidate on ties, and then evaluated the selected checkpoint on its held-out test images.

**Results.** Test accuracies below give the mean and sample SD across three seeds, with accuracy differences computed within each seed.

| Placement | Mean test accuracy | Seed SD (pp) | Paired difference vs. classifier (pp) |
|---|---:|---:|---:|
| Early block | 11.93% | 0.77 | -53.83 ± 2.86 |
| Split | 17.35% | 0.26 | -48.42 ± 1.95 |
| Classifier | 65.77% | 2.15 | Reference |

Early block minus classifier gave -56.90, -53.35, -51.25 percentage points for seeds 0, 1, and 2, respectively.
Split minus classifier gave -50.30, -48.55, -46.40 percentage points for seeds 0, 1, and 2, respectively.
The classifier placement scored highest at the fixed budget on all three splits.
The frozen checkpoint with the known output remapping averaged 52.37% on the same held-out splits.

The comparison addresses placement for this combined shift and these fixed masks. The three seed results describe variation across the repository splits.

**Figure caption.** Test accuracy with 6,410 trainable parameters placed in the early block, split across early block and classifier, or placed in the classifier. Colored lines connect results from the same split. Black diamonds and bars show the mean ± sample SD of the three seed scores.
