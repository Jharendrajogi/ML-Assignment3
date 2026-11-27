# CIFAR-10 Assignment 3

**Jharendra Jogi · m26mac005 · Split seed 26005**

This project uses CIFAR-10 to study four questions. Does an MLP benefit from grouping neighbouring pixels? How does a CNN respond when spatial structure is disturbed? Does better image reconstruction preserve more class information? How well do supervised classifiers and unsupervised clusters use the same learned representation?

[Read the final report](report/main.pdf) · [Browse the experiment results](results/)

## Experimental setup

The digits of `m26mac005` give seed `26005`. A stratified split of the 50,000 official training images gives 45,000 training images and 5,000 validation images. The official test set contains 10,000 images. Validation data determines the selected models. The reported test scores use the official test set.

Q1(b) uses a fixed subset of 4,000 training images. Q4 uses a stratified subset of 5,000 training images for the SVM and clustering experiments. Q3(b) reuses the clean CNN from Q2(a), and Q4 uses the clean encoder selected in Q3(a).

## Q1. Local grouping and memorisation

### Q1(a). Does an MLP benefit from neighbouring pixels?

| Model and input | Parameters | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| Dense MLP, clean images | 101,098 | 42.98% | 43.38% |
| Patch MLP, contiguous pixels | 100,410 | 50.52% | 51.02% |
| Patch MLP, permuted pixels | 100,410 | 47.36% | 47.43% |

The two patch models have the same architecture and parameter count. Keeping neighbouring pixels together improved test accuracy by **3.59 percentage points**. This comparison isolates the effect of grouping more closely than comparing either patch model with the dense MLP, because the dense model also differs in connectivity and weight sharing.

### Q1(b). When does the network start fitting incorrect labels?

A separate MLP with 1,707,274 parameters was trained for 65 epochs. Of the 4,000 training images, 1,000 received fixed incorrect labels. Predictions for those images were scored against both their original and assigned labels.

Clean validation accuracy first exceeded 20% at **epoch 2**. Accuracy against the deliberately incorrect labels first exceeded the same threshold at **epoch 29**. Clean validation accuracy peaked at **38.26% at epoch 28** and ended at **34.38%**. By epoch 65, the network predicted the assigned incorrect label on **53.30%** of flipped images and the original label on **16.50%**. Under the stated threshold, learning that transferred to validation images appeared earlier than substantial fitting of incorrect labels.

## Q2. What spatial structure does a CNN use?

Each model was trained and tested under the same input transformation. Pixel permutation kept each RGB triplet intact. Tile shuffling kept the pixels inside each 4 × 4 tile together while rearranging tile positions.

| Input | MLP test accuracy | CNN test accuracy | CNN errors out of 10,000 | CNN mean confidence on errors |
|---|---:|---:|---:|---:|
| Clean | 43.38% | 55.92% | 4,408 | 44.16% |
| Fixed pixel permutation | 42.10% | 39.87% | 6,013 | 33.92% |
| Shuffled tiles | 43.28% | 46.72% | 5,328 | 38.20% |

- **Q2(a) — Clean comparison.** The CNN had 100,074 parameters and the MLP had 101,098. With a matched training budget, the CNN led by **12.54 percentage points**.
- **Q2(b) — Pixel permutation.** The CNN lost **16.05 points** relative to its clean run, while the MLP lost **1.28 points**. The CNN made 1,605 additional errors even though each image retained its original pixel values.
- **Q2(c) — Tile shuffling.** Preserving neighbourhoods inside tiles recovered **6.85 points** of CNN accuracy relative to full pixel permutation. Accuracy remained below the clean result. The experiment supports a contribution from local neighbourhoods, although it cannot separate the effects of tile boundaries and disrupted global layout.

## Q3. Reconstruction, denoising and class information

### Q3(a) and Q3(c). What changes with bottleneck width?

The clean autoencoder was selected by validation reconstruction mean squared error (MSE). To measure class information, a separate linear classifier was trained on each frozen encoder’s representations.

| Latent width | Parameters | Validation MSE | Test MSE | Frozen-probe test accuracy |
|---:|---:|---:|---:|---:|
| 8 | 80,283 | 0.02354 | 0.02349 | 29.96% |
| 32 | 117,171 | 0.01454 | 0.01452 | 35.64% |
| 128 | 264,723 | 0.01088 | 0.01086 | 42.51% |

**Q3(a).** Width **128** achieved the lowest validation MSE and was selected. Its test reconstruction MSE was **0.01086**.

**Q3(c).** The three widths had the same ranking under reconstruction error and probe accuracy. Width 128 gave the strongest linear readout at **42.51%**. Both measurements varied with width, so this experiment alone cannot establish that reducing reconstruction error causes classification accuracy to improve.

### Q3(b). Does denoising help a frozen classifier?

The same clean CNN classified every view. Gaussian noise with standard deviation 0.2 was added to scaled image values, and the corrupted values were clipped to [0, 1].

| Input to the frozen CNN | Test accuracy | Errors |
|---|---:|---:|
| Original clean image | 55.92% | 4,408 |
| Corrupted image | 27.04% | 7,296 |
| Clean autoencoder reconstruction of corrupted image | 29.48% | 7,052 |
| Denoising autoencoder reconstruction of corrupted image | 30.11% | 6,989 |

The denoising autoencoder improved accuracy by **3.07 percentage points** over the corrupted input. Comparing predictions image by image, it corrected **2,679** previously incorrect decisions and introduced **2,372** new errors. That gives a net gain of **307 correct predictions** across 10,000 images.

## Q4. Classification and clustering on frozen representations

### Q4(a). Which SVM generalises best?

Linear, RBF and cubic polynomial kernels were evaluated over `C = 0.0001, 0.001, 0.01, 0.1, 1`. All used the same standardised features from the selected width-128 encoder.

| Kernel | Best C on the tested grid | Validation accuracy |
|---|---:|---:|
| Linear | 1 | 39.30% |
| RBF | 1 | 43.78% |
| Cubic polynomial | 1 | 34.28% |

Validation selected **RBF with C = 1**. Its official test accuracy was **43.74%**. Since the winning penalty was at the upper edge of the grid, the experiment establishes the best tested setting only.

### Q4(b). Which class pairs were hardest to separate?

Pairs were ranked by adding the two off-diagonal confusion counts. Each pair accounts for 2,000 test images.

| Class pair | First → second | Second → first | Total direct errors | Pairwise swap rate |
|---|---:|---:|---:|---:|
| Cat / dog | 176 | 187 | 363 | 18.15% |
| Automobile / truck | 193 | 154 | 347 | 17.35% |
| Deer / frog | 192 | 130 | 322 | 16.10% |

The report shows near-boundary training support vectors and test images for these pairs. Three of the six selected test examples received an incorrect multiclass prediction. Two were assigned to a class outside the inspected pair, illustrating how a close binary decision can differ from the final multiclass vote.

### Q4(c). Do clusters recover class labels?

Validation silhouette selected **8 clusters** from `k = 8, 10, 15, 20`. On the test set, the selected clustering achieved **ARI 0.052** and **NMI 0.097**, showing weak agreement with the ten class labels.

Bird and dog provide a concrete example. Their cluster-membership distributions overlapped by **88.70%**, but the SVM confused bird and dog directly on only **6.90%** of their combined test images. Similar cluster assignments can coexist with a useful supervised decision boundary.

## Where to find the code and evidence

| Part | Implementation | Result files under `results/` |
|---|---|---|
| Q1 | `q1_mlp.py` | `q1_test.csv`, `memory.csv` |
| Q2 | `q2_cnn_vs_mlp.py` | `q2_test.csv` |
| Q3 | `q3_autoencoders.py` | `representation.csv`, `denoising.csv`, `paired_denoising.json` |
| Q4 | `q4_svm_clustering.py` | `svm_sweep.csv`, `pairs.csv`, `contingency.csv`, `bonus.json` |

`common/` contains shared data and model utilities. `config.json` records experiment settings. `results/split.npz` stores the split and subset indices. `run_all.py` runs the questions in order, and `build_report.py` generates the report from the recorded outputs.

## Reproduce the project on Windows

Open PowerShell in the project root, alongside `run_all.py` and `config.json`.

### 1. Set up Python

```powershell
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r .\requirements.txt
```

In a new PowerShell session, repeat the `$py = ...` line to select the existing environment.

### 2. Verify the seed and run the assignment

```powershell
& $py -c "from common.data import SEED; print(SEED)"
```

The expected value for `m26mac005` is `26005`.

```powershell
& $py .\run_all.py
```

The project reuses the CIFAR-10 archive in `data/` when available. With saved checkpoints in `results/`, it can reuse trained models. For a fresh training run, move the existing `results/` folder to a backup location before starting. Keep the raw dataset so it can be reused.

### 3. Inspect the saved results

```powershell
Import-Csv .\results\q2_test.csv | Format-Table
Get-Content .\results\paired_denoising.json
Get-Content .\results\bonus.json
```

These files give the six Q2 model/input combinations, the paired denoising counts, and the selected Q4 scores.

### 4. Rebuild the PDF

Keep the completed results, checkpoints and CIFAR-10 archive available. The report build requires `pdflatex` on PATH.

```powershell
Get-Command pdflatex
& $py .\build_report.py --repo "https://github.com/Jharendrajogi/ML-Assignment3"
```

After the builder prints `Updated report/main.pdf`, open the PDF:

```powershell
Invoke-Item .\report\main.pdf
```

Rebuilding the report from a completed run does not require retraining.