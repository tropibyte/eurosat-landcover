# Deep Learning Systems Analysis Report

**Land Use and Land Cover Classification on EuroSAT Satellite Imagery**

Project 4 — Advanced Neural Architectures, Experimental Comparison, and Interpretation

**Author:** Tarie Nosworthy
**Repository:** https://github.com/tropibyte/eurosat-landcover

> This Markdown file is the counterpart to `Deep_Learning_Systems_Analysis_Report.pdf`
> (also shipped as `module_summary.pdf`). Content is identical; figures are referenced
> from `figures/` rather than embedded.

---

## Report Overview

This project addresses multi-class land use and land cover classification from Sentinel-2
satellite imagery: given a 64×64 RGB image patch, predict which of ten land cover
categories it depicts. The dataset is EuroSAT (Helber et al., 2019), comprising 27,000
labelled patches across ten classes. A convolutional neural network (CNN) was implemented
in PyTorch as the baseline, and a controlled experiment isolated the effect of dropout
regularization by changing that single hyperparameter while holding architecture,
optimizer, data split, weight initialization, and batch ordering fixed. The baseline
reached 90.69% test accuracy and 0.9045 macro-F1; the dropout configuration reached 91.85%
and 0.9164.

## Dataset and Task Description

EuroSAT is a benchmark dataset for land use and land cover classification built from
Sentinel-2 satellite observations (Helber et al., 2019). This project uses the RGB variant:
27,000 georeferenced image patches, each 64×64 pixels in three colour channels, labelled
with one of ten land cover classes. The imagery is real satellite data — not synthetic or
AI-generated — distributed under an MIT licence, with the underlying Sentinel-2
observations released as open data under the European Union's Copernicus programme. The
dataset was not reused from any prior capstone project.

The task supports supervised deep learning well. Twenty-seven thousand labelled samples is
sufficient to train a convolutional model from scratch without transfer learning, and the
fixed 64×64 geometry means no resizing or aspect-ratio normalization is required. The class
counts were verified programmatically at load time rather than assumed:

| Class | Images | Share |
|---|---:|---:|
| AnnualCrop | 3,000 | 11.1% |
| Forest | 3,000 | 11.1% |
| HerbaceousVegetation | 3,000 | 11.1% |
| Residential | 3,000 | 11.1% |
| SeaLake | 3,000 | 11.1% |
| Highway | 2,500 | 9.3% |
| PermanentCrop | 2,500 | 9.3% |
| Industrial | 2,500 | 9.3% |
| River | 2,500 | 9.3% |
| Pasture | 2,000 | 7.4% |
| **Total** | **27,000** | **100.0%** |

The classes are mildly imbalanced, with a 1.50:1 ratio between the largest classes (3,000
images) and the smallest, Pasture (2,000). Two preparation decisions follow directly from
this. First, EuroSAT ships as a single flat class-folder structure with **no train/test
split of its own**, so a split was constructed here: 70/15/15 train/validation/test,
**stratified by class**, under **seed 42**, yielding 18,899 training, 4,051 validation, and
4,050 test images. Stratification preserves the class proportions in every split; a uniform
random split would allow the ratios to drift and make the test score harder to interpret.
The resulting split places 15.0% of every class in the test set, and the indices are
persisted to disk so the exact partition is reproducible. Second, imbalance makes accuracy
alone an insufficient metric, which motivates the reporting of macro-F1 throughout
(Sokolova & Lapalme, 2009).

Images were decoded once into a cached `uint8` tensor and converted to normalized float per
batch. Normalization statistics (per-channel mean and standard deviation) were computed
**on the training split only**, so that no information from the validation or test
partitions leaks into preprocessing.

![One representative patch per class](figures/class_samples.png)

*Figure 1. One representative patch from each of the ten EuroSAT land cover classes.*

## Model Architecture and Design Decisions

The task is image classification, so a convolutional architecture is the appropriate
choice. Convolutional layers exploit two properties of image data that fully connected
layers cannot: local receptive fields, which capture spatially adjacent structure, and
weight sharing, which makes feature detection translation-invariant and drastically reduces
parameter count (LeCun et al., 1998; Goodfellow, Bengio & Courville, 2016). A recurrent or
Transformer architecture would require flattening the patch into a sequence, discarding the
two-dimensional locality that makes the problem tractable at this data scale.

The baseline comprises four convolutional blocks followed by a fully connected classifier
head, totalling 625,034 trainable parameters. Each block applies a 3×3 convolution, batch
normalization, a ReLU activation, and 2×2 max pooling. Channel width doubles across blocks
(16 → 32 → 64 → 128) while spatial resolution halves (64 → 32 → 16 → 8 → 4), the standard
pyramid structure in convolutional classifiers.

### Design rationale

- **3×3 kernels.** Stacking small kernels attains a large effective receptive field with
  fewer parameters than an equivalent single large kernel, while inserting more
  non-linearities (Simonyan & Zisserman, 2015).
- **Batch normalization after each convolution.** Normalizing layer inputs stabilizes and
  accelerates training and tolerates a higher learning rate (Ioffe & Szegedy, 2015).
- **ReLU activations.** Non-saturating for positive inputs, which avoids the
  vanishing-gradient behaviour of sigmoid or tanh in deeper stacks, and is cheap to compute
  (Goodfellow et al., 2016).
- **Max pooling.** Provides local translation invariance and progressively reduces spatial
  dimensions, concentrating computation in the deeper, wider layers.
- **Raw logits as output.** The 10-way linear layer emits unnormalized scores because
  PyTorch's `CrossEntropyLoss` applies log-softmax internally; adding a softmax here would
  apply it twice (PyTorch, 2024).
- **Adam at a 1e-3 learning rate.** Adam adapts per-parameter step sizes from gradient
  moment estimates and is a robust default that avoids extensive manual learning-rate
  tuning (Kingma & Ba, 2015).

One design decision was driven by the compute environment rather than by modelling
considerations. Training ran on a CPU-only build on a four-core mobile processor. An initial
wider design using two convolutions per block was measured at approximately 2,291 seconds
per epoch, which would have made a two-model comparison impractical. The leaner
single-convolution-per-block design measured approximately 43 seconds per epoch — a 53×
reduction that made the controlled experiment feasible at full 64×64 resolution. This is a
genuine constraint on the work and is revisited under Limitations.

## Experimental Comparison

The single variable changed was the dropout probability in the classifier head: **p = 0.0**
in the baseline, **p = 0.5** in the experimental configuration. Every other element of the
setup was held fixed:

| Held constant | Value |
|---|---|
| Architecture, widths, kernels, pooling | identical |
| Trainable parameters | 625,034 |
| Optimizer / learning rate | Adam, 1e-3 |
| Batch size | 128 |
| Epochs | 15 |
| Loss function | CrossEntropyLoss |
| Data split | same indices, seed 42 |
| Weight init and batch order | re-seeded identically before each run |
| Normalization statistics | same train-split mean/std |

The choice of dropout was motivated by the baseline's observed behaviour rather than
selected arbitrarily. The baseline finished training at 96.26% training accuracy against
91.34% validation accuracy — a generalization gap of 0.0493. A widening gap between
training and validation performance is the defining signature of overfitting: the model is
fitting sample-specific detail that does not transfer to unseen data (Goodfellow et al.,
2016). Dropout is the canonical architectural response. By randomly zeroing a fraction of
activations at each training step, it prevents units from co-adapting and approximates
averaging over an exponential ensemble of thinned sub-networks (Srivastava et al., 2014).
The experiment therefore tests a specific hypothesis: that the baseline's gap reflects
excess effective capacity that regularization can convert into generalization, rather than
irreducible difficulty in the task.

## Results and Interpretation

Both models were evaluated on the held-out test split of 4,050 images, used neither for
training nor for model selection.

| Model | Test accuracy | Test macro-F1 | Test loss | Gen. gap |
|---|---:|---:|---:|---:|
| Baseline (p = 0.0) | 90.69% | 0.9045 | 0.2897 | 0.0493 |
| Dropout (p = 0.5) | 91.85% | 0.9164 | 0.2398 | 0.0176 |
| Difference | +1.16 pp | +0.0118 | −0.0499 | −0.0317 |

On the headline metrics, dropout improved macro-F1 by 0.0118 and accuracy by 1.16
percentage points. Accuracy and macro-F1 move together and stay close in absolute terms,
which is the expected outcome for a dataset whose imbalance is only 1.50:1 — severe
imbalance would drive the two metrics apart, and their agreement here indicates the model
is not simply neglecting the smaller classes.

The more informative result is the generalization gap, which fell from 0.0493 to 0.0176, a
reduction of 0.0317. Dropout did what it is designed to do: it suppressed the divergence
between training and validation performance. This is worth separating from the headline
accuracy number, because the two tell different stories. Here the regularization both
closed the gap and improved held-out performance, so the trade-off is unambiguously
favourable.

A concrete behavioural observation from the outputs sharpens the interpretation. For the
stronger configuration (`dropout_0.5`), 330 of 4,050 test images were misclassified
(8.15%), and those errors are not spread evenly across classes. The five largest confusions
were:

| True class | Predicted as | Count |
|---|---|---:|
| Forest | SeaLake | 30 |
| HerbaceousVegetation | PermanentCrop | 29 |
| River | AnnualCrop | 24 |
| Highway | River | 20 |
| PermanentCrop | HerbaceousVegetation | 20 |

The error structure separates into two distinct families, and the split is more informative
than the aggregate score. The single largest confusion — Forest predicted as SeaLake (30
cases) — pairs two classes that are semantically remote but visually similar in three-band
imagery: both dense forest canopy and open water present as dark, low-texture,
low-saturation surfaces at 64×64 resolution. This is not a subtle taxonomic boundary the
model failed to learn; it is a genuine ambiguity in the RGB representation itself. The
remaining top confusions form a second family — PermanentCrop, HerbaceousVegetation,
AnnualCrop, and River — where green vegetated texture is legitimately shared across
categories that differ by land use rather than by appearance.

Per-class F1 confirms the same two-tier structure. The weakest classes are PermanentCrop
(0.8613), River (0.8692), and Pasture (0.8885) — all vegetated or mixed-vegetation
categories. The strongest are Residential (0.9801) and Industrial (0.9607), the two classes
defined by built geometry: straight edges, regular parcel structure, and high local
contrast, which convolutional filters detect readily. The model is therefore strongest
exactly where visual structure is discriminative and weakest exactly where the RGB channels
underdetermine the label. These errors reflect a limit of the input representation at this
resolution rather than a defect in optimization — a distinction that matters, because it
means additional training time or model capacity would not resolve them, whereas additional
spectral bands very likely would.

![Training curves](figures/comparison_curves.png)

*Figure 2. Training and validation loss, accuracy, and validation macro-F1 across epochs.
Dashed lines are training, solid lines validation.*

![Confusion matrices](figures/confusion_matrices.png)

*Figure 3. Test-set confusion matrices for both configurations. Off-diagonal mass
concentrates among the vegetated agricultural classes.*

![Error cases](figures/error_cases.png)

*Figure 4. Misclassified test images from the `dropout_0.5` configuration, with true and
predicted labels.*

## Limitations and Risks

- **RGB only.** Sentinel-2 captures 13 spectral bands, including near-infrared and
  short-wave infrared, which are highly discriminative for vegetation type and moisture.
  This project uses the three-band RGB variant, discarding exactly the information that
  would most help the Forest/SeaLake confusion that dominates the error profile. The
  ceiling observed here is partly a property of the input representation, not of the
  architecture.
- **A single run per configuration.** Both models were trained once under one seed. Without
  repeated runs across seeds there is no estimate of run-to-run variance, so small
  differences between the two configurations cannot be distinguished from stochastic noise
  with confidence. The direction of the effect is suggestive; its magnitude should not be
  over-read.
- **Compute-constrained architecture.** The lean design was chosen to make CPU training
  feasible. A deeper or wider network, or a fine-tuned pretrained backbone, would very
  likely score higher; the absolute numbers here should be read as a correct and controlled
  baseline rather than as competitive performance.
- **No data augmentation.** Rotation and flip augmentation is well suited to overhead
  imagery, which has no canonical orientation, and its absence limits both models.
- **Geographic scope.** EuroSAT is sampled over European territory. Model behaviour on
  imagery from other continents, biomes, or agricultural regimes is unmeasured and should
  not be assumed.
- **One-hyperparameter comparison.** The experiment isolates dropout at a single value
  (p = 0.5). It does not sweep the dropout rate, and a different value might reverse the
  conclusion.

## Ethical and Responsible Use

The most substantial risk in this application domain is consequential automated
decision-making from a model whose errors are systematic rather than uniform. Land cover
classifications feed into agricultural subsidy verification, land use compliance
enforcement, insurance assessment, and zoning decisions. The error analysis above shows the
model's mistakes concentrate in specific, predictable class pairs. If such a model were
deployed to flag land use violations, its errors would not be randomly distributed across
landholders — they would fall repeatedly on those whose land happens to occupy the
ambiguous vegetated categories, producing a systematic burden on a particular group without
any individual ever learning why.

The geographic sampling compounds this. A model trained on European imagery encodes
European field geometry, crop varieties, and settlement patterns, and there is no basis for
assuming its accuracy transfers to smallholder agriculture in other regions, where parcels
are frequently smaller than the ground area of a single 64×64 patch. Deploying it there
would likely degrade performance precisely for populations already least able to contest an
automated determination.

Two responsible-use practices follow. First, aggregate accuracy is the wrong acceptance
criterion; per-class performance and calibrated confidence should gate deployment, since a
headline figure conceals the weakest class entirely (Sokolova & Lapalme, 2009). Second, any
consequential determination should retain human review with a route to appeal, with the
model used to prioritize inspection rather than to decide outcomes. A secondary concern is
that satellite land classification is inherently a surveillance capability; the same
pipeline that monitors deforestation can monitor land use by private individuals, and the
legitimacy of that use is a governance question rather than a technical one.

## Future Improvements

- **Use the multispectral variant.** Moving from 3-band RGB to the 13-band EuroSAT-MS data
  adds the near-infrared and short-wave infrared channels that separate vegetation types
  directly, and targets the dominant error mode identified above. This is the single
  highest-value change available.
- **Repeat across seeds and report confidence intervals.** Five runs per configuration
  would establish whether the observed difference between the two models exceeds
  run-to-run variance — the main methodological weakness of the present comparison.
- **Add geometric augmentation.** Random horizontal and vertical flips and 90-degree
  rotations are label-preserving for overhead imagery and would enlarge the effective
  training set at negligible cost.
- **Fine-tune a pretrained backbone.** A ResNet or EfficientNet initialized on ImageNet and
  fine-tuned would very likely outperform training from scratch at this data scale, at the
  cost of requiring GPU access.
- **Sweep the dropout rate and add a learning-rate schedule.** Testing p across
  {0.1, 0.2, 0.3, 0.5} would locate the regularization optimum rather than sampling one
  point, and cosine annealing would likely improve late-epoch convergence.

## References

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning.* MIT Press.

Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep
learning benchmark for land use and land cover classification. *IEEE Journal of Selected
Topics in Applied Earth Observations and Remote Sensing, 12*(7), 2217–2226.

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by
reducing internal covariate shift. *Proceedings of the 32nd International Conference on
Machine Learning, 37*, 448–456.

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *Proceedings of
the 3rd International Conference on Learning Representations (ICLR).*

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to
document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324.

PyTorch. (2024). *CrossEntropyLoss — PyTorch documentation.*
https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale
image recognition. *Proceedings of the 3rd International Conference on Learning
Representations (ICLR).*

Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for
classification tasks. *Information Processing & Management, 45*(4), 427–437.

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014).
Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine
Learning Research, 15*(56), 1929–1958.
