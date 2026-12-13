# Explainability (XAI) methodology

Implementation: [`ml/roaddamage/explainability.py`](../ml/roaddamage/explainability.py)
Quantitative check: [`ml/evaluate_explainability.py`](../ml/evaluate_explainability.py)

## 1. Why not "plain" Grad-CAM?

Grad-CAM (Selvaraju et al., 2017) was designed for **image classifiers**: it backpropagates a
single class logit to a convolutional feature map and weights the channels by their
spatially-averaged gradient. A YOLO detector is different in three ways:

1. **There is no single logit.** YOLO11 predicts a class-score vector and a box for *every
   anchor point* on three feature grids (strides 8, 16 and 32, i.e. 8,400 candidates for a
   640×640 input). The final detections are what remains after confidence filtering and
   non-maximum suppression (NMS).
2. **NMS is not differentiable**, so you cannot backpropagate "the detection" directly.
3. **Global-average channel weights lose localisation.** Averaging gradients over the whole
   feature map mixes evidence from all objects in the image, so the map is not specific to one
   detection.

Applying an off-the-shelf classifier Grad-CAM to the YOLO output tensor is therefore not well
defined. We inspected the architecture instead and adapted the method.

## 2. What the model looks like (YOLO11, Ultralytics 8.4)

```
image → backbone (C3k2 + SPPF + C2PSA) → FPN/PAN neck → [P3 (stride 8), P4 (16), P5 (32)] → Detect head
```

In evaluation mode the `Detect` head returns
`(decoded, {"boxes": DFL box logits, "scores": class logits (nc × N), "feats": [P3, P4, P5]})`,
where `decoded` contains each anchor's box and its sigmoid class probabilities. `feats` are
exactly the three neck feature maps that the head reads. These are the layers we explain.

## 3. Method used: detection-targeted Grad-CAM (HiResCAM variant), the default

For an image and its final detections (after NMS):

1. **Same pre-processing as inference.** The image is letterboxed exactly as Ultralytics does
   at inference time (aspect-preserving resize, padding to a multiple of 32), so the raw
   predictions we explain are the ones the detector actually produced.
2. **Find the prediction behind each detection.** For detection *d* with class *c* and box *B*,
   we select the anchor *i\** that maximises `IoU(box_i, B) × p_i(c)`. In practice this recovers
   the anchor that survived NMS: in our tests the matched IoU is 1.0 and the matched probability
   equals the reported confidence. Both values are stored with every explanation
   (`matched_iou`, `matched_score`) for transparency.
3. **Target scalar** = the class **logit** `s_{c,i*}` (pre-sigmoid, as recommended for Grad-CAM
   to avoid gradient saturation).
4. **Gradients** `∂s / ∂A_l` are computed for each neck feature map `A_l` (P3, P4, P5) with
   `torch.autograd.grad`. One forward pass is shared by all detections of the image.
5. **Element-wise CAM (HiResCAM, Draelos & Carin 2020):**
   `M_l = ReLU( Σ_k  ∂s/∂A_l^k  ⊙  A_l^k )`.
   Unlike Grad-CAM's averaged channel weights, the element-wise product keeps the spatial
   gradient pattern, so the map is **instance-specific**. This is the same idea as ODAM (Zhao et
   al., ICLR 2023) for object detectors.
6. **Multi-scale fusion:** each `M_l` is normalised to [0, 1], upsampled to the letterboxed
   input size and averaged; padding is cropped and the map is resized to the original image.
7. The **image-level explanation** shown in the UI is the pixel-wise maximum over all
   detection maps; one map per detection is also saved.

**What it means:** bright regions are locations whose neck features, to first order,
*increased* the score of that specific detection.

### Baseline: EigenCAM

EigenCAM (Muhammad & Yeasin, 2020) projects a feature map (default: the last neck block before
the head) onto its first principal component. It needs no gradients and no target, so it is
**class-agnostic**: it shows where the network's features respond most strongly overall. We use
it (a) as a comparison baseline and (b) to show an attention map when an image has no
detections. Select it with `explainability.method: eigencam` or `--xai-method eigencam`.

## 4. How we check the heatmaps (faithfulness)

**Name.** Mathematically, the per-detection map is **HiResCAM** (Draelos & Carin, 2020): the gradient
is multiplied with the activation element-wise and summed over channels, not averaged into channel
weights. "Grad-CAM" is used in the app as the family name.

`ml/evaluate_explainability.py` (v2, corrected Dec 2026) runs a **deletion test** on test-set
detections:
- It greys out **exactly** 1, 3, 5, 10 and 20% of the image, ranked by each map (random
  tie-break).
- It re-runs the detector and measures the drop of the detection's **raw score** (same anchor, and
  best overlapping anchor; no NMS or cut-off), whether the detection is still reported at 0.25, and
  the IoU of the best remaining box.
- Controls:
  - EigenCAM;
  - a global random smooth map;
  - a **box-matched random** map that deletes the same number of pixels inside and outside the box.
- It reports image-level bootstrap CIs and paired Wilcoxon tests.

Results are in `outputs/evaluation/<model>/xai_v2/`:
- Grad-CAM beats EigenCAM and global random by a wide margin. At 1% deletion the score drops by
  0.95, vs 0.04 for global random (final model).
- It beats box-matched random only modestly (+0.17 at 1%; ≈ +0.02 from 5%).
- So the maps reliably locate the detected region; their within-box specificity is weak.

The v1 test (`xai_faithfulness.json`) had a thresholding bug that greyed out the whole image for
sparse maps. Its numbers are invalid (`outputs/evaluation/XAI_V1_INVALID.md`).

**Detection → anchor association** is one-to-one (`YOLOExplainer.match_anchors`), so two
overlapping detections never explain the same raw prediction.

## 5. Limitations (please read)

* **Not causal proof.** A heatmap is a first-order, gradient-based *attribution* of the model's
  score. It shows where the model's evidence is concentrated. It does not show *why* a
  defect exists, and it does not prove that the model "understands" road damage.
* **Resolution.** The finest explained map is stride 8 (80×80 for a 640 input), so thin cracks
  appear as broader blobs after upsampling.
* **Gradient saturation / locality.** Gradients describe infinitesimal changes. Effects of
  removing a whole region can differ (hence the deletion test).
* **Context use.** The model may legitimately or spuriously rely on context such as lane
  markings, shadows or manhole covers. The heatmap will show this, which is useful for spotting
  dataset bias, but it is not an error of the XAI method.
* **Fusion choice.** Averaging the P3/P4/P5 maps is a design choice. Gradients to P3 already
  include paths through P4/P5, so the levels are not independent contributions.
* **EigenCAM** is class-agnostic and can highlight salient non-damage structures.
