"""Visual explanations for YOLO road-damage detections.

Two methods are implemented (see docs/EXPLAINABILITY.md for the rationale):

``gradcam`` - Detection-targeted, multi-scale HiResCAM (Draelos & Carin, 2020), the default.
    It is called "Grad-CAM" in the app and the docs because it belongs to the Grad-CAM family, but
    mathematically it is HiResCAM: the gradient is multiplied with the activation *element-wise*
    and summed over channels, instead of being averaged into one weight per channel (Grad-CAM).
    Classic Grad-CAM explains a single classification logit. A detector has
    thousands of candidate predictions (one per anchor point), so for every
    *final* detection we first find the raw head prediction that produced it
    (the anchor whose decoded box best overlaps the detection, weighted by its
    class score) and use that anchor's class *logit* as the target scalar.
    We then take the gradients of that logit with respect to the three neck
    feature maps that feed the YOLO Detect head (strides 8/16/32) and compute
    the element-wise HiResCAM map  ReLU(sum_c grad_c * act_c)  for each level.
    The per-level maps are normalised, upsampled and averaged (multi-scale
    fusion). The result is class- and instance-specific: it highlights pixels
    whose features increased the score of *that* detection.

``eigencam`` - EigenCAM (Muhammad & Yeasin, 2020)
    Projects a feature map onto its first principal component. Gradient-free
    and class-agnostic; it shows what the network's features respond to most
    strongly overall. Used as a baseline and when there are no detections.

Neither method proves causality: they show feature importance / attention
patterns of the model, which may or may not coincide with the real defect.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import load_config, resolve_device

log = logging.getLogger(__name__)


@dataclass
class Explanation:
    heatmap: np.ndarray             # float32 [0,1], same H x W as the original image
    method: str
    target_class: str | None = None
    matched_iou: float | None = None    # IoU between explained anchor box and the final detection
    matched_score: float | None = None  # class probability of the explained anchor
    energy_in_box: float | None = None  # share of heatmap mass inside the detection box
    anchor_index: int | None = None     # raw head prediction (anchor) that was explained


def letterbox(image: np.ndarray, size: int, stride: int = 32) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio, then pad to the next multiple of `stride` (centered, grey 114).

    This reproduces Ultralytics' inference pre-processing (LetterBox with auto=True for PyTorch models),
    so the explained raw predictions are exactly those the detector produced.
    """
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    ph, pw = (stride - nh % stride) % stride, (stride - nw % stride) % stride
    top, left = int(round(ph / 2 - 0.1)), int(round(pw / 2 - 0.1))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else image
    out = np.full((nh + ph, nw + pw, 3), 114, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, r, (left, top)


def _box_iou(boxes: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    x1 = torch.maximum(boxes[:, 0], box[0]); y1 = torch.maximum(boxes[:, 1], box[1])
    x2 = torch.minimum(boxes[:, 2], box[2]); y2 = torch.minimum(boxes[:, 3], box[3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    b = (box[2] - box[0]) * (box[3] - box[1])
    return inter / (a + b - inter + 1e-9)


def _normalize(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float32)
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(m)


class YOLOExplainer:
    def __init__(self, yolo_model, imgsz: int | None = None, device: str | None = None,
                 method: str | None = None):
        """`yolo_model` is an ``ultralytics.YOLO`` instance (its torch module is deep-copied)."""
        xcfg = load_config()["explainability"]
        self.cfg = xcfg
        self.method = method or xcfg["method"]
        if self.method not in ("gradcam", "eigencam"):
            raise ValueError(f"Unknown explainability method '{self.method}'")
        self.imgsz = imgsz or load_config()["inference"]["imgsz"]
        # Gradients on MPS are supported, but CPU is deterministic and fast enough for one image.
        dev = resolve_device(device or "auto")
        self.device = torch.device("cpu" if dev == "mps" else ("cuda:0" if dev.isdigit() else dev))
        self.model = copy.deepcopy(yolo_model.model).float().to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.names = dict(yolo_model.names)
        self.head = self.model.model[-1]
        if getattr(self.head, "end2end", False):
            raise ValueError("Grad-CAM matching expects a one-to-many (NMS) YOLO head such as YOLO11; "
                             "use method='eigencam' for end-to-end models.")

    # ------------------------------------------------------------------
    def _prep(self, image_bgr: np.ndarray):
        lb, r, (left, top) = letterbox(image_bgr, self.imgsz)
        self._lb_shape = lb.shape[:2]
        x = torch.from_numpy(lb[..., ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.device)
        return x, r, left, top

    def _to_image(self, cam_lb: np.ndarray, r: float, left: int, top: int, shape) -> np.ndarray:
        h, w = shape[:2]
        nh, nw = int(round(h * r)), int(round(w * r))
        crop = cam_lb[top:top + nh, left:left + nw]
        out = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
        k = int(self.cfg.get("blur_kernel", 0) or 0)
        if k > 1:
            out = cv2.GaussianBlur(out, (k | 1, k | 1), 0)
        return _normalize(out)

    @staticmethod
    def _energy_in_box(hm: np.ndarray, bbox) -> float:
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        total = float(hm.sum()) + 1e-9
        return float(hm[max(0, y1):y2, max(0, x1):x2].sum()) / total

    def _det_to_lb(self, bbox, r: float, left: int, top: int) -> torch.Tensor:
        bx = torch.tensor(bbox, dtype=torch.float32, device=self.device) * r
        bx[[0, 2]] += left
        bx[[1, 3]] += top
        return bx

    @staticmethod
    def match_anchors(boxes: torch.Tensor, probs: torch.Tensor, det_boxes_lb: list, classes: list) -> list[int]:
        """Associate each final detection with one raw head prediction (anchor).

        Score = IoU(anchor box, detection box) x class probability. After NMS every final detection comes
        from a different anchor, so the association is made one-to-one: detections are processed in input
        order (highest confidence first) and an anchor already used by another detection is skipped.
        """
        used: set[int] = set()
        out = []
        for bx, c in zip(det_boxes_lb, classes):
            score = _box_iou(boxes, bx) * probs[c]
            if used:
                score[list(used)] = -1
            idx = int(torch.argmax(score))
            used.add(idx)
            out.append(idx)
        return out

    @torch.no_grad()
    def raw_forward(self, image_bgr: np.ndarray):
        """Raw (pre-NMS, no confidence cut-off) head output: boxes (N,4) in letterbox pixels, probs (nc,N),
        and the letterbox transform (r, left, top)."""
        x, r, left, top = self._prep(image_bgr)
        y, _ = self.model(x)
        xywh = y[0, :4].T
        boxes = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
        return boxes, y[0, 4:], (r, left, top)

    # ------------------------------------------------------------------
    def gradcam(self, image_bgr: np.ndarray, detections: list[dict]) -> list[Explanation]:
        if not detections:
            return []
        x, r, left, top = self._prep(image_bgr)
        x.requires_grad_(True)
        with torch.enable_grad():
            y, preds = self.model(x)
            feats = preds["feats"]                       # [P3, P4, P5] neck outputs feeding Detect
            logits = preds["scores"][0]                  # (nc, N) class logits before sigmoid
            xywh = y[0, :4].T                            # (N, 4) decoded boxes, letterbox pixels
            boxes = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1).detach()
            probs = y[0, 4:].detach()                    # (nc, N) sigmoid scores
            out = []
            lb_boxes = [self._det_to_lb(d["bbox"], r, left, top) for d in detections]
            anchors = self.match_anchors(boxes, probs, lb_boxes, [int(d["class_id"]) for d in detections])
            for k, d in enumerate(detections):
                bx, idx = lb_boxes[k], anchors[k]
                c = int(d["class_id"])
                iou = _box_iou(boxes, bx)
                target = logits[c, idx]
                grads = torch.autograd.grad(target, feats, retain_graph=k < len(detections) - 1)
                maps = []
                for a, g in zip(feats, grads):
                    cam = torch.relu((a[0] * g[0]).sum(0)).detach().cpu().numpy()
                    cam = cv2.resize(cam, self._lb_shape[::-1], interpolation=cv2.INTER_LINEAR)
                    if cam.max() > 0:
                        maps.append(cam / cam.max())
                cam_lb = np.mean(maps, axis=0) if maps else np.zeros(self._lb_shape, np.float32)
                hm = self._to_image(cam_lb, r, left, top, image_bgr.shape)
                out.append(Explanation(hm, "gradcam", d["class_name"], round(float(iou[idx]), 3),
                                       round(float(probs[c, idx]), 3), round(self._energy_in_box(hm, d["bbox"]), 3),
                                       anchor_index=idx))
        return out

    def eigencam(self, image_bgr: np.ndarray, layer: int | None = None) -> np.ndarray:
        layer = self.cfg.get("eigencam_layer", -2) if layer is None else layer
        x, r, left, top = self._prep(image_bgr)
        store = {}
        h = self.model.model[layer].register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
        try:
            with torch.no_grad():
                self.model(x)
        finally:
            h.remove()
        a = store["a"]
        a = a[0] if isinstance(a, (list, tuple)) else a
        a = a[0].float().cpu()                                    # (C, H, W)
        C, H, W = a.shape
        flat = a.reshape(C, -1).T                                 # (HW, C)
        flat = flat - flat.mean(0, keepdim=True)
        _, _, vh = torch.linalg.svd(flat, full_matrices=False)
        proj = (flat @ vh[0]).reshape(H, W).numpy()
        if np.abs(proj.min()) > np.abs(proj.max()):               # SVD sign is arbitrary
            proj = -proj
        cam = np.maximum(proj, 0)
        cam = cv2.resize(cam, self._lb_shape[::-1], interpolation=cv2.INTER_LINEAR)
        return self._to_image(cam, r, left, top, image_bgr.shape)

    def explain(self, image_bgr: np.ndarray, detections: list[dict]) -> tuple[list[Explanation], np.ndarray, str]:
        """Return (per-detection explanations, combined image-level heatmap, method used for the combined map)."""
        if self.method == "gradcam" and detections:
            exps = self.gradcam(image_bgr, detections)
            combined = np.max(np.stack([e.heatmap for e in exps]), axis=0)
            return exps, combined, "gradcam"
        cam = self.eigencam(image_bgr)
        exps = [Explanation(cam, "eigencam", d["class_name"], energy_in_box=round(self._energy_in_box(cam, d["bbox"]), 3))
                for d in detections]
        return exps, cam, "eigencam"
