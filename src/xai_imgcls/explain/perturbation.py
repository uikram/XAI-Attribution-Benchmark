"""Perturbation-based explainers: LIME and RISE.

Neither method reads the model's internals; both only call it on modified
copies of the input, so they apply unchanged to any classifier.

References:
    Ribeiro et al., "Why Should I Trust You?: Explaining the Predictions of Any
    Classifier", KDD 2016.
    Petsiuk et al., "RISE: Randomized Input Sampling for Explanation of
    Black-box Models", BMVC 2018.

"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .base import Explainer, ExplainerError, normalize_map


class LimeExplainer(Explainer):
    """LIME with image segmentation into superpixels.

    The attribution map assigns each pixel the regression weight of the
    superpixel it belongs to, so the result is comparable with the pixel-level
    maps produced by the other methods.  The segment masks LIME itself uses are
    kept in ``extra`` so the familiar boundary plot can still be drawn.
    """

    name = "lime"
    display_name = "LIME"
    kind = "superpixel"

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cpu",
        *,
        num_samples: int = 1000,
        num_features: int = 5,
        batch_size: int = 128,
        segmentation: str = "slic",
        slic_segments: int = 24,
        quickshift_kernel_size: int = 1,
        random_state: int = 42,
    ) -> None:
        """Initialise the explainer.

        Args:
            model: Pixel-space model to explain.
            device: Device the model lives on.
            num_samples: Perturbed images drawn per explanation.
            num_features: Superpixels kept in the positive-region overlay.
            batch_size: Perturbed images per forward pass.
            segmentation: ``"slic"`` (the default) or ``"quickshift"``. LIME's
                own default is quickshift with ``kernel_size=4``, which on a
                32x32 image produces one to three superpixels, so the
                explanation says little more than "the image matters". SLIC with
                a target segment count gives superpixels that are informative at
                this resolution.
            slic_segments: Target number of SLIC superpixels. The achieved count
                is usually a little lower, because SLIC merges small regions.
            quickshift_kernel_size: Kernel size when ``segmentation`` is
                ``"quickshift"``; 1 rather than LIME's 4, for the same reason.
            random_state: Seed, so repeated runs give identical segments and
                identical sampled perturbations.

        Raises:
            ExplainerError: If an argument is out of range.

        """
        super().__init__(model, device)
        if num_samples < 10:
            raise ExplainerError("LIME needs at least 10 samples to fit a local model")
        if num_features < 1:
            raise ExplainerError("num_features must be positive")
        if segmentation not in {"quickshift", "slic"}:
            raise ExplainerError(
                f"unsupported segmentation {segmentation!r}; choose 'slic' or 'quickshift'"
            )
        if slic_segments < 2:
            raise ExplainerError("slic_segments must be at least 2")
        if quickshift_kernel_size < 1:
            raise ExplainerError("quickshift_kernel_size must be at least 1")
        self.num_samples = int(num_samples)
        self.num_features = int(num_features)
        self.batch_size = max(1, int(batch_size))
        self.segmentation = segmentation
        self.slic_segments = int(slic_segments)
        self.quickshift_kernel_size = int(quickshift_kernel_size)
        self.random_state = int(random_state)

    def _predict_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        """Return a batched ``(N, H, W, C) -> (N, classes)`` probability function."""

        @torch.no_grad()
        def predict(images: np.ndarray) -> np.ndarray:
            batch = torch.from_numpy(
                np.ascontiguousarray(images.transpose(0, 3, 1, 2), dtype=np.float32)
            )
            outputs: list[np.ndarray] = []
            for start in range(0, batch.shape[0], self.batch_size):
                chunk = batch[start : start + self.batch_size].to(self.device)
                probs = torch.softmax(self.model(chunk), dim=1)
                outputs.append(probs.cpu().numpy())
            return np.concatenate(outputs, axis=0)

        return predict

    def _segmenter(self):
        """Return the segmentation callable passed to LIME."""
        if self.segmentation == "quickshift":
            from skimage.segmentation import quickshift

            def segment(image: np.ndarray) -> np.ndarray:
                return quickshift(
                    image,
                    kernel_size=self.quickshift_kernel_size,
                    max_dist=200,
                    ratio=0.2,
                    channel_axis=-1,
                )

            return segment

        from skimage.segmentation import slic

        def segment(image: np.ndarray) -> np.ndarray:
            # compactness 10 is scikit-image's default and holds the segment
            # count near the target on 32x32 inputs; lower values let SLIC merge
            # most of a small image into one or two regions.
            return slic(
                image,
                n_segments=self.slic_segments,
                compactness=10.0,
                sigma=0.5,
                start_label=0,
                channel_axis=-1,
            )

        return segment

    @staticmethod
    @contextlib.contextmanager
    def _quiet_lime():
        """Silence LIME's per-call progress bar.

        ``LimeImageExplainer.explain_instance`` grew a ``progress_bar`` keyword
        only in later releases, so the bar is suppressed by swapping the ``tqdm``
        that ``lime_image`` imported. If the attribute is not there, the bar is
        left alone rather than failing the explanation.
        """
        from lime import lime_image

        original = getattr(lime_image, "tqdm", None)
        if original is None:
            yield
            return

        def quiet(iterable=None, *args, **kwargs):
            return iterable if iterable is not None else original(*args, **kwargs)

        lime_image.tqdm = quiet
        try:
            yield
        finally:
            lime_image.tqdm = original

    def _explain(self, image: torch.Tensor, target: int) -> tuple[np.ndarray, dict[str, Any]]:
        from lime import lime_image

        array = image.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float64)
        explainer = lime_image.LimeImageExplainer(random_state=self.random_state)
        with self._quiet_lime():
            explanation = explainer.explain_instance(
                array,
                self._predict_fn(),
                labels=(target,),
                top_labels=None,
                hide_color=0,
                num_samples=self.num_samples,
                batch_size=self.batch_size,
                segmentation_fn=self._segmenter(),
                random_seed=self.random_state,
            )
        if target not in explanation.local_exp:
            raise ExplainerError(
                f"LIME produced no local model for class {target}; "
                "increase explain.lime_num_samples"
            )

        segments = explanation.segments
        weights = np.zeros(int(segments.max()) + 1, dtype=np.float32)
        for segment_id, weight in explanation.local_exp[target]:
            weights[int(segment_id)] = float(weight)
        attribution = weights[segments]

        positive_image, positive_mask = explanation.get_image_and_mask(
            target, positive_only=True, num_features=self.num_features, hide_rest=False
        )
        signed_image, signed_mask = explanation.get_image_and_mask(
            target,
            positive_only=False,
            num_features=max(self.num_features * 2, 2),
            hide_rest=False,
        )
        return normalize_map(attribution, signed=True), {
            "segments": segments,
            "num_segments": int(segments.max()) + 1,
            "positive_image": positive_image,
            "positive_mask": positive_mask,
            "signed_image": signed_image,
            "signed_mask": signed_mask,
            "num_samples": self.num_samples,
            "r2_score": float(getattr(explanation, "score", float("nan")))
            if not isinstance(getattr(explanation, "score", None), dict)
            else float(explanation.score.get(target, float("nan"))),
        }


class RiseExplainer(Explainer):
    """RISE: saliency as the mask-weighted average of the target-class score.

    Masks are generated once per explainer instance and reused, which keeps
    repeated calls both faster and directly comparable to one another.
    """

    name = "rise"
    display_name = "RISE"
    kind = "heatmap"

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cpu",
        *,
        num_masks: int = 2000,
        mask_resolution: int = 8,
        probability: float = 0.5,
        batch_size: int = 128,
        image_size: int = 32,
        seed: int = 42,
    ) -> None:
        """Initialise the explainer.

        Args:
            model: Pixel-space model to explain.
            device: Device the model lives on.
            num_masks: Random masks per explanation.
            mask_resolution: Side length of the low-resolution mask grid.
            probability: Probability that a low-resolution cell stays visible.
            batch_size: Masked images per forward pass.
            image_size: Side length of the square input.
            seed: Seed for mask generation, making the saliency reproducible.

        Raises:
            ExplainerError: If an argument is out of range.

        """
        super().__init__(model, device)
        if num_masks < 1:
            raise ExplainerError("num_masks must be positive")
        if mask_resolution < 2:
            raise ExplainerError("mask_resolution must be at least 2")
        if not 0.0 < probability < 1.0:
            raise ExplainerError("probability must lie in (0, 1)")
        self.num_masks = int(num_masks)
        self.mask_resolution = int(mask_resolution)
        self.probability = float(probability)
        self.batch_size = max(1, int(batch_size))
        self.image_size = int(image_size)
        self.seed = int(seed)
        self._masks: torch.Tensor | None = None

    def _build_masks(self, height: int, width: int) -> torch.Tensor:
        """Generate (and cache) ``num_masks`` upsampled, randomly shifted masks.

        Each low-resolution binary grid is bilinearly upsampled to slightly more
        than the image size and then cropped at a random offset, which gives
        smooth masks without grid-aligned edges.
        """
        if self._masks is not None and self._masks.shape[-2:] == (height, width):
            return self._masks
        generator = torch.Generator().manual_seed(self.seed)
        resolution = self.mask_resolution
        grid = (
            torch.rand(self.num_masks, 1, resolution, resolution, generator=generator)
            < self.probability
        ).float()
        cell_h = int(np.ceil(height / resolution))
        cell_w = int(np.ceil(width / resolution))
        up_h, up_w = (resolution + 1) * cell_h, (resolution + 1) * cell_w
        upsampled = F.interpolate(grid, size=(up_h, up_w), mode="bilinear", align_corners=False)
        offsets_y = torch.randint(0, up_h - height + 1, (self.num_masks,), generator=generator)
        offsets_x = torch.randint(0, up_w - width + 1, (self.num_masks,), generator=generator)
        masks = torch.empty(self.num_masks, 1, height, width)
        for i in range(self.num_masks):
            y, x = int(offsets_y[i]), int(offsets_x[i])
            masks[i] = upsampled[i, :, y : y + height, x : x + width]
        self._masks = masks
        return masks

    @torch.no_grad()
    def _explain(self, image: torch.Tensor, target: int) -> tuple[np.ndarray, dict[str, Any]]:
        height, width = int(image.shape[-2]), int(image.shape[-1])
        masks = self._build_masks(height, width)
        saliency = torch.zeros(height, width)
        weight_total = 0.0

        for start in range(0, self.num_masks, self.batch_size):
            chunk = masks[start : start + self.batch_size].to(self.device)
            masked = image * chunk
            scores = torch.softmax(self.model(masked), dim=1)[:, target]
            saliency += (scores.view(-1, 1, 1).cpu() * chunk.squeeze(1).cpu()).sum(dim=0)
            weight_total += float(chunk.sum().item())

        # Divide by the expected number of times each pixel stays visible, which
        # is the estimator RISE defines; an unnormalised sum would merely
        # reproduce the mask distribution.
        expected_visibility = masks.squeeze(1).sum(dim=0).clamp(min=1e-8)
        saliency = saliency / expected_visibility
        return normalize_map(saliency.numpy()), {
            "num_masks": self.num_masks,
            "mask_resolution": self.mask_resolution,
            "probability": self.probability,
            "mean_visible_fraction": weight_total / (self.num_masks * height * width),
        }
