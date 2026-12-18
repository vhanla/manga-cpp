"""Anti-washout losses: RGB L1 + VGG perceptual (BF16, frozen) + chrominance."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptualLoss(nn.Module):
    """VGG16 features (relu1_2/2_2/3_3), frozen, BF16 autocast on CUDA.

    Only the target branch runs under no_grad. The prediction branch keeps
    its graph so gradients flow through the frozen VGG into the generator;
    wrapping both branches in no_grad (the previous behavior) made this
    term a logged metric with exactly zero gradient.
    """

    def __init__(self, layer_indices=(3, 8, 15)) -> None:
        super().__init__()
        self.layer_indices = tuple(layer_indices)
        try:
            from torchvision.models import VGG16_Weights, vgg16

            net = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        except Exception as exc:  # offline fallback: still deterministic features
            print(f"[losses] WARNING: pretrained VGG16 unavailable ({exc}); "
                  "using randomly initialized VGG16 features")
            from torchvision.models import vgg16

            torch.manual_seed(0)
            net = vgg16(weights=None)
        # Truncate after the deepest layer actually read (relu3_3 = index
        # 15): blocks 4-5 never contributed to the loss, they only cost
        # forward time and activation memory.
        self.features = net.features[: max(self.layer_indices) + 1].eval()
        # In-place ReLUs mutate tensors autograd may still need now that
        # the prediction branch carries a graph.
        for module in self.features.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False
        for param in self.features.parameters():
            param.requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _feats(self, x: torch.Tensor) -> list[torch.Tensor]:
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=x.is_cuda
        ):
            x = (x.float() * 0.5 + 0.5 - self.mean) / self.std
            feats = []
            for i, module in enumerate(self.features):
                x = module(x)
                if i in self.layer_indices:
                    feats.append(x.float())
            return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target_feats = self._feats(target)
        pred_feats = self._feats(pred)
        loss = pred.new_zeros(())
        for pf, tf in zip(pred_feats, target_feats):
            loss = loss + F.l1_loss(pf.float(), tf.float())
        return loss


class ChrominanceLoss(nn.Module):
    """L1 on Cb/Cr + mean-saturation difference (kills the sepia wash)."""

    @staticmethod
    def _ycbcr(rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 0.564 * (b - y)
        cr = 0.670 * (r - y)
        return torch.stack([y, cb, cr], dim=1)

    def components(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        p = (pred.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        t = (target.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        chroma = F.l1_loss(self._ycbcr(p)[:, 1:], self._ycbcr(t)[:, 1:])
        sat_p = p.amax(dim=1) - p.amin(dim=1)
        sat_t = t.amax(dim=1) - t.amin(dim=1)
        sat = F.l1_loss(sat_p.mean(dim=(1, 2)), sat_t.mean(dim=(1, 2)))
        return {"chroma": chroma, "saturation": sat}

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        parts = self.components(pred, target)
        return parts["chroma"] + parts["saturation"]


class DinoSemanticLoss(nn.Module):
    """Frozen DINOv2 ViT-S/14 semantic loss (opt-in via --semantic-weight).

    Features come from the last 4 transformer blocks; the loss combines
    L1 and a small cosine term on L2-normalized spatial patch embeddings. The backbone is
    frozen and evaluated under BF16 autocast; only the target branch runs
    under no_grad, so gradients still flow into the generator through the
    prediction branch. Inputs are resized to a patch-14 multiple
    (224x224 for crops <= 256, else 252x252).
    """

    def __init__(self) -> None:
        super().__init__()
        try:
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        except Exception as exc:
            raise RuntimeError(
                f"failed to load DINOv2 ViT-S/14 via torch.hub (network/cache?): {exc}"
            ) from exc
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            if hasattr(self.model, "get_intermediate_layers"):
                feats = self.model.get_intermediate_layers(
                    x, n=4, return_class_token=False
                )
            else:  # timm-style fallback: pooled final features as one layer
                out = self.model.forward_features(x)
                if isinstance(out, dict):
                    out = out.get("x_norm_clstoken", next(iter(out.values())))
                if out.dim() == 2:
                    out = out.unsqueeze(1)
                feats = [out]
        return [f.float() for f in feats]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        size = 224 if pred.shape[-1] <= 256 else 252

        def prep(t: torch.Tensor) -> torch.Tensor:
            x = (t.float() * 0.5 + 0.5).clamp(0.0, 1.0)
            if x.shape[-1] != size or x.shape[-2] != size:
                x = F.interpolate(x, size=(size, size), mode="bilinear",
                                  align_corners=False)
            return (x - self.mean) / self.std

        with torch.no_grad():
            target_feats = self._features(prep(target))
        pred_feats = self._features(prep(pred))
        loss = pred.new_zeros(())
        for pf, tf in zip(pred_feats, target_feats):
            # L2-normalize each patch embedding before comparing. Raw
            # DINOv2 embeddings have norms in the tens, so an L1 on them
            # (plus an unscaled cosine term) produced gradients hundreds
            # of times larger than the pixel L1 and swamped every other
            # loss term at any usable semantic weight. On unit vectors
            # the L1 carries the direction matching; the cosine term is
            # kept small because its gradient otherwise dominates the
            # normalized L1 by more than ten to one.
            pf = F.normalize(pf.float(), dim=-1)
            tf = F.normalize(tf.float(), dim=-1)
            cos = F.cosine_similarity(pf, tf, dim=-1).mean()
            loss = loss + F.l1_loss(pf, tf) + 0.05 * (1.0 - cos)
        return loss / max(1, len(pred_feats))


class GeneratorLoss(nn.Module):
    def __init__(
        self,
        l1_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        chroma_weight: float = 0.5,
        use_perceptual: bool = True,
        semantic_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.perceptual_weight = perceptual_weight
        self.chroma_weight = chroma_weight
        self.l1 = nn.L1Loss()
        self.chroma = ChrominanceLoss()
        self.perceptual = PerceptualLoss() if use_perceptual else None
        self.semantic_weight = semantic_weight
        # Opt-in only: with weight 0.0 DINOv2 is never instantiated/downloaded.
        self.dino = DinoSemanticLoss() if semantic_weight > 0.0 else None

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        parts = {
            "l1": self.l1(pred.float(), target.float()),
        }
        chroma_parts = self.chroma.components(pred, target)
        parts.update(chroma_parts)
        total = (
            self.l1_weight * parts["l1"]
            + self.chroma_weight * (chroma_parts["chroma"] + chroma_parts["saturation"])
        )
        if self.perceptual is not None:
            parts["perceptual"] = self.perceptual(pred, target)
            total = total + self.perceptual_weight * parts["perceptual"]
        if self.dino is not None:
            parts["loss_dino"] = self.dino(pred, target)
            total = total + self.semantic_weight * parts["loss_dino"]
        detached = {k: float(v.detach()) for k, v in parts.items()}
        return total, detached