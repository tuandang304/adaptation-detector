"""Architecture and training changes applied to a COCO-initialised YOLO26n, selected by name in configs/node.yaml.

Every architecture change leaves the network equal to the pretrained one at step 0 (zero-initialised residual/BN).

  rep          neck C3k2 (L13, L16, L19, L22): parallel 1x1 branch merged at inference
  lk           backbone C3k2 (L2, L4, L6, L8): residual depthwise 5x5
  film         shift-conditioned scale/shift on L0, L1, L3 from image photometric stats + stem deviation
  mix          training only: MixStyle on L1 and L3
  cons         training only: photometric consistency on Detect inputs

Round 10 (identical Div-Ldet + paired dual-head alignment across matched controls & adaptive architectures):
  divdet       training only (0 inference cost): 0.5 * L_det(clean) + 0.5 * L_det(div) + paired feature cosine +
               dual-head (one2many + one2one) cls/box output alignment. Non-weather diversification: global photometric
               + one per-sample corruption among {local illumination+glare, noise+blur, Fourier amplitude mixing}.
  spatialctx   SpatialRetinexGate on L2/L4 + WideContextRes on L6/L8 (7 layers total with film).
  condroute    Input-routed K=2 weight-blended CondConv2 (L4, L6, L13, L16, L19; ~+0% batch-1 conv FLOPs) +
               SoftDualNorm (L4, L6, L8, L16, L19, L22) driven by a shared CondRouter reading 12 physical image cues
               (10 layers total with film).
  staticroute  Causal control for condroute + film: severs input conditioning in ShiftFiLM and CondRouter, replacing
               image descriptors with learned constant vectors (identical architecture, conv capacity, and FLOPs).

Hooks are module-level callables so that checkpoints (pickled models) and ModelEMA deepcopy keep them.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C3k2, Conv, Conv2, Detect, RepConv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import fuse_conv_and_bn, unwrap_model

NECK, BACKBONE, FILM_LAYERS, MIX_LAYERS = (13, 16, 19, 22), (2, 4, 6, 8), (0, 1, 3), (1, 3)
COND_CONV_LAYERS = (4, 6, 13, 16, 19)       # 18 plain 3x3 convs total (~129k delta params = +5.4%, ~0% b=1 FLOPs)
DUAL_NORM_LAYERS = (4, 6, 8, 16, 19, 22)    # 6 backbone + neck feature taps
COND_STAGES = (4, 6, 8, 13, 16, 19, 22)     # 7 stage-specific routing weights in [0, 1]


class RouteBox:
    """Plain non-Module container for per-forward routing weights; avoids duplicate nn.Module registration in EMA."""

    def __init__(self):
        self.alpha: torch.Tensor | None = None  # (B, len(COND_STAGES)) in [0, 1]


class _Hook:
    """Module-level callable forwarding a hook to owner.<name>(k, ...), pickle-safe for checkpoints/EMA."""

    def __init__(self, owner: nn.Module, name: str, k: int = 0):
        self.owner, self.name, self.k = owner, name, k

    def __call__(self, *args):
        return getattr(self.owner, self.name)(self.k, *args)


def _run_mod(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a small module in its own weight dtype (fp32 train or fp16 eval) and return float32."""
    return m(x.to(next(m.parameters()).dtype)).float()


def _fold(w: torch.Tensor, bn: nn.BatchNorm2d, b: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    t = bn.weight.float() / (bn.running_var.float() + bn.eps).sqrt()
    b = torch.zeros_like(bn.bias, dtype=torch.float32) if b is None else b.float()
    return w.float() * t[:, None, None, None], bn.bias.float() + (b - bn.running_mean.float()) * t


# --- rep & lk (retained from M0/M1) ------------------------------------------------------------------------------
def add_rep(model: nn.Module) -> None:
    for i in NECK:
        for parent in list(model.model[i].modules()):
            for name, c in list(parent.named_children()):
                if type(c) is Conv and c.conv.kernel_size == (3, 3) and c.conv.groups == 1 and c.conv.stride == (1, 1):
                    r = RepConv(c.conv.in_channels, c.conv.out_channels, 3, 1, act=c.act)
                    r.conv1.conv.load_state_dict(c.conv.state_dict())
                    r.conv1.bn.load_state_dict(c.bn.state_dict())
                    nn.init.zeros_(r.conv2.bn.weight)
                    setattr(parent, name, r)


class C3k2LK(C3k2):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        return y + self.lk(y)


def add_lk(model: nn.Module) -> None:
    for i in BACKBONE:
        m = model.model[i]
        c = m.cv2.conv.out_channels
        m.__class__ = C3k2LK
        m.lk = Conv(c, c, 5, g=c, act=False)
        nn.init.zeros_(m.lk.bn.weight)


# --- film --------------------------------------------------------------------------------------------------------
class ShiftFiLM(nn.Module):
    """Predicts per-channel (scale, shift) for L0, L1, L3 from image photometric stats + stem deviation."""

    def __init__(self, chs: list[int], hidden: int = 32):
        super().__init__()
        self.chs = chs
        self.in_dim = 9 + 2 * chs[0]
        self.register_buffer("ref_mu", torch.zeros(chs[0]))
        self.register_buffer("ref_sd", torch.ones(chs[0]))
        self.register_buffer("seen", torch.zeros(()))
        self.net = nn.Sequential(nn.Linear(self.in_dim, hidden), nn.SiLU(), nn.Linear(hidden, 2 * sum(chs)))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.ab = None
        self.static_mode = False
        self.const_desc = None  # created only if staticroute is applied

    def descriptor(self, img: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        if self.static_mode and self.const_desc is not None:
            return torch.zeros(img.shape[0], self.in_dim, device=img.device, dtype=torch.float32) + self.const_desc.float()
        img, feat = img.float(), feat.float()
        hf = (img - F.avg_pool2d(img, 3, 1, 1)).abs().mean((2, 3))
        mu, sd = feat.mean((2, 3)), feat.std((2, 3))
        if self.training:
            with torch.no_grad():
                m = 1.0 if self.seen == 0 else 0.01
                self.ref_mu.lerp_(mu.mean(0), m)
                self.ref_sd.lerp_(sd.mean(0), m)
                self.seen.fill_(1)
        dev = (mu - self.ref_mu.float()) / (self.ref_sd.float() + 1e-3)
        ratio = torch.log((sd + 1e-3) / (self.ref_sd.float() + 1e-3))
        return torch.cat([img.mean((2, 3)), img.std((2, 3)), hf, dev, ratio], 1)

    def modulate(self, k: int, img: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if k == 0:
            d = self.descriptor(img, out)
            self.ab = _run_mod(self.net, d).split([2 * c for c in self.chs], 1)
        a, b = self.ab[k].chunk(2, 1)
        if k == len(self.chs) - 1:
            self.ab = None
        return (out.float() * (1 + a[:, :, None, None]) + b[:, :, None, None]).to(out.dtype)


class FilmHook:
    def __init__(self, film: ShiftFiLM, k: int):
        self.film, self.k = film, k

    def __call__(self, module, inputs, output):
        return self.film.modulate(self.k, inputs[0], output)


def add_film(model: nn.Module) -> None:
    model.film = ShiftFiLM([model.model[i].conv.out_channels for i in FILM_LAYERS])
    for k, i in enumerate(FILM_LAYERS):
        model.model[i].register_forward_hook(FilmHook(model.film, k))


# --- mix & legacy cons -------------------------------------------------------------------------------------------
class MixStat:
    def __init__(self, p: float = 0.5, alpha: float = 0.1):
        self.p, self.beta = p, torch.distributions.Beta(alpha, alpha)

    def __call__(self, module, inputs, x):
        if not module.training or x.shape[0] < 2 or torch.rand(()) > self.p:
            return None
        mu, sd = x.mean((2, 3), keepdim=True).detach(), (x.var((2, 3), keepdim=True) + 1e-6).sqrt().detach()
        lam = self.beta.sample((x.shape[0], 1, 1, 1)).to(x)
        perm = torch.randperm(x.shape[0], device=x.device)
        return (x - mu) / sd * (lam * sd + (1 - lam) * sd[perm]) + lam * mu + (1 - lam) * mu[perm]


def add_mix(model: nn.Module) -> None:
    for i in MIX_LAYERS:
        model.model[i].register_forward_hook(MixStat())


class DetectTap:
    def __init__(self):
        self.feats = None

    def __call__(self, module, inputs):
        if module.training:
            self.feats = list(inputs[0])


class PredGrab:
    def __init__(self):
        self.preds = None

    def __call__(self, module, inputs, output):
        if module.training:
            self.preds = output


# --- Non-weather domain diversification (DivAlign-style: photometric + local illum + noise/blur + Fourier amp) ---
def style_jitter(img: torch.Tensor) -> torch.Tensor:
    """Global gamma, contrast, brightness and RGB gain on a [0, 1] image batch."""
    u = lambda lo, hi, c=1: torch.empty(img.shape[0], c, 1, 1, device=img.device).uniform_(lo, hi)
    x = img.float().clamp(1e-4, 1) ** torch.exp(u(-0.85, 0.85))
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.45, 1.55) + m + u(-0.22, 0.22)
    return (x * u(0.8, 1.2, 3)).clamp(0, 1).to(img.dtype)


def spatial_illum_aug(img: torch.Tensor) -> torch.Tensor:
    """Fast GPU spatially non-uniform illumination field + up to 5 localized Gaussian light blooms."""
    b, _, h, w = img.shape
    dev = img.device
    x = img.float()
    field = torch.empty(b, 1, 4, 4, device=dev).uniform_(-1.0, 0.35).exp()
    field = F.interpolate(field, size=(h, w), mode="bilinear", align_corners=False)
    x = x * field
    # Compute glow at 1/8 resolution (80x80 for 640) then bilinear upsample -> ~4x faster than 1/4
    gh, gw, k = max(h // 8, 8), max(w // 8, 8), 5
    yy = torch.linspace(0, 1, gh, device=dev)[None, None, :, None]
    xx = torch.linspace(0, 1, gw, device=dev)[None, None, None, :]
    on = (torch.rand(b, k, 1, 1, device=dev) < 0.7).float()
    cx, cy = torch.rand(b, k, 1, 1, device=dev), torch.rand(b, k, 1, 1, device=dev) * 0.7
    sg = torch.empty(b, k, 1, 1, device=dev).uniform_(0.02, 0.065)
    amp = torch.empty(b, k, 1, 1, device=dev).uniform_(0.25, 0.9) * on
    glow = amp * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg ** 2))
    ry = cy + torch.empty_like(cy).uniform_(0.05, 0.25)
    stretch = torch.empty_like(sg).uniform_(3.0, 7.0)
    refl = 0.3 * amp * torch.exp(-(xx - cx) ** 2 / (2 * sg ** 2) - (yy - ry) ** 2 / (2 * (sg * stretch) ** 2))
    tint = torch.empty(b, k, 3, device=dev).uniform_(0.65, 1.0)
    g = torch.einsum("bkhw,bkc->bchw", glow + refl, tint)
    g = F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
    return (x + g).clamp(0, 1).to(img.dtype)


def noise_blur_aug(img: torch.Tensor) -> torch.Tensor:
    """General non-weather sensor degradation: 3x3 Gaussian blur (p=0.5) + Poisson-Gaussian shot/read noise."""
    b, c, h, w = img.shape
    dev = img.device
    x = img.float()
    k1 = torch.tensor([1.0, 2.0, 1.0], device=dev)
    kern = ((k1[:, None] * k1[None]) / 16.0).view(1, 1, 3, 3).expand(c, 1, 3, 3)
    blurred = F.conv2d(x, kern, padding=1, groups=c)
    do_blur = (torch.rand(b, 1, 1, 1, device=dev) < 0.5).float()
    x = x * (1 - do_blur) + blurred * do_blur
    shot = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.002, 0.02)
    read = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.005, 0.035)
    noise = torch.randn_like(x) * (x.clamp(0, 1) * shot + read ** 2).sqrt()
    return (x + noise).clamp(0, 1).to(img.dtype)


def fourier_amp_aug(img: torch.Tensor) -> torch.Tensor:
    """Fourier amplitude perturbation (preserves exact phase = exact object boundaries & boxes)."""
    b, _, h, w = img.shape
    dev = img.device
    x = img.float()
    fft = torch.fft.rfft2(x, norm="ortho")
    amp = fft.abs()
    pha = torch.angle(fft)
    if b >= 2:
        perm = torch.randperm(b, device=dev)
        lam = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.5, 1.0)
        amp_mix = lam * amp + (1 - lam) * amp[perm]
    else:
        amp_mix = amp
    # Mild smooth random frequency-gain modulation (low/mid/high bands)
    gain = torch.empty(b, 1, 4, 4, device=dev).uniform_(-0.3, 0.3).exp()
    gain = F.interpolate(gain, size=amp.shape[-2:], mode="bilinear", align_corners=False)
    fft_new = torch.polar(amp_mix * gain, pha)
    out = torch.fft.irfft2(fft_new, s=(h, w), norm="ortho")
    return out.clamp(0, 1).to(img.dtype)


def div_augment(img: torch.Tensor) -> torch.Tensor:
    """Non-weather domain diversification: global photometric + at most ONE per-sample structural perturbation."""
    x = style_jitter(img)
    b, dev = x.shape[0], x.device
    u = torch.rand(b, device=dev)
    out = x.clone()
    for idx, fn in enumerate((spatial_illum_aug, noise_blur_aug, fourier_amp_aug)):
        mask = (u >= idx * 0.25) & (u < (idx + 1) * 0.25)
        if mask.any():
            out[mask] = fn(x[mask])
    return out


def _dual_head_align(p1: dict, p2: dict, k: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Paired cls/box output alignment on both one2many (trains backbone/neck) and one2one (inference head)."""
    cls_losses, box_losses = [], []
    for branch in ("one2many", "one2one"):
        if branch not in p1 or branch not in p2:
            continue
        s1, s2 = p1[branch]["scores"].detach().float(), p2[branch]["scores"].float()
        b1, b2 = p1[branch]["boxes"].detach().float(), p2[branch]["boxes"].float()
        conf1 = torch.sigmoid(s1).max(1).values
        conf2 = torch.sigmoid(s2.detach()).max(1).values
        _, idx = torch.maximum(conf1, conf2).topk(min(k, conf1.shape[1]), dim=1)
        g = lambda t: t.gather(2, idx[:, None].expand(-1, t.shape[1], -1))
        s1_k, s2_k = g(s1), g(s2)
        b1_k, b2_k = g(b1), g(b2)
        c1_k = conf1.gather(1, idx)
        bce = F.binary_cross_entropy_with_logits(s2_k, torch.sigmoid(s1_k), reduction="none").mean(1)
        w_cls = 0.25 + c1_k
        cls_losses.append((bce * w_cls).sum() / w_cls.sum().clamp_min(1e-6))
        fg = (c1_k > 0.15).float() * c1_k
        if fg.sum() > 0:
            bl = F.smooth_l1_loss(b2_k, b1_k, beta=0.5, reduction="none").mean(1)
            box_losses.append((bl * fg).sum() / fg.sum().clamp_min(1e-6))
        else:
            box_losses.append(b2_k.sum() * 0.0)
    z = torch.zeros((), device=next(iter(p2.values()))["scores"].device)
    return (sum(cls_losses) / len(cls_losses) if cls_losses else z,
            sum(box_losses) / len(box_losses) if box_losses else z)


class ConsistModel(DetectionModel):
    cons_weight = 1.0

    def loss(self, batch, preds=None):
        loss, items = super().loss(batch, preds)
        if not self.training or preds is not None:
            return loss, items
        f1, self.tap.feats = self.tap.feats, None
        self.forward(style_jitter(batch["img"]))
        f2, self.tap.feats = self.tap.feats, None
        c = sum(1 - F.cosine_similarity(a.detach().float(), b.float(), dim=1).mean() for a, b in zip(f1, f2)) / len(f1)
        return loss + self.cons_weight * c * batch["img"].shape[0] / loss.numel(), items


def add_cons(model: nn.Module) -> None:
    model.__class__ = ConsistModel
    model.tap = DetectTap()
    model.model[-1].register_forward_pre_hook(model.tap)


class DivDetModel(DetectionModel):
    """Supervised detection on BOTH clean and non-weather diversified views (0.5/0.5) + paired feature & output alignment,
    plus optional Round-12 cls-only StyleNullProj covariance updates and TAL-aligned PAMR-Lite prototype losses."""

    @torch.no_grad()
    def _tal_targets(self, preds_o2m: dict, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        from ultralytics.utils.tal import make_anchors

        crit = self.criterion.one2many
        pred_distri = preds_o2m["boxes"].detach().permute(0, 2, 1).contiguous()
        pred_scores = preds_o2m["scores"].detach().permute(0, 2, 1).contiguous()
        feats = preds_o2m["feats"]
        anchor_points, stride_tensor = make_anchors(feats, crit.stride, 0.5)
        bs = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=crit.device, dtype=pred_scores.dtype) * crit.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = crit.preprocess(targets.to(crit.device), bs, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = crit.bbox_decode(anchor_points, pred_distri)
        target_labels, _, _, fg_mask, _ = crit.assigner(
            pred_scores.sigmoid(),
            (pred_bboxes * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        return fg_mask, target_labels.long()

    def zero_iou_only(self) -> None:
        """Causal ablation helper (partial): disables only LocQual IoU score calibration (iou_alpha=0)."""
        lq = getattr(self.model[-1], "locqual", None)
        if lq is not None:
            lq.zero_iou_only()

    def zero_new_weights(self) -> None:
        """Causal ablation helper: disables newly added inference ops (alpha=0 / zero_out=0 / out_projs=0)."""
        det = self.model[-1]
        sn = getattr(det, "stylenull", None)
        if sn is not None:
            sn.zero_new_weights()
        pm = getattr(det, "pamr", None)
        if pm is not None:
            pm.zero_new_weights()
        lq = getattr(det, "locqual", None)
        if lq is not None:
            lq.zero_new_weights()

    def diag_report(self) -> dict[str, float]:
        out: dict[str, float] = {}
        det = self.model[-1]
        sn = getattr(det, "stylenull", None)
        if sn is not None:
            out.update(sn.diag_report())
        pm = getattr(det, "pamr", None)
        if pm is not None:
            out.update(pm.diag_report())
        lq = getattr(det, "locqual", None)
        if lq is not None:
            out.update(lq.diag_report())
        r14 = getattr(self, "_r14_stats", None)
        if isinstance(r14, dict):
            out.update(r14)
        return out

    def fuse(self, verbose=True, imgsz=640):
        was_fused = self.is_fused()
        super().fuse(verbose=verbose, imgsz=imgsz)
        if not was_fused:
            for attr in ("pamr", "locqual"):
                sub = getattr(self.model[-1], attr, None)
                if sub is not None:
                    for m in sub.modules():
                        if isinstance(m, Conv) and hasattr(m, "bn"):
                            m.conv = fuse_conv_and_bn(m.conv, m.bn)
                            delattr(m, "bn")
                            m.forward = m.forward_fuse
        return self

    def _locqual_iou_loss(self, preds_o2m: dict, batch: dict, lq: "LocQualModule") -> torch.Tensor:
        """Direct class-agnostic max-GT IoU supervision on TAL positives U top-100 confident anchors (FP32)."""
        from ultralytics.utils.metrics import bbox_iou
        from ultralytics.utils.tal import make_anchors

        q_logit = preds_o2m.get("iou_q")
        if q_logit is None:
            return preds_o2m["scores"].sum() * 0.0
        dev = q_logit.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            crit = self.criterion.one2many
            pred_distri = preds_o2m["boxes"].detach().float().permute(0, 2, 1).contiguous()
            pred_scores = preds_o2m["scores"].detach().float().permute(0, 2, 1).contiguous()
            feats = preds_o2m["feats"]
            anchor_points, stride_tensor = make_anchors(feats, crit.stride, 0.5)
            anchor_points = anchor_points.float()
            stride_tensor = stride_tensor.float()
            bs, na, _ = pred_scores.shape
            imgsz = torch.tensor(feats[0].shape[2:], device=dev, dtype=torch.float32) * float(crit.stride[0])
            targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = crit.preprocess(targets.to(dev).float(), bs, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
            pred_bboxes = crit.bbox_decode(anchor_points, pred_distri) * stride_tensor  # (B, Na, 4) xyxy px

            with torch.no_grad():
                _, _, _, fg_mask, _ = crit.assigner(
                    pred_scores.sigmoid(),
                    pred_bboxes,
                    anchor_points * stride_tensor,
                    gt_labels,
                    gt_bboxes,
                    mask_gt,
                )
                # Class-agnostic max IoU against all valid GT boxes in each image
                n_gt = gt_bboxes.shape[1]
                if n_gt > 0:
                    pb_exp = pred_bboxes.unsqueeze(1).expand(bs, n_gt, na, 4)
                    gb_exp = gt_bboxes.unsqueeze(2).expand(bs, n_gt, na, 4)
                    ious = bbox_iou(pb_exp, gb_exp, xywh=False, CIoU=False).squeeze(-1).clamp(0.0, 1.0)
                    ious = ious * mask_gt.float()
                    max_gt_iou = ious.max(dim=1).values  # (B, Na)
                else:
                    max_gt_iou = torch.zeros((bs, na), device=dev, dtype=torch.float32)
                k = min(100, na)
                top_idx = pred_scores.sigmoid().max(dim=-1).values.topk(k, dim=1).indices
                topk_mask = torch.zeros((bs, na), device=dev, dtype=torch.bool)
                topk_mask.scatter_(1, top_idx, True)
                sup_mask = fg_mask.bool() | topk_mask

            ql = q_logit.squeeze(1).float()  # (B, Na)
            if sup_mask.any():
                target_iou = max_gt_iou[sup_mask]
                pred_q = ql[sup_mask]
                loss_iou = F.binary_cross_entropy_with_logits(pred_q, target_iou)
                with torch.no_grad():
                    qp = pred_q.sigmoid()
                    lq._stat_q_mean = float(qp.mean().item())
                    lq._stat_q_mae = float((qp - target_iou).abs().mean().item())
                return loss_iou
            return ql.sum() * 0.0

    def loss(self, batch, preds=None):
        det = self.model[-1]
        pm = getattr(det, "pamr", None)
        sn = getattr(det, "stylenull", None)
        lq = getattr(det, "locqual", None)
        vfm = getattr(self, "_vfm_box", None)
        kd = getattr(self, "_kd_box", None)
        l10_tap = getattr(self, "_l10_tap", None)
        if getattr(self, "_const_o2m", False) and getattr(self, "criterion", None) is not None:
            _lock_const_o2m(self.criterion)
        loss_clean, items = super().loss(batch, preds)
        if getattr(self, "_const_o2m", False) and getattr(self, "criterion", None) is not None:
            _lock_const_o2m(self.criterion)
        if not self.training or preds is not None:
            if pm is not None:
                pm._last_z_hats = None
            if l10_tap is not None:
                l10_tap.feat = None
            return loss_clean, items
        f1, self.tap.feats = self.tap.feats, None
        p1, self.pred_grab.preds = self.pred_grab.preds, None
        s10_1 = None
        if l10_tap is not None:
            s10_1, l10_tap.feat = l10_tap.feat, None
        z1 = None
        if pm is not None:
            z1, pm._last_z_hats = pm._last_z_hats, None
        view = div_or_phys_augment(batch["img"]) if getattr(self, "_div_phys_choice", False) else div_augment(batch["img"])
        z2, s10_2 = None, None
        try:
            loss_div, _ = super().loss({**batch, "img": view})
            f2, self.tap.feats = self.tap.feats, None
            p2, self.pred_grab.preds = self.pred_grab.preds, None
            if l10_tap is not None:
                s10_2, l10_tap.feat = l10_tap.feat, None
            if pm is not None:
                z2, pm._last_z_hats = pm._last_z_hats, None
        finally:
            self.tap.feats = None
            self.pred_grab.preds = None
            if l10_tap is not None:
                l10_tap.feat = None
            if pm is not None:
                pm._last_z_hats = None
            rbox = getattr(self, "rbox", None)
            if rbox is not None:
                rbox.alpha = None
        if sn is not None and f1 is not None and f2 is not None:
            sn.update_cov(f1, f2)
        c_cos = sum(1 - F.cosine_similarity(a.detach().float(), b.float(), dim=1).mean() for a, b in zip(f1, f2)) / len(f1)
        l_cls, l_box = _dual_head_align(p1, p2, k=64) if (p1 is not None and isinstance(p2, dict)) else (0.0, 0.0)
        align = 0.5 * c_cos + 0.25 * l_cls + 0.05 * l_box
        if pm is not None and z1 is not None and z2 is not None and isinstance(p1, dict) and "one2many" in p1:
            fg_mask, target_labels = self._tal_targets(p1["one2many"], batch)
            align = align + pm.compute_loss(z1, z2, fg_mask, target_labels)
        if lq is not None and isinstance(p1, dict) and isinstance(p2, dict) and "one2many" in p1 and "one2many" in p2:
            o2m_w = float(getattr(self.criterion, "o2m", 1.0))
            l_iou_1 = self._locqual_iou_loss(p1["one2many"], batch, lq)
            l_iou_2 = self._locqual_iou_loss(p2["one2many"], batch, lq)
            align = align + 0.5 * o2m_w * (0.5 * l_iou_1 + 0.5 * l_iou_2)
        if vfm is not None and s10_1 is not None and s10_2 is not None and f1 is not None and f2 is not None:
            l_vfm = vfm.compute_loss(batch["img"], s10_1, s10_2, f1[1], f2[1], batch)
            align = align + l_vfm
        if kd is not None and f1 is not None and f2 is not None and isinstance(p1, dict) and isinstance(p2, dict):
            l_kd = kd.compute_loss(batch["img"], f1, f2, p1, p2, batch)
            align = align + l_kd
        total = 0.5 * loss_clean + 0.5 * loss_div + align * batch["img"].shape[0] / loss_clean.numel()
        return total, items


def add_divdet(model: nn.Module) -> None:
    model.__class__ = DivDetModel
    model.tap = DetectTap()
    model.pred_grab = PredGrab()
    model.model[-1].register_forward_pre_hook(model.tap)
    model.model[-1].register_forward_hook(model.pred_grab)


# --- Round 12 (Method B): Cls-only edge-native domain-invariant clusters (StyleNullProj + PAMR-Lite) -------------
class ClsModDetect(Detect):
    """Detect head extension applying cls-only invariance ops (stylenull / pamr) BEFORE cv3 and one2one_cv3.
    Leaves box regression (cv2 / one2one_cv2) 100% untouched, computes x_cls ONCE per forward (preserving YOLO26n's
    one2one detach boundary during training and halving inference overhead), and keeps extra params outside cv3
    so they do not inherit MuSGD's 3x classification-head LR boost."""

    def _cls_transform(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        xc = x
        sn = getattr(self, "stylenull", None)
        if sn is not None:
            xc = sn(xc)
        pm = getattr(self, "pamr", None)
        if pm is not None:
            xc = pm(xc)
        return xc

    def _forward_split(
        self,
        x_box: list[torch.Tensor],
        x_cls: list[torch.Tensor],
        box_head: nn.Module | None = None,
        cls_head: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        if box_head is None or cls_head is None:
            return {}
        bs = x_box[0].shape[0]
        boxes = torch.cat([box_head[i](x_box[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([cls_head[i](x_cls[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return {"boxes": boxes, "scores": scores, "feats": x_box}

    def forward(self, x: list[torch.Tensor]):
        x_cls = self._cls_transform(x)
        preds = self._forward_split(x, x_cls, **self.one2many)
        if getattr(self, "one2one_cv2", None) is not None:
            x_det = [xi.detach() for xi in x] if self.training else x
            xc_det = [ci.detach() for ci in x_cls] if self.training else x_cls
            one2one = self._forward_split(x_det, xc_det, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(preds["one2one" if self.end2end else "one2many"] if "one2one" in preds else preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)


def _ensure_cls_mod_detect(model: nn.Module) -> Detect:
    det = model.model[-1]
    if not isinstance(det, ClsModDetect):
        det.__class__ = ClsModDetect
    return det


class StyleNullProj(nn.Module):
    """Cluster 2'' (DG-DETR DAQS faithful edge port): cls-only paired-view rank-k orthogonal style-nullspace projection.
    Zero learned parameters (pure buffers, immune to Muon), exact step-0 COCO identity (alpha=0 during 3-epoch warmup,
    linearly ramped 0->1 over epochs 3..10), pure FP16 TensorRT 1x1 conv projections, trivial causal check (alpha=0)."""

    def __init__(self, chs: list[int], k: int = 4, warmup_epochs: int = 3, ramp_epochs: int = 8):
        super().__init__()
        self.chs = list(chs)
        self.ks = [min(k, max(1, c // 8)) for c in self.chs]
        self.warmup_epochs = warmup_epochs
        self.ramp_epochs = ramp_epochs
        self.register_buffer("alpha", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("seen", torch.tensor(0, dtype=torch.long))
        for i, (c, ki) in enumerate(zip(self.chs, self.ks)):
            self.register_buffer(f"cov_{i}", torch.zeros(c, c, dtype=torch.float32))
            self.register_buffer(f"u_{i}", torch.zeros(c, ki, dtype=torch.float32))

    @torch.no_grad()
    def update_cov(self, f_clean: list[torch.Tensor], f_div: list[torch.Tensor]) -> None:
        m = 1.0 if int(self.seen.item()) == 0 else 0.02
        for i, (fc, fd) in enumerate(zip(f_clean, f_div)):
            d = fd.detach().float().mean((2, 3)) - fc.detach().float().mean((2, 3))  # (B, C)
            cov_b = (d.t() @ d) / max(d.shape[0], 1)
            getattr(self, f"cov_{i}").lerp_(cov_b, m)
        self.seen.add_(1)

    @torch.no_grad()
    def update_basis(self) -> None:
        if int(self.seen.item()) == 0:
            return
        for i, ki in enumerate(self.ks):
            cov = getattr(self, f"cov_{i}").float()
            cov = 0.5 * (cov + cov.t())
            evals, evecs = torch.linalg.eigh(cov)
            u_new = evecs[:, -ki:].contiguous()
            u_buf = getattr(self, f"u_{i}")
            if u_buf.abs().sum() > 0:
                flip = (u_buf.float() * u_new).sum(dim=0) < 0
                if flip.any():
                    u_new[:, flip] *= -1.0
            u_buf.copy_(u_new.to(u_buf.dtype))

    @torch.no_grad()
    def set_epoch(self, epoch: int) -> None:
        if epoch < self.warmup_epochs:
            val = 0.0
        else:
            val = min(1.0, float(epoch - self.warmup_epochs + 1) / float(self.ramp_epochs))
        self.alpha.fill_(val)

    @torch.no_grad()
    def zero_new_weights(self) -> None:
        self.alpha.zero_()

    @torch.no_grad()
    def sync_to(self, other: "StyleNullProj") -> None:
        other.alpha.copy_(self.alpha)
        other.seen.copy_(self.seen)
        for i in range(len(self.chs)):
            getattr(other, f"cov_{i}").copy_(getattr(self, f"cov_{i}"))
            getattr(other, f"u_{i}").copy_(getattr(self, f"u_{i}"))

    @torch.no_grad()
    def diag_report(self) -> dict[str, float]:
        out = {"sn_alpha": float(self.alpha.item()), "sn_seen": float(self.seen.item())}
        max_err, var_ratios = 0.0, []
        for i, ki in enumerate(self.ks):
            u = getattr(self, f"u_{i}").float()
            if u.abs().sum() > 0:
                eye = torch.eye(ki, device=u.device, dtype=torch.float32)
                max_err = max(max_err, float((u.t() @ u - eye).abs().max().item()))
            cov = getattr(self, f"cov_{i}").float()
            tr = float(torch.trace(cov).item())
            if tr > 1e-8:
                evals = torch.linalg.eigvalsh(0.5 * (cov + cov.t()))
                var_ratios.append(float(evals[-ki:].clamp_min(0).sum().item() / tr))
        out["sn_ortho_err"] = max_err
        if var_ratios:
            out["sn_top4_var"] = sum(var_ratios) / len(var_ratios)
        return out

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        a = self.alpha.to(feats[0].dtype)
        out = []
        for i, x in enumerate(feats):
            u = getattr(self, f"u_{i}").to(x.dtype)  # (C, k)
            proj = F.conv2d(F.conv2d(x, u.t()[:, :, None, None]), u[:, :, None, None])
            out.append(x - a * proj)
        return out


def add_stylenull(model: nn.Module) -> None:
    """Cluster 2'': cls-only paired-view rank-4 orthogonal style-nullspace projection on Detect P3/P4/P5."""
    det = _ensure_cls_mod_detect(model)
    dev = next(det.parameters()).device
    chs = [det.cv2[i][0].conv.in_channels for i in range(det.nl)]
    det.stylenull = StyleNullProj(chs, k=4, warmup_epochs=3, ramp_epochs=8).to(dev)


class PAMRLite(nn.Module):
    """Cluster 3'' (MR-DCoT edge port): cls-only magnitude-invariant EMA-prototype manifold rectifier.
    Uses EMA prototype buffers (immune to Muon), exact TAL one2many foreground/background targets, post-BN L2 norm
    (FP16-safe), constant tau=10 (no 0-D SGD decay), and zero-init 4-D out_proj (exact step-0 COCO identity).
    With loss_only=True, out_projs stay frozen at 0 (stock inference graph) as a mandatory causal loss-only control."""

    def __init__(self, chs: list[int], nc: int, d_p: int = 64, tau: float = 10.0, loss_only: bool = False):
        super().__init__()
        self.chs = list(chs)
        self.nc = int(nc)
        self.k = self.nc + 1  # nc foreground classes + 1 background anchor
        self.d_p = int(d_p)
        self.tau = float(tau)
        self.loss_only = bool(loss_only)
        self.in_projs = nn.ModuleList([Conv(c, self.d_p, 1, 1, act=False) for c in self.chs])
        self.out_projs = nn.ModuleList([nn.Conv2d(self.d_p, c, 1, 1, bias=False) for c in self.chs])
        for op in self.out_projs:
            nn.init.zeros_(op.weight)
            if self.loss_only:
                op.weight.requires_grad_(False)
        self.register_buffer("protos", torch.zeros(self.k, self.d_p, dtype=torch.float32))
        self.register_buffer("proto_mask", torch.full((self.k,), -1e4, dtype=torch.float32))
        self.register_buffer("proto_seen", torch.zeros(self.k, dtype=torch.long))
        self._last_z_hats: list[torch.Tensor] | None = None

    @torch.no_grad()
    def zero_new_weights(self) -> None:
        for op in self.out_projs:
            op.weight.zero_()

    @torch.no_grad()
    def sync_to(self, other: "PAMRLite") -> None:
        other.protos.copy_(self.protos)
        other.proto_mask.copy_(self.proto_mask)
        other.proto_seen.copy_(self.proto_seen)

    @torch.no_grad()
    def diag_report(self) -> dict[str, float]:
        active = self.proto_seen > 0
        out = {
            "pm_active": float(active.sum().item()),
            "pm_out_rms": sum(float(op.weight.detach().float().pow(2).mean().sqrt()) for op in self.out_projs) / len(self.out_projs),
        }
        if active.sum() >= 2:
            p = self.protos[active].float()
            gram = p @ p.t()
            eye = torch.eye(gram.shape[0], device=gram.device)
            off = (gram - eye).abs()
            out["pm_proto_offcos"] = float(off.sum() / max(gram.shape[0] * (gram.shape[0] - 1), 1))
        return out

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.loss_only and not self.training:
            return feats
        z_hats = []
        outs = []
        p_hat = (self.protos.clone() if self.training else self.protos).to(feats[0].dtype)
        mask = (self.proto_mask.clone() if self.training else self.proto_mask).to(feats[0].dtype).view(1, self.k, 1, 1)
        for i, x in enumerate(feats):
            z = self.in_projs[i](x)
            z_hat = z * torch.rsqrt((z * z).sum(dim=1, keepdim=True) + 1e-4)
            if self.training:
                z_hats.append(z_hat)
            if self.loss_only:
                outs.append(x)
            else:
                logits = F.conv2d(z_hat, p_hat[:, :, None, None]) * self.tau + mask
                theta = torch.softmax(logits, dim=1)
                m_proto = F.conv2d(theta, p_hat.t()[:, :, None, None])
                disp = m_proto - z_hat
                outs.append(x + self.out_projs[i](disp))
        self._last_z_hats = z_hats if self.training else None
        return outs

    def compute_loss(
        self,
        z1_list: list[torch.Tensor],
        z2_list: list[torch.Tensor],
        fg_mask: torch.Tensor,
        target_labels: torch.Tensor,
    ) -> torch.Tensor:
        z1 = torch.cat([z.flatten(2) for z in z1_list], dim=2).transpose(1, 2).float()  # (B, N, d_p)
        z2 = torch.cat([z.flatten(2) for z in z2_list], dim=2).transpose(1, 2).float()  # (B, N, d_p)
        dev = z1.device
        zero = z1.sum() * 0.0

        # Sample up to 256 background anchors per batch for balanced EMA update & bg loss
        bg_coords = torch.nonzero(~fg_mask, as_tuple=False)
        if bg_coords.shape[0] > 256:
            perm = torch.randperm(bg_coords.shape[0], device=dev)[:256]
            bg_coords = bg_coords[perm]

        # 1. EMA prototype updates strictly from clean view (detached, immune to Muon)
        with torch.no_grad():
            z1_det = z1.detach()
            if fg_mask.any():
                fg_z = z1_det[fg_mask]
                fg_y = target_labels[fg_mask]
                for c in torch.unique(fg_y).tolist():
                    if 0 <= c < self.nc:
                        mean_c = F.normalize(fg_z[fg_y == c].mean(dim=0, keepdim=True), dim=1, eps=1e-6).squeeze(0)
                        mom = 1.0 if int(self.proto_seen[c].item()) == 0 else 0.05
                        updated = F.normalize((1.0 - mom) * self.protos[c] + mom * mean_c, dim=0, eps=1e-6)
                        self.protos[c].copy_(updated)
                        self.proto_mask[c] = 0.0
                        self.proto_seen[c] += 1
            if bg_coords.shape[0] > 0:
                bg_z = z1_det[bg_coords[:, 0], bg_coords[:, 1]]
                mean_bg = F.normalize(bg_z.mean(dim=0, keepdim=True), dim=1, eps=1e-6).squeeze(0)
                mom = 1.0 if int(self.proto_seen[self.nc].item()) == 0 else 0.05
                updated = F.normalize((1.0 - mom) * self.protos[self.nc] + mom * mean_bg, dim=0, eps=1e-6)
                self.protos[self.nc].copy_(updated)
                self.proto_mask[self.nc] = 0.0
                self.proto_seen[self.nc] += 1

        # 2. Prototype-anchored manifold regression & inter-class separation losses
        p_all = self.protos.detach()
        seen_mask = self.proto_seen > 0
        valid_fg = fg_mask & (self.proto_seen[target_labels.clamp(0, self.nc - 1)] > 0)
        l_anchor_fg, l_rect_fg, l_sep = zero, zero, zero
        if valid_fg.any():
            z1_fg = z1[valid_fg]
            z2_fg = z2[valid_fg]
            y_fg = target_labels[valid_fg]
            p_y = p_all[y_fg]
            l_anchor_fg = F.relu(1.0 - (z1_fg * p_y).sum(dim=-1) - 0.15).mean()
            l_rect_fg = F.relu(1.0 - (z2_fg * p_y).sum(dim=-1) - 0.15).mean()
            if int(seen_mask.sum().item()) >= 2:
                cos_all = z1_fg @ p_all.t()  # (M, K)
                invalid = (~seen_mask).unsqueeze(0).expand_as(cos_all).clone()
                invalid.scatter_(1, y_fg.unsqueeze(1), True)
                cos_other = cos_all.masked_fill(invalid, -2.0)
                l_sep = F.relu(cos_other.max(dim=-1).values - 0.30).mean()

        l_bg = zero
        if bg_coords.shape[0] > 0 and bool(seen_mask[self.nc].item()):
            z1_bg = z1[bg_coords[:, 0], bg_coords[:, 1]]
            z2_bg = z2[bg_coords[:, 0], bg_coords[:, 1]]
            p_bg = p_all[self.nc]
            l_bg = (
                F.relu(1.0 - (z1_bg * p_bg).sum(dim=-1) - 0.25).mean()
                + 0.5 * F.relu(1.0 - (z2_bg * p_bg).sum(dim=-1) - 0.25).mean()
            )

        return 0.20 * (0.5 * l_anchor_fg + 0.5 * l_rect_fg + 0.25 * l_bg + 0.25 * l_sep)


def add_pamrlite(model: nn.Module) -> None:
    """Cluster 3'': cls-only magnitude-invariant EMA-prototype manifold rectifier on Detect P3/P4/P5."""
    det = _ensure_cls_mod_detect(model)
    dev = next(det.parameters()).device
    chs = [det.cv2[i][0].conv.in_channels for i in range(det.nl)]
    det.pamr = PAMRLite(chs, nc=det.nc, d_p=64, tau=10.0, loss_only=False).to(dev)


def add_pamrloss(model: nn.Module) -> None:
    """Causal loss-only control for PAMR-Lite: identical TAL prototype losses, out_proj frozen at 0 (stock inference)."""
    det = _ensure_cls_mod_detect(model)
    dev = next(det.parameters()).device
    chs = [det.cv2[i][0].conv.in_channels for i in range(det.nl)]
    det.pamr = PAMRLite(chs, nc=det.nc, d_p=64, tau=10.0, loss_only=True).to(dev)


def on_r12_epoch_start(tr) -> None:
    """Updates epoch-scheduled buffers (StyleNullProj / LocQual / DinoV2KD / const_o2m) on model and EMA."""
    m = unwrap_model(tr.model)
    det = m.model[-1]
    ema_det = tr.ema.ema.model[-1] if (getattr(tr, "ema", None) is not None and tr.ema.enabled) else None
    sn = getattr(det, "stylenull", None)
    if sn is not None:
        sn.set_epoch(tr.epoch)
        if ema_det is not None and hasattr(ema_det, "stylenull"):
            ema_det.stylenull.set_epoch(tr.epoch)
    lq = getattr(det, "locqual", None)
    if lq is not None:
        lq.set_epoch(tr.epoch)
        if ema_det is not None and hasattr(ema_det, "locqual"):
            ema_det.locqual.set_epoch(tr.epoch)
    vfm = getattr(m, "_vfm_box", None)
    if vfm is not None:
        vfm.set_epoch(tr.epoch)
    kd = getattr(m, "_kd_box", None)
    if kd is not None:
        kd.set_epoch(tr.epoch)
    if getattr(m, "_const_o2m", False) and getattr(m, "criterion", None) is not None:
        _lock_const_o2m(m.criterion)


def on_r12_epoch_end(tr) -> None:
    """Updates StyleNullProj eigenvectors and exact-copies non-EMA buffers & Round-14 stats to ModelEMA."""
    m = unwrap_model(tr.model)
    det = m.model[-1]
    ema_m = tr.ema.ema if (getattr(tr, "ema", None) is not None and tr.ema.enabled) else None
    ema_det = ema_m.model[-1] if ema_m is not None else None
    sn = getattr(det, "stylenull", None)
    if sn is not None:
        sn.update_basis()
        if ema_det is not None and hasattr(ema_det, "stylenull"):
            sn.sync_to(ema_det.stylenull)
    pm = getattr(det, "pamr", None)
    if pm is not None and ema_det is not None and hasattr(ema_det, "pamr"):
        pm.sync_to(ema_det.pamr)
    lq = getattr(det, "locqual", None)
    if lq is not None and ema_det is not None and hasattr(ema_det, "locqual"):
        lq.sync_to(ema_det.locqual)
    r14: dict[str, float] = {}
    if getattr(m, "criterion", None) is not None and hasattr(m.criterion, "o2m"):
        r14["o2m"] = float(m.criterion.o2m)
    vfm = getattr(m, "_vfm_box", None)
    if vfm is not None:
        r14.update(vfm.diag_report())
    kd = getattr(m, "_kd_box", None)
    if kd is not None:
        r14.update(kd.diag_report())
    if r14:
        m._r14_stats = dict(r14)
        if ema_m is not None:
            ema_m._r14_stats = dict(r14)


# --- Round 13: 3+1 Recent Single-DGOD Baselines (DivAlign, PhysAug, WaveNP) & Proposed LocQual Cluster ------------
def add_stock(model: nn.Module) -> None:
    """No-op mod so stock baseline runs through the exact same ModTrainer / BN setup."""
    return None


def divalign_augment(img: torch.Tensor) -> torch.Tensor:
    """Faithful CVPR 2024 DivAlign (2405.14497 §3.2.1) non-weather ImageNet-C + Fourier corruption pool.
    Distinct from div_augment: no spatial spotlight blooms, no cross-image Fourier amplitude mixing."""
    b, c, h, w = img.shape
    dev, dt = img.device, img.dtype
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x = img.float()
        out = x.clone()
        grp = torch.randint(0, 4, (b,), device=dev)

        # Group 0: Blur (Gaussian, directional motion, defocus avg-pool)
        m0 = grp == 0
        if m0.any():
            sub = x[m0]
            kind = int(torch.randint(0, 3, (1,)).item())
            if kind == 0:  # Gaussian separable 5x5
                sig = float(torch.empty(()).uniform_(0.6, 2.0).item())
                t = torch.arange(-2, 3, device=dev, dtype=torch.float32)
                k1 = torch.exp(-0.5 * (t / sig) ** 2)
                k1 = k1 / k1.sum()
                sub = F.conv2d(sub, k1.view(1, 1, 1, 5).expand(c, 1, 1, 5), padding=(0, 2), groups=c)
                sub = F.conv2d(sub, k1.view(1, 1, 5, 1).expand(c, 1, 5, 1), padding=(2, 0), groups=c)
            elif kind == 1:  # Motion blur (5 or 7 px H/V/diag)
                k = 5 if torch.rand(()) < 0.5 else 7
                ker = torch.zeros((k, k), device=dev, dtype=torch.float32)
                d = int(torch.randint(0, 4, (1,)).item())
                if d == 0:
                    ker[k // 2, :] = 1.0 / k
                elif d == 1:
                    ker[:, k // 2] = 1.0 / k
                elif d == 2:
                    ker[torch.arange(k), torch.arange(k)] = 1.0 / k
                else:
                    ker[torch.arange(k), torch.arange(k - 1, -1, -1)] = 1.0 / k
                sub = F.conv2d(sub, ker.view(1, 1, k, k).expand(c, 1, k, k), padding=k // 2, groups=c)
            else:  # Defocus box blur
                k = 3 if torch.rand(()) < 0.5 else 5
                sub = F.avg_pool2d(sub, k, stride=1, padding=k // 2)
            out[m0] = sub.clamp(0.0, 1.0)

        # Group 1: Noise (Gaussian, shot, impulse, speckle)
        m1 = grp == 1
        if m1.any():
            sub = x[m1]
            kind = int(torch.randint(0, 4, (1,)).item())
            if kind == 0:
                s = torch.empty((sub.shape[0], 1, 1, 1), device=dev).uniform_(0.03, 0.12)
                sub = sub + torch.randn_like(sub) * s
            elif kind == 1:  # Shot-like heteroscedastic noise
                s = torch.empty((sub.shape[0], 1, 1, 1), device=dev).uniform_(0.04, 0.14)
                sub = sub + torch.randn_like(sub) * (sub.clamp_min(1e-4).sqrt() * s)
            elif kind == 2:  # Impulse (salt & pepper)
                p = float(torch.empty(()).uniform_(0.01, 0.04).item())
                u = torch.rand_like(sub)
                sub = torch.where(u < p * 0.5, torch.zeros_like(sub), torch.where(u > 1.0 - p * 0.5, torch.ones_like(sub), sub))
            else:  # Speckle
                s = torch.empty((sub.shape[0], 1, 1, 1), device=dev).uniform_(0.05, 0.18)
                sub = sub + sub * torch.randn_like(sub) * s
            out[m1] = sub.clamp(0.0, 1.0)

        # Group 2: Digital (brightness, contrast, saturation, pixelate)
        m2 = grp == 2
        if m2.any():
            sub = x[m2]
            nb = sub.shape[0]
            kind = int(torch.randint(0, 4, (1,)).item())
            if kind == 0:
                sub = sub + torch.empty((nb, 1, 1, 1), device=dev).uniform_(-0.25, 0.25)
            elif kind == 1:
                mean = sub.mean((2, 3), keepdim=True)
                sc = torch.empty((nb, 1, 1, 1), device=dev).uniform_(0.4, 1.6)
                sub = mean + (sub - mean) * sc
            elif kind == 2:
                gray = sub.mean(1, keepdim=True)
                sc = torch.empty((nb, 1, 1, 1), device=dev).uniform_(0.3, 1.7)
                sub = gray + (sub - gray) * sc
            else:
                f = float(torch.empty(()).uniform_(0.25, 0.5).item())
                sh, sw = max(8, int(h * f)), max(8, int(w * f))
                sub = F.interpolate(F.interpolate(sub, (sh, sw), mode="nearest"), (h, w), mode="nearest")
            out[m2] = sub.clamp(0.0, 1.0)

        # Group 3: Fourier (phase scaling or high-pass filter, DivAlign §3.2.1)
        m3 = grp == 3
        if m3.any():
            sub = x[m3]
            if torch.rand(()) < 0.5:
                fft = torch.fft.rfft2(sub.float(), norm="ortho")
                amp = fft.abs()
                pha = torch.angle(fft) * torch.empty((sub.shape[0], 1, 1, 1), device=dev).uniform_(0.85, 1.15)
                sub = torch.fft.irfft2(torch.polar(amp, pha), s=(h, w), norm="ortho")
            else:
                hp = sub - F.avg_pool2d(sub, 7, stride=1, padding=3)
                sub = 0.7 * sub + 0.3 * (hp + 0.5)
            out[m3] = sub.clamp(0.0, 1.0)

    return out.to(dt)


class DivAlignModel(DetectionModel):
    """Recent Baseline 1: DivAlign (CVPR 2024, 2405.14497) — non-weather diversification + cross-view cls KL & box L2
    alignment on the detection head (scaled by criterion.o2m; no feature cosine; 0 inference overhead)."""

    def loss(self, batch, preds=None):
        loss_clean, items = super().loss(batch, preds)
        if not self.training or preds is not None:
            return loss_clean, items
        p1, self.pred_grab.preds = self.pred_grab.preds, None
        view = divalign_augment(batch["img"])
        try:
            loss_div, _ = super().loss({**batch, "img": view})
            p2, self.pred_grab.preds = self.pred_grab.preds, None
        finally:
            self.pred_grab.preds = None
        l_cal = torch.zeros((), device=loss_clean.device)
        l_loc = torch.zeros((), device=loss_clean.device)
        if isinstance(p1, dict) and isinstance(p2, dict) and "one2many" in p1 and "one2many" in p2:
            s1, s2 = p1["one2many"]["scores"].detach().float(), p2["one2many"]["scores"].float()
            b1, b2 = p1["one2many"]["boxes"].detach().float(), p2["one2many"]["boxes"].float()
            conf1 = torch.sigmoid(s1).max(1).values
            conf2 = torch.sigmoid(s2.detach()).max(1).values
            _, idx = torch.maximum(conf1, conf2).topk(min(64, conf1.shape[1]), dim=1)
            g = lambda t: t.gather(2, idx[:, None].expand(-1, t.shape[1], -1))
            s1_k, s2_k = g(s1), g(s2)
            b1_k, b2_k = g(b1), g(b2)
            c1_k = conf1.gather(1, idx)
            p_t = torch.sigmoid(s1_k).clamp(1e-5, 1.0 - 1e-5)
            p_s = torch.sigmoid(s2_k).clamp(1e-5, 1.0 - 1e-5)
            kl = (p_t * (p_t.log() - p_s.log()) + (1.0 - p_t) * ((1.0 - p_t).log() - (1.0 - p_s).log())).mean(1)
            w_cls = 0.25 + c1_k
            l_cal = (kl * w_cls).sum() / w_cls.sum().clamp_min(1e-6)
            fg = (c1_k > 0.15).float() * c1_k
            if fg.sum() > 0:
                l_loc = (F.mse_loss(b2_k, b1_k, reduction="none").mean(1) * fg).sum() / fg.sum().clamp_min(1e-6)
        o2m_w = 1.0 if getattr(self, "_divalign_unscaled", False) else float(getattr(self.criterion, "o2m", 1.0))
        align = o2m_w * (0.25 * l_cal + 0.05 * l_loc)
        total = 0.5 * loss_clean + 0.5 * loss_div + align * batch["img"].shape[0] / loss_clean.numel()
        return total, items


def add_divalign(model: nn.Module) -> None:
    model.__class__ = DivAlignModel
    model.pred_grab = PredGrab()
    model.model[-1].register_forward_hook(model.pred_grab)


def physaug_augment(img: torch.Tensor) -> torch.Tensor:
    """Faithful PyTorch-vectorized port of official PhysAug_L (AAAI 2025, 2412.11807, startracker0/PhysAug):
    (1) Global non-uniform illumination via 3x3 Gaussian-perturbed kernel + abs + per-channel min-max norm;
    (2) Particle-induced local occlusion via L2-normalized planar Fourier wave with 2D Gaussian spatial decay (0.2);
    (3) Atmospheric light offset L = 10^U(-3,-1) * (1 - exp(-U(0,10))) in [0,1] scale."""
    b, c, h, w = img.shape
    dev, dt = img.device, img.dtype
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x = img.float()
        # 1. Global non-uniform illumination filter (sigma ~ U(0, 4), 3x3 delta + sigma * N(0,1), shared across RGB)
        sigma = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.0, 4.0)
        delta = torch.zeros((1, 1, 3, 3), device=dev)
        delta[:, :, 1, 1] = 1.0
        ker = sigma * torch.randn((b, 1, 3, 3), device=dev) + delta  # (B, 1, 3, 3)
        # Grouped conv over B*C channels with per-image 3x3 kernel repeated for R,G,B
        ker_bc = ker.expand(b, c, 3, 3).reshape(b * c, 1, 3, 3)
        xf = F.conv2d(x.reshape(1, b * c, h, w), ker_bc, padding=1, groups=b * c).reshape(b, c, h, w).abs()
        mn = xf.amin(dim=(2, 3), keepdim=True)
        mx = xf.amax(dim=(2, 3), keepdim=True)
        xf = ((xf - mn) / (mx - mn + 1e-5)).clamp(0.0, 1.0)

        # 2. Planar Fourier wave local occlusion (groups=1..S, phases in [-pi, 0], Exp(mean=0.2), Gaussian decay=0.2)
        s_grid = max(h, w)
        ys = torch.linspace(-h / 2.0, h / 2.0, h, device=dev)
        xs = torch.linspace(-w / 2.0, w / 2.0, w, device=dev)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
        freqs = torch.randint(1, s_grid + 1, (b, c, 1, 1), device=dev, dtype=torch.float32) / float(s_grid)
        phases = -torch.pi * (torch.randint(0, 448, (b, c, 1, 1), device=dev, dtype=torch.float32) / 447.0)
        # Exponential(rate=5.0) => mean=0.2 (matching np.random.exponential(1 / mean_str) with mean_str=5)
        u_exp = torch.empty((b, c, 1, 1), device=dev).uniform_(1e-6, 1.0)
        strengths = -0.2 * u_exp.log()
        waves = torch.sin(
            2.0 * torch.pi * freqs * (yy[None, None] * torch.cos(phases) + xx[None, None] * torch.sin(phases))
            - torch.pi / 4.0
        )
        waves = waves / waves.flatten(2).norm(dim=-1, keepdim=True).view(b, c, 1, 1).clamp_min(1e-6)
        aug = strengths * (float(s_grid) / 32.0) * waves

        # 2D Gaussian spatial decay around random center (decay = 0.2)
        cy = torch.randint(0, max(1, h - 13), (b, 1, 1, 1), device=dev, dtype=torch.float32)
        cx = torch.randint(0, max(1, w - 13), (b, 1, 1, 1), device=dev, dtype=torch.float32)
        gy = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h, 1) - cy
        gx = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, 1, w) - cx
        sy, sx = max(1.0, h / 6.0), max(1.0, w / 6.0)
        g = torch.exp(-(gy * gy / (2.0 * sy * sy) + gx * gx / (2.0 * sx * sx)))
        g_min = g.amin(dim=(2, 3), keepdim=True)
        g_max = g.amax(dim=(2, 3), keepdim=True)
        g = (g - g_min) / (g_max - g_min + 1e-6)
        aug = aug * (0.8 + 0.2 * g)
        out = (xf + aug).clamp(0.0, 1.0)

        # 3. Atmospheric light offset L = 10^U(-3, -1) * (1 - exp(-U(0, 10)))
        l_inf = torch.pow(10.0, torch.empty((b, 1, 1, 1), device=dev).uniform_(-3.0, -1.0))
        d_atm = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.0, 10.0)
        l_atm = l_inf * (1.0 - torch.exp(-d_atm))
        out = (out + l_atm).clamp(0.0, 1.0)
    return out.to(dt)


class PhysAugModel(DetectionModel):
    """Recent Baseline 2: PhysAug (AAAI 2025, 2412.11807) — applies PhysAug_L to 50% of images per batch
    (single forward pass, zero loss changes, 0 inference overhead)."""

    def loss(self, batch, preds=None):
        if not self.training or preds is not None:
            return super().loss(batch, preds)
        img = batch["img"]
        mask = torch.rand(img.shape[0], device=img.device) < 0.5
        if mask.any():
            img_aug = img.clone()
            img_aug[mask] = physaug_augment(img[mask])
            return super().loss({**batch, "img": img_aug}, preds)
        return super().loss(batch, preds)


def add_physaug(model: nn.Module) -> None:
    model.__class__ = PhysAugModel


class WaveNPHook:
    """Recent Baseline 3: WaveNP (DG-DETR, Nov 2025, 2504.19574 §3.2) — training-only Haar DWT on shallow backbone
    features (L2, L4) -> Normalization Perturbation (std=0.75, p=0.5) on LL sub-band only -> IDWT. Zero inference cost."""

    def __init__(self, p: float = 0.5, std: float = 0.75):
        self.p, self.std = p, std

    def __call__(self, module, inputs, out):
        if not module.training:
            return None
        b, c, h, w = out.shape
        mask = torch.rand(b, device=out.device) < self.p
        if not mask.any():
            return None
        with torch.amp.autocast(device_type=out.device.type, enabled=False):
            x = out[mask].float()
            pad_h, pad_w = h % 2, w % 2
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            x00 = x[:, :, 0::2, 0::2]
            x01 = x[:, :, 0::2, 1::2]
            x10 = x[:, :, 1::2, 0::2]
            x11 = x[:, :, 1::2, 1::2]
            ll = 0.5 * (x00 + x01 + x10 + x11)
            lh = 0.5 * (x00 + x01 - x10 - x11)
            hl = 0.5 * (x00 - x01 + x10 - x11)
            hh = 0.5 * (x00 - x01 - x10 + x11)
            mu = ll.mean((2, 3), keepdim=True).detach()
            a = 1.0 + self.std * torch.randn_like(mu)
            beta = 1.0 + self.std * torch.randn_like(mu)
            ll_hat = a * ll + (beta - a) * mu
            y00 = 0.5 * (ll_hat + lh + hl + hh)
            y01 = 0.5 * (ll_hat + lh - hl - hh)
            y10 = 0.5 * (ll_hat - lh + hl - hh)
            y11 = 0.5 * (ll_hat - lh - hl + hh)
            y = torch.empty_like(x)
            y[:, :, 0::2, 0::2] = y00
            y[:, :, 0::2, 1::2] = y01
            y[:, :, 1::2, 0::2] = y10
            y[:, :, 1::2, 1::2] = y11
            if pad_h or pad_w:
                y = y[:, :, :h, :w]
        res = out.clone()
        res[mask] = y.to(out.dtype)
        return res


def add_wavenp(model: nn.Module) -> None:
    for i in (2, 4):  # Stage 1 (L2, 64ch) and Stage 2 (L4, 128ch) of YOLO26n backbone
        model.model[i].register_forward_hook(WaveNPHook(p=0.5, std=0.75))


# --- Proposed New-Approach Cluster: LocQual (StripBoxCtx + IoUQualHead on YOLO26n L23 Detect) ---------------------
class StripBoxCtx(nn.Module):
    """Axis-aligned directional strip-context residual widening YOLO26n's 16-ch reg_max=1 box head.
    Zero-initialized final 1x1 conv (kept in non-Muon SGD group) preserves exact step-0 COCO identity."""

    def __init__(self, c_in: int, c_box: int = 16, c_mid: int = 32):
        super().__init__()
        self.in_conv = Conv(c_in, c_mid, 1)
        self.dw_h = Conv(c_mid, c_mid, k=(1, 7), p=(0, 3), g=c_mid, act=False)
        self.dw_v = Conv(c_mid, c_mid, k=(7, 1), p=(3, 0), g=c_mid, act=False)
        self.act = nn.SiLU(inplace=True)
        self.zero_out = nn.Conv2d(c_mid, c_box, 1)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def forward(self, x: torch.Tensor, b_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_conv(x)
        u = self.act(self.dw_h(h) + self.dw_v(h))
        return b_feat + self.zero_out(u), u


class IoUQualHead(nn.Module):
    """Lightweight IoU-quality predictor reading [box_feat, strip_ctx, detached cls_feat] -> 1 logit/anchor."""

    def __init__(self, c_in: int, c_mid: int = 32):
        super().__init__()
        self.dw = Conv(c_in, c_in, 3, g=c_in)
        self.pw = Conv(c_in, c_mid, 1)
        self.pred = nn.Conv2d(c_mid, 1, 1)
        nn.init.zeros_(self.pred.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pred(self.pw(self.dw(x)))


class LocQualModule(nn.Module):
    """Box-quality & localization calibration module on L23 Detect (outside cv3 so no 3x lr boost).
    - StripBoxCtx widens the 16-ch cv2 box head with horizontal/vertical 1x7+7x1 boundary context.
    - IoUQualHead predicts per-anchor localization IoU quality supervised directly by class-agnostic max-GT IoU.
    - Safe multiplicative score fusion p_cls * sigmoid(q)^alpha (alpha=0 at step 0 -> 0.35 after warmup)."""

    def __init__(
        self,
        chs: list[int],
        c_box: int,
        c_cls: int,
        c_mid: int = 32,
        target_alpha: float = 0.35,
        warmup_epochs: int = 3,
        ramp_epochs: int = 6,
    ):
        super().__init__()
        self.target_alpha = float(target_alpha)
        self.warmup_epochs = int(warmup_epochs)
        self.ramp_epochs = int(ramp_epochs)
        self.register_buffer("iou_alpha", torch.tensor(0.0, dtype=torch.float32))
        self.strip_ctx = nn.ModuleList(StripBoxCtx(c, c_box=c_box, c_mid=c_mid) for c in chs)
        self.iou_heads = nn.ModuleList(IoUQualHead(c_box + c_mid + c_cls, c_mid=c_mid) for _ in chs)
        self._stat_q_mean = 0.0
        self._stat_q_mae = 0.0

    @torch.no_grad()
    def set_epoch(self, epoch: int) -> None:
        if epoch < self.warmup_epochs:
            a = 0.0
        else:
            frac = min(1.0, float(epoch - self.warmup_epochs + 1) / max(1.0, float(self.ramp_epochs)))
            a = self.target_alpha * frac
        self.iou_alpha.fill_(a)

    @torch.no_grad()
    def sync_to(self, other: "LocQualModule") -> None:
        other.iou_alpha.copy_(self.iou_alpha)
        other._stat_q_mean = self._stat_q_mean
        other._stat_q_mae = self._stat_q_mae

    @torch.no_grad()
    def zero_iou_only(self) -> None:
        self.iou_alpha.zero_()

    @torch.no_grad()
    def zero_new_weights(self) -> None:
        self.iou_alpha.zero_()
        for blk in self.strip_ctx:
            blk.zero_out.weight.zero_()
            blk.zero_out.bias.zero_()

    @torch.no_grad()
    def diag_report(self) -> dict[str, float]:
        rms = sum(float(blk.zero_out.weight.float().pow(2).mean().sqrt().item()) for blk in self.strip_ctx) / len(
            self.strip_ctx
        )
        return {
            "lq_alpha": float(self.iou_alpha.item()),
            "lq_box_rms": rms,
            "lq_q_mean": float(self._stat_q_mean),
            "lq_q_mae": float(self._stat_q_mae),
        }


class LocQualDetect(Detect):
    """Detect head extension integrating StripBoxCtx + IoUQualHead on the evaluated one2many branch."""

    def _forward_locqual(
        self, x: list[torch.Tensor], box_head: nn.Module | None = None, cls_head: nn.Module | None = None
    ) -> dict[str, torch.Tensor]:
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        lq: LocQualModule = self.locqual
        boxes_l, scores_l, iou_l = [], [], []
        for i in range(self.nl):
            b_feat = box_head[i][1](box_head[i][0](x[i]))
            c_feat = cls_head[i][1](cls_head[i][0](x[i]))
            b_tilde, u = lq.strip_ctx[i](x[i], b_feat)
            boxes_l.append(box_head[i][2](b_tilde).view(bs, 4 * self.reg_max, -1))
            scores_l.append(cls_head[i][2](c_feat).view(bs, self.nc, -1))
            q_in = torch.cat((b_tilde, u, c_feat.detach()), dim=1)
            iou_l.append(lq.iou_heads[i](q_in).view(bs, 1, -1))
        return {
            "boxes": torch.cat(boxes_l, dim=-1),
            "scores": torch.cat(scores_l, dim=-1),
            "iou_q": torch.cat(iou_l, dim=-1),
            "feats": x,
        }

    def forward(self, x: list[torch.Tensor]):
        preds = self._forward_locqual(x, **self.one2many)
        if getattr(self, "one2one_cv2", None) is not None:
            x_detach = [xi.detach() for xi in x] if self.training else x
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(preds["one2one" if self.end2end else "one2many"] if "one2one" in preds else preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        dbox = self._get_decode_boxes(x)
        probs = x["scores"].sigmoid()
        q_logit = x.get("iou_q")
        lq = getattr(self, "locqual", None)
        if q_logit is not None and lq is not None:
            alpha = float(lq.iou_alpha.item())
            if alpha > 0.0:
                q = q_logit.float().sigmoid().clamp(1e-4, 1.0).pow(alpha).to(probs.dtype)
                probs = probs * q
        return torch.cat((dbox, probs), 1)


def add_locqual(model: nn.Module) -> None:
    det = model.model[-1]
    assert not isinstance(det, ClsModDetect), "locqual and ClsModDetect are mutually exclusive Detect subclasses"
    det.__class__ = LocQualDetect
    dev = next(det.parameters()).device
    chs = [det.cv2[i][0].conv.in_channels for i in range(det.nl)]
    c_box = det.cv2[0][2].in_channels
    c_cls = det.cv3[0][2].in_channels
    det.locqual = LocQualModule(chs, c_box=c_box, c_cls=c_cls, c_mid=32, target_alpha=0.35).to(dev)


# --- Round 14: Fairness fix (divalign_unscaled), divdet_phys, const_o2m, and DINOv2 Cross-View KD ----------------
def _lock_const_o2m(criterion) -> None:
    """Keeps E2ELoss one2many weight fixed at o2m_copy (0.8) instead of decaying 0.8 -> 0.1."""
    if hasattr(criterion, "final_o2m") and hasattr(criterion, "o2m_copy"):
        criterion.final_o2m = criterion.o2m_copy
        criterion.o2m = criterion.o2m_copy
        if hasattr(criterion, "total"):
            criterion.o2o = max(criterion.total - criterion.o2m, 0.0)


def div_or_phys_augment(img: torch.Tensor) -> torch.Tensor:
    """Per-sample 50/50 random choice between div_augment and physaug_augment (no double-stacking)."""
    b = img.shape[0]
    use_phys = torch.rand(b, device=img.device) < 0.5
    out = img.clone()
    if (~use_phys).any():
        out[~use_phys] = div_augment(img[~use_phys])
    if use_phys.any():
        out[use_phys] = physaug_augment(img[use_phys])
    return out


class _TransientBox:
    """Plain non-Module container excluded from deepcopy (ModelEMA) and pickle (best.pt) -> 0 inference overhead."""

    def __deepcopy__(self, memo):
        return None

    def __getstate__(self):
        return None

    def __setstate__(self, state):
        pass


class L10Tap:
    """Lightweight forward hook tapping L10 (C2PSA, P5/32) features during training only."""

    def __init__(self):
        self.feat: torch.Tensor | None = None

    def __call__(self, module, inputs, output):
        if module.training:
            self.feat = output


class DinoV2TeacherBox(_TransientBox):
    """Frozen timm DINOv2-S/14-reg4 cross-view semantic teacher + training-only linear projectors (0 inference cost).
    Aligns clean & diversified student L10 (C2PSA) globally (cosine + spatial relational affinity) and P4 neck
    instance-wise (class-balanced GT-box RoIAlign for boxes >= 32 px) against DINOv2(x_clean) at 448x448."""

    MODEL_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
    TEACHER_DIM = 384
    TEACHER_IMG = 448

    def __init__(self, c_l10: int, c_p4: int, weight: float = 0.5, warmup_epochs: int = 3):
        self.c_l10 = c_l10
        self.c_p4 = c_p4
        self.weight = float(weight)
        self.warmup_epochs = max(int(warmup_epochs), 1)
        self.epoch = 0
        self.proj_l10 = nn.Conv2d(c_l10, self.TEACHER_DIM, 1, bias=False)
        self.proj_p4 = nn.Conv2d(c_p4, self.TEACHER_DIM, 1, bias=False)
        nn.init.xavier_uniform_(self.proj_l10.weight)
        nn.init.xavier_uniform_(self.proj_p4.weight)
        self._teacher: nn.Module | None = None
        self._teacher_dev: torch.device | None = None
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self._stat_cos = 0.0
        self._stat_rel = 0.0
        self._stat_roi = 0.0
        self._stat_nboxes = 0.0

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def _ramp(self) -> float:
        return min(1.0, float(self.epoch + 1) / float(self.warmup_epochs))

    def ensure_device(self, dev: torch.device) -> None:
        if self.proj_l10.weight.device != dev:
            self.proj_l10.to(dev)
        if self.proj_p4.weight.device != dev:
            self.proj_p4.to(dev)

    def _get_teacher(self, dev: torch.device) -> nn.Module:
        if self._teacher is None:
            import timm

            t = timm.create_model(self.MODEL_NAME, pretrained=True, dynamic_img_size=True).eval()
            for p in t.parameters():
                p.requires_grad_(False)
            self._teacher = t
        if self._teacher_dev != dev:
            self._teacher = self._teacher.to(device=dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)
            self._teacher_dev = dev
        return self._teacher

    @torch.no_grad()
    def extract_teacher(self, img_clean: torch.Tensor) -> torch.Tensor:
        dev = img_clean.device
        teacher = self._get_teacher(dev)
        x = F.interpolate(img_clean.float(), size=(self.TEACHER_IMG, self.TEACHER_IMG), mode="bilinear", align_corners=False)
        mean = self._mean.to(dev)
        std = self._std.to(dev)
        x = (x - mean) / std
        if dev.type == "cuda":
            x = x.half()
        feat = teacher.forward_features(x)
        n_pre = int(getattr(teacher, "num_prefix_tokens", 5))
        spatial = feat[:, n_pre:, :].float()
        gs = int(round(spatial.shape[1] ** 0.5))
        grid = spatial.transpose(1, 2).reshape(img_clean.shape[0], self.TEACHER_DIM, gs, gs)
        return F.normalize(grid, dim=1)

    def compute_loss(
        self,
        img_clean: torch.Tensor,
        s10_clean: torch.Tensor,
        s10_div: torch.Tensor,
        p4_clean: torch.Tensor,
        p4_div: torch.Tensor,
        batch: dict,
    ) -> torch.Tensor:
        dev = s10_clean.device
        self.ensure_device(dev)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            t32 = self.extract_teacher(img_clean)  # (B, 384, 32, 32), L2-normalized fp32
            # 1. Global + Spatial Relational Affinity on L10 (C2PSA, P5/32)
            t20 = F.normalize(F.interpolate(t32, size=s10_clean.shape[-2:], mode="area"), dim=1)
            p10_c = F.normalize(self.proj_l10(s10_clean.float()), dim=1)
            p10_d = F.normalize(self.proj_l10(s10_div.float()), dim=1)
            l_cos_c = (1.0 - (p10_c * t20).sum(dim=1)).mean()
            l_cos_d = (1.0 - (p10_d * t20).sum(dim=1)).mean()
            l_cos = 0.3 * l_cos_c + 0.7 * l_cos_d

            tf = t20.flatten(2)  # (B, 384, N)
            at = torch.bmm(tf.transpose(1, 2), tf)
            pc_f, pd_f = p10_c.flatten(2), p10_d.flatten(2)
            l_rel_c = F.smooth_l1_loss(torch.bmm(pc_f.transpose(1, 2), pc_f), at, beta=0.1)
            l_rel_d = F.smooth_l1_loss(torch.bmm(pd_f.transpose(1, 2), pd_f), at, beta=0.1)
            l_rel = 0.3 * l_rel_c + 0.7 * l_rel_d

            # 2. Class-Balanced GT-Box RoIAlign on P4 (L19, stride 16) for boxes >= 32 px
            l_roi = p4_clean.sum() * 0.0
            n_boxes = 0
            bboxes = batch.get("bboxes")
            bidx = batch.get("batch_idx")
            cls = batch.get("cls")
            if bboxes is not None and bboxes.numel() > 0:
                from torchvision.ops import roi_align

                h_img, w_img = float(img_clean.shape[-2]), float(img_clean.shape[-1])
                bb = bboxes.to(dev, dtype=torch.float32)
                bi = bidx.to(dev, dtype=torch.float32).view(-1)
                bc = cls.to(dev, dtype=torch.long).view(-1)
                bw_px, bh_px = bb[:, 2] * w_img, bb[:, 3] * h_img
                keep = (torch.maximum(bw_px, bh_px) >= 32.0) & (bw_px > 1.0) & (bh_px > 1.0)
                if keep.any():
                    bb, bi, bc = bb[keep], bi[keep], bc[keep]
                    n_boxes = int(bb.shape[0])
                    x1 = (bb[:, 0] - 0.5 * bb[:, 2]).clamp(0.0, 1.0)
                    y1 = (bb[:, 1] - 0.5 * bb[:, 3]).clamp(0.0, 1.0)
                    x2 = (bb[:, 0] + 0.5 * bb[:, 2]).clamp(0.0, 1.0)
                    y2 = (bb[:, 1] + 0.5 * bb[:, 3]).clamp(0.0, 1.0)
                    th, tw = float(t32.shape[-2]), float(t32.shape[-1])
                    h4, w4 = float(p4_clean.shape[-2]), float(p4_clean.shape[-1])
                    rois_t = torch.stack((bi, x1 * tw, y1 * th, x2 * tw, y2 * th), dim=1)
                    rois_p4 = torch.stack((bi, x1 * w4, y1 * h4, x2 * w4, y2 * h4), dim=1)
                    roi_t = F.normalize(roi_align(t32, rois_t, output_size=(3, 3), spatial_scale=1.0, aligned=True), dim=1)
                    roi_c = F.normalize(
                        self.proj_p4(roi_align(p4_clean.float(), rois_p4, output_size=(3, 3), spatial_scale=1.0, aligned=True)),
                        dim=1,
                    )
                    roi_d = F.normalize(
                        self.proj_p4(roi_align(p4_div.float(), rois_p4, output_size=(3, 3), spatial_scale=1.0, aligned=True)),
                        dim=1,
                    )
                    dc = (1.0 - (roi_c * roi_t).sum(dim=1)).mean(dim=(1, 2))
                    dd = (1.0 - (roi_d * roi_t).sum(dim=1)).mean(dim=(1, 2))
                    per_box = 0.3 * dc + 0.7 * dd
                    u_cls = bc.unique()
                    l_roi = sum(per_box[bc == c].mean() for c in u_cls) / len(u_cls)

            self._stat_cos = float(l_cos.detach().item())
            self._stat_rel = float(l_rel.detach().item())
            self._stat_roi = float(l_roi.detach().item())
            self._stat_nboxes = float(n_boxes)
            return self._ramp() * self.weight * (l_cos + 2.0 * l_rel + 2.5 * l_roi)

    def diag_report(self) -> dict[str, float]:
        return {
            "vfm_cos": self._stat_cos,
            "vfm_rel": self._stat_rel,
            "vfm_roi": self._stat_roi,
            "vfm_ramp": self._ramp(),
        }


def add_divalign_unscaled(model: nn.Module) -> None:
    """Fairness-fixed DivAlign (CVPR 2024): identical to divalign without o2m_w decay."""
    add_divalign(model)
    model._divalign_unscaled = True


def add_divdet_phys(model: nn.Module) -> None:
    """Candidate +1 custom baseline: DivDet with per-sample 50/50 random choice of div_augment vs physaug_augment."""
    add_divdet(model)
    model._div_phys_choice = True


def add_const_o2m(model: nn.Module) -> None:
    """Keeps E2ELoss one2many loss weight constant at 0.8 (no 0.8 -> 0.1 decay in final epochs)."""
    model._const_o2m = True


def add_dinov2kd(model: nn.Module) -> None:
    """Cross-view DINOv2-S/14-reg4 distillation (L10 global+relational + class-balanced P4 GT-RoIAlign; 0 inference cost)."""
    det = model.model[-1]
    c_l10 = model.model[10].cv2.conv.out_channels
    c_p4 = det.cv2[1][0].conv.in_channels
    model._l10_tap = L10Tap()
    model.model[10].register_forward_hook(model._l10_tap)
    model._vfm_box = DinoV2TeacherBox(c_l10=c_l10, c_p4=c_p4, weight=6.0, warmup_epochs=3)


class YoloTeacherBox(_TransientBox):
    """Frozen same-family YOLO26s/m cross-view distillation teacher (0% inference overhead).
    Runs teacher FP16 on idle cuda:1 over x_clean, supervising YOLO26n student on both x_clean (0.3) and
    x_div (0.7) via (1) one2many + one2one top-k confidence-weighted cls BCE & fg box Smooth-L1 KD and
    (2) FG-weighted P3/P4/P5 neck cosine KD with Epoch-0 student-detach projector warmup."""

    def __init__(
        self,
        s_chs: list[int],
        t_chs: list[int],
        kaggle_ref: str,
        ckpt_name: str,
        w_cls_o2m: float = 0.6,
        w_cls_o2o: float = 0.4,
        w_box_o2m: float = 0.15,
        w_box_o2o: float = 0.10,
        w_feat: float = 0.4,
    ):
        self.s_chs = list(s_chs)
        self.t_chs = list(t_chs)
        self.kaggle_ref = kaggle_ref
        self.ckpt_name = ckpt_name
        self.w_cls_o2m = float(w_cls_o2m)
        self.w_cls_o2o = float(w_cls_o2o)
        self.w_box_o2m = float(w_box_o2m)
        self.w_box_o2o = float(w_box_o2o)
        self.w_feat = float(w_feat)
        self.epoch = 0
        self.projs = nn.ModuleList([nn.Conv2d(sc, tc, 1, bias=False) for sc, tc in zip(self.s_chs, self.t_chs)])
        for p in self.projs:
            nn.init.xavier_uniform_(p.weight)
        self._teacher: nn.Module | None = None
        self._teacher_dev: torch.device | None = None
        self._t_feats_buf: list[torch.Tensor] = []
        self._stat_cls_o2m = 0.0
        self._stat_cls_o2o = 0.0
        self._stat_box = 0.0
        self._stat_feat = 0.0
        self._step_count = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def _feat_ramp(self) -> float:
        return min(1.0, max(0.0, float(self.epoch) / 2.0))

    def _head_ramp(self) -> float:
        return 0.5 if self.epoch == 0 else 1.0

    def ensure_device(self, dev: torch.device) -> None:
        if self.projs[0].weight.device != dev:
            self.projs.to(dev)

    def _pick_teacher_device(self, student_dev: torch.device) -> torch.device:
        if student_dev.type == "cuda" and torch.cuda.device_count() > 1:
            return torch.device("cuda:1" if (student_dev.index or 0) == 0 else "cuda:0")
        return student_dev

    def _resolve_ckpt(self) -> str:
        import os
        from pathlib import Path

        override = os.environ.get("ORX_TEACHER_CKPT")
        if override and Path(override).exists():
            return override
        from bench.data import fetch_kaggle

        d = fetch_kaggle(self.kaggle_ref, Path("/tmp/bench_teachers"))
        p = d / self.ckpt_name
        assert p.exists(), f"Teacher checkpoint {p} not found in {d}"
        return str(p)

    def _get_teacher(self, student_dev: torch.device) -> tuple[nn.Module, torch.device]:
        tdev = self._pick_teacher_device(student_dev)
        if self._teacher is None:
            from ultralytics import YOLO

            ckpt = self._resolve_ckpt()
            t = YOLO(ckpt).model.float().eval()
            for p in t.parameters():
                p.requires_grad_(False)
            det = t.model[-1]
            det._forward_hooks.clear()
            det._forward_pre_hooks.clear()
            det.register_forward_pre_hook(self._capture_t_feats)
            self._teacher = t
            print(f"[kd] loaded teacher ckpt={ckpt} onto {tdev}", flush=True)
        if self._teacher_dev != tdev:
            self._teacher = self._teacher.to(device=tdev, dtype=torch.float16 if tdev.type == "cuda" else torch.float32)
            self._teacher_dev = tdev
        return self._teacher, tdev

    def _capture_t_feats(self, module, inputs) -> None:
        self._t_feats_buf = list(inputs[0])

    def _extract_teacher(self, img_clean: torch.Tensor):
        sdev = img_clean.device
        teacher, tdev = self._get_teacher(sdev)
        self._t_feats_buf = []
        with torch.inference_mode():
            xc = img_clean.detach().to(device=tdev, dtype=torch.float16 if tdev.type == "cuda" else torch.float32)
            _, preds = teacher(xc)
            t_feats = [f.to(device=sdev, dtype=torch.float32).clone() for f in self._t_feats_buf]
            self._t_feats_buf = []
            t_o2m_s = preds["one2many"]["scores"].to(device=sdev, dtype=torch.float32).clone()
            t_o2m_b = preds["one2many"]["boxes"].to(device=sdev, dtype=torch.float32).clone()
            t_o2o_s = preds["one2one"]["scores"].to(device=sdev, dtype=torch.float32).clone()
            t_o2o_b = preds["one2one"]["boxes"].to(device=sdev, dtype=torch.float32).clone()
        return t_feats, (t_o2m_s, t_o2m_b), (t_o2o_s, t_o2o_b)

    @staticmethod
    def _head_kd_pair(s_c: dict, s_d: dict, t_s: torch.Tensor, t_b: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        sc_s, sd_s = s_c["scores"].float(), s_d["scores"].float()
        sc_b, sd_b = s_c["boxes"].float(), s_d["boxes"].float()
        t_prob = torch.sigmoid(t_s)
        t_conf = t_prob.max(dim=1).values  # (B, Na)
        s_conf = torch.sigmoid(sc_s.detach()).max(dim=1).values
        kk = min(k, t_conf.shape[1])
        _, idx = torch.maximum(t_conf, s_conf).topk(kk, dim=1)
        g = lambda x: x.gather(2, idx[:, None].expand(-1, x.shape[1], -1))
        tp_k, tb_k = g(t_prob), g(t_b)
        tc_k = t_conf.gather(1, idx)
        w_cls = 0.25 + tc_k
        w_cls_sum = w_cls.sum().clamp_min(1e-6)
        lc = (F.binary_cross_entropy_with_logits(g(sc_s), tp_k, reduction="none").mean(dim=1) * w_cls).sum() / w_cls_sum
        ld = (F.binary_cross_entropy_with_logits(g(sd_s), tp_k, reduction="none").mean(dim=1) * w_cls).sum() / w_cls_sum
        l_cls = 0.3 * lc + 0.7 * ld

        fg = (tc_k > 0.20).float() * tc_k
        fg_sum = fg.sum()
        if fg_sum > 0:
            bc = (F.smooth_l1_loss(g(sc_b), tb_k, beta=0.5, reduction="none").mean(dim=1) * fg).sum() / fg_sum.clamp_min(1e-6)
            bd = (F.smooth_l1_loss(g(sd_b), tb_k, beta=0.5, reduction="none").mean(dim=1) * fg).sum() / fg_sum.clamp_min(1e-6)
            l_box = 0.3 * bc + 0.7 * bd
        else:
            l_box = sc_b.sum() * 0.0
        return l_cls, l_box

    @staticmethod
    def _fg_weight_map(bs: int, h: int, w: int, batch: dict, dev: torch.device) -> torch.Tensor:
        w_map = torch.full((bs, h, w), 0.2, device=dev, dtype=torch.float32)
        bboxes = batch.get("bboxes")
        bidx = batch.get("batch_idx")
        if bboxes is not None and bboxes.numel() > 0:
            bb = bboxes.to(dev, dtype=torch.float32)
            bi = bidx.to(dev, dtype=torch.long).view(-1).clamp(0, bs - 1)
            x1 = ((bb[:, 0] - 0.5 * bb[:, 2]).clamp(0.0, 1.0) * w).floor().long().clamp(0, w - 1)
            y1 = ((bb[:, 1] - 0.5 * bb[:, 3]).clamp(0.0, 1.0) * h).floor().long().clamp(0, h - 1)
            x2 = ((bb[:, 0] + 0.5 * bb[:, 2]).clamp(0.0, 1.0) * w).ceil().long().clamp(1, w)
            y2 = ((bb[:, 1] + 0.5 * bb[:, 3]).clamp(0.0, 1.0) * h).ceil().long().clamp(1, h)
            x2 = torch.maximum(x2, x1 + 1)
            y2 = torch.maximum(y2, y1 + 1)
            xs = torch.arange(w, device=dev).view(1, 1, w)
            ys = torch.arange(h, device=dev).view(1, h, 1)
            mx = (xs >= x1.view(-1, 1, 1)) & (xs < x2.view(-1, 1, 1))
            my = (ys >= y1.view(-1, 1, 1)) & (ys < y2.view(-1, 1, 1))
            fg_acc = torch.zeros((bs, h, w), device=dev, dtype=torch.float32)
            n_b = int(bb.shape[0])
            for start in range(0, n_b, 128):
                end = min(start + 128, n_b)
                m_blk = (my[start:end] & mx[start:end]).float()
                oh = F.one_hot(bi[start:end], num_classes=bs).float()
                fg_acc = fg_acc + torch.einsum("kb,khw->bhw", oh, m_blk)
            w_map = torch.where(fg_acc > 0, torch.ones_like(w_map), w_map)
        return w_map / w_map.mean().clamp_min(1e-6)

    def compute_loss(
        self,
        img_clean: torch.Tensor,
        f_clean: list[torch.Tensor],
        f_div: list[torch.Tensor],
        p_clean: dict,
        p_div: dict,
        batch: dict,
    ) -> torch.Tensor:
        import time

        dev = img_clean.device
        self.ensure_device(dev)
        self._step_count += 1
        do_log = self._step_count in (1, 10, 50)
        t0 = time.perf_counter() if do_log else 0.0
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            t_feats, (t_o2m_s, t_o2m_b), (t_o2o_s, t_o2o_b) = self._extract_teacher(img_clean)
            t1 = time.perf_counter() if do_log else 0.0
            # 1. Cross-view head KD on both one2many (drives backbone+neck) and one2one (deployed E2E head)
            l_cls_o2m, l_box_o2m = self._head_kd_pair(p_clean["one2many"], p_div["one2many"], t_o2m_s, t_o2m_b, k=160)
            l_cls_o2o, l_box_o2o = self._head_kd_pair(p_clean["one2one"], p_div["one2one"], t_o2o_s, t_o2o_b, k=64)
            l_head = self._head_ramp() * (
                self.w_cls_o2m * l_cls_o2m
                + self.w_cls_o2o * l_cls_o2o
                + self.w_box_o2m * l_box_o2m
                + self.w_box_o2o * l_box_o2o
            )

            # 2. Foreground-weighted P3/P4/P5 neck cosine KD (Epoch-0 student-detach projector warmup)
            warmup_proj = self.epoch == 0
            bs = img_clean.shape[0]
            l_feat_sum = img_clean.sum() * 0.0
            for proj, sc, sd, tf in zip(self.projs, f_clean, f_div, t_feats):
                with torch.no_grad():
                    tn = F.normalize(tf, dim=1)
                    wm = self._fg_weight_map(bs, sc.shape[-2], sc.shape[-1], batch, dev)
                xc = sc.detach().float() if warmup_proj else sc.float()
                xd = sd.detach().float() if warmup_proj else sd.float()
                pc = F.normalize(proj(xc), dim=1)
                pd = F.normalize(proj(xd), dim=1)
                dc = ((1.0 - (pc * tn).sum(dim=1)) * wm).mean()
                dd = ((1.0 - (pd * tn).sum(dim=1)) * wm).mean()
                l_feat_sum = l_feat_sum + (0.3 * dc + 0.7 * dd)
            l_feat = l_feat_sum / float(len(self.projs))
            feat_scale = 2.0 if warmup_proj else (self._feat_ramp() * self.w_feat)

            self._stat_cls_o2m = float(l_cls_o2m.detach().item())
            self._stat_cls_o2o = float(l_cls_o2o.detach().item())
            self._stat_box = float((0.5 * l_box_o2m + 0.5 * l_box_o2o).detach().item())
            self._stat_feat = float(l_feat.detach().item())
            if do_log:
                t2 = time.perf_counter()
                m0a = torch.cuda.memory_allocated(0) / 1e9 if dev.type == "cuda" else 0.0
                m0r = torch.cuda.memory_reserved(0) / 1e9 if dev.type == "cuda" else 0.0
                m1r = torch.cuda.memory_reserved(1) / 1e9 if (dev.type == "cuda" and torch.cuda.device_count() > 1) else 0.0
                print(
                    f"[kd_perf] step={self._step_count} B={bs} tdev={self._teacher_dev} "
                    f"dt_t={(t1 - t0) * 1e3:.0f}ms dt_kd={(t2 - t1) * 1e3:.0f}ms "
                    f"mem0={m0a:.2f}/{m0r:.2f}G mem1={m1r:.2f}G",
                    flush=True,
                )
            return l_head + feat_scale * l_feat

    def diag_report(self) -> dict[str, float]:
        return {
            "kd_cls_o2m": self._stat_cls_o2m,
            "kd_cls_o2o": self._stat_cls_o2o,
            "kd_box": self._stat_box,
            "kd_feat": self._stat_feat,
        }


def add_yolo26s_kd(model: nn.Module) -> None:
    """Cross-view distillation from frozen R14-T2 YOLO26s+divdet teacher (26.10 pooled shift; 0% inference overhead)."""
    det = model.model[-1]
    s_chs = [det.cv2[i][0].conv.in_channels for i in range(det.nl)]
    model._kd_box = YoloTeacherBox(
        s_chs=s_chs,
        t_chs=[128, 256, 512],
        kaggle_ref="cietlak/adaptdet-teachers-pub",
        ckpt_name="yolo26s_bdd_s0_best.pt",
    )


def add_yolo26m_kd(model: nn.Module) -> None:
    """Cross-view distillation from frozen R14-T1 YOLO26m+divdet teacher (0% inference overhead)."""
    det = model.model[-1]
    s_chs = [det.cv2[i][0].conv.in_channels for i in range(det.nl)]
    model._kd_box = YoloTeacherBox(
        s_chs=s_chs,
        t_chs=[256, 512, 512],
        kaggle_ref="cietlak/adaptdet-teachers-pub",
        ckpt_name="yolo26m_bdd_s0_best.pt",
    )


# --- Candidate B: spatialctx (L2, L4, L6, L8; from Round 9) ------------------------------------------------------
class SpatialRetinexGate(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        mid = max(c // 8, 8)
        self.reduce = Conv(2 * c, mid, 1)
        self.smooth = Conv(mid, mid, 3, 1, None, mid)
        self.out = nn.Conv2d(mid, 2 * c, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, module, inputs, out):
        x = out.float()
        loc = F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)
        inp = torch.cat([loc, (x - loc).abs()], 1).to(self.out.weight.dtype)
        ab = self.out(self.smooth(self.reduce(inp))).float()
        s, b = ab.chunk(2, 1)
        return (x * (1 + 0.25 * torch.tanh(s)) + 0.25 * torch.tanh(b)).to(out.dtype)


class ResidualBranch(nn.Module):
    def __init__(self, branch: nn.Module):
        super().__init__()
        self.branch = branch

    def forward(self, module, inputs, out):
        return out + self.branch(out)


def add_spatialctx(model: nn.Module) -> None:
    c2 = model.model[2].cv2.conv.out_channels
    c4 = model.model[4].cv2.conv.out_channels
    c6 = model.model[6].cv2.conv.out_channels
    c8 = model.model[8].cv2.conv.out_channels
    b6 = Conv(c6, c6, 3, g=c6, d=2, act=False)
    b8 = nn.Sequential(Conv(c8, c8, 7, g=c8, act=False), Conv(c8, c8, 1, act=False))
    nn.init.zeros_(b6.bn.weight)
    nn.init.zeros_(b8[1].bn.weight)
    model.spatialctx = nn.ModuleList([
        SpatialRetinexGate(c2),
        SpatialRetinexGate(c4),
        ResidualBranch(b6),
        ResidualBranch(b8),
    ])
    for mod, idx in zip(model.spatialctx, (2, 4, 6, 8)):
        model.model[idx].register_forward_hook(mod)


# --- Candidate C: condroute (CondRouter + K=2 weight-blended CondConv2 + SoftDualNorm; 10 layers w/ film) --------
class CondRouter(nn.Module):
    """Reads 12 physical image cues at L0 -> per-stage soft routing gates alpha in [0, 1] for 7 stages."""

    def __init__(self, n_stages: int, rbox: RouteBox, hidden: int = 16):
        super().__init__()
        self.rbox = rbox
        self.net = nn.Sequential(nn.Linear(12, hidden), nn.SiLU(), nn.Linear(hidden, n_stages))
        nn.init.normal_(self.net[2].weight, std=0.01)
        nn.init.zeros_(self.net[2].bias)  # sigmoid(0) = 0.5 at step 0 so dconv/dualnorm get gradients at step 1
        self.static_mode = False
        self.const_cues = None

    def extract_cues(self, img: torch.Tensor) -> torch.Tensor:
        if self.static_mode and self.const_cues is not None:
            return torch.zeros(img.shape[0], 12, device=img.device, dtype=torch.float32) + self.const_cues.float()
        x = img.float()
        rgb_mu = x.mean((2, 3))                                    # (B, 3)
        rgb_sd = x.std((2, 3))                                     # (B, 3)
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        hf = (lum - F.avg_pool2d(lum, 3, 1, 1)).abs()
        hf_mu = hf.mean((2, 3))                                    # (B, 1) noise/detail energy
        hf_sd = hf.std((2, 3))                                     # (B, 1)
        dark_frac = torch.sigmoid((0.15 - lum) * 20.0).mean((2, 3))   # (B, 1) dark pixel share
        glare_frac = torch.sigmoid((lum - 0.85) * 20.0).mean((2, 3))  # (B, 1) saturated/glare share
        loc_c = (lum - F.avg_pool2d(lum, 7, 1, 3)).abs().mean((2, 3)) / (lum.std((2, 3)) + 0.05)  # (B, 1)
        log_lum = torch.log(lum.mean((2, 3)) + 0.05)               # (B, 1)
        return torch.cat([rgb_mu, rgb_sd, hf_mu, hf_sd, dark_frac, glare_frac, loc_c, log_lum], 1)

    def route(self, k, module, inputs):
        cues = self.extract_cues(inputs[0])
        self.rbox.alpha = torch.sigmoid(_run_mod(self.net, cues))

    def clear(self, k, module, inputs, out):
        self.rbox.alpha = None


class CondConv2(Conv2):
    """Pretrained 3x3 Conv + input-routed K=2 expert delta. Zero-init dbn -> exact step-0 COCO identity.
    After fuse(), batch=1 inference blends W = W0 + alpha * dW in a single F.conv2d (+0% extra conv FLOPs)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.rbox.alpha[:, self.stage_idx].view(-1, 1, 1, 1).to(x.dtype)
        return self.act(self.bn(self.conv(x)) + a * self.dbn(self.dconv(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        a = self.rbox.alpha[:, self.stage_idx]
        if x.shape[0] == 1:
            s = a[0].to(self.conv.weight.dtype)
            w = self.conv.weight + s * self.dconv.weight
            b = self.conv.bias + s * self.dconv.bias
            return self.act(F.conv2d(x, w, b, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups))
        return self.act(self.conv(x) + a.view(-1, 1, 1, 1).to(x.dtype) * self.dconv(x))

    def fuse_convs(self):
        c, d = self.conv, self.dconv
        w0, b0 = _fold(c.weight, self.bn, c.bias)
        dw, db = _fold(d.weight, self.dbn, d.bias)
        c_new = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride, c.padding, bias=True).to(c.weight.device)
        d_new = nn.Conv2d(d.in_channels, d.out_channels, d.kernel_size, d.stride, d.padding, bias=True).to(d.weight.device)
        c_new.weight.data, c_new.bias.data = w0.to(c.weight.dtype), b0.to(c.weight.dtype)
        d_new.weight.data, d_new.bias.data = dw.to(d.weight.dtype), db.to(d.weight.dtype)
        self.conv, self.dconv = c_new, d_new
        delattr(self, "dbn")
        bn = self.bn
        bn.weight.data.fill_(1)
        bn.bias.data.zero_()
        bn.running_mean.zero_()
        bn.running_var.fill_(1 - bn.eps)


def to_condconv(m: Conv, rbox: RouteBox, stage_idx: int) -> None:
    c = m.conv
    m.__class__ = CondConv2
    m.rbox = rbox
    m.stage_idx = stage_idx
    m.dconv = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False).to(c.weight.device)
    m.dbn = nn.BatchNorm2d(c.out_channels).to(c.weight.device)
    nn.init.zeros_(m.dbn.weight)
    nn.init.zeros_(m.dbn.bias)


class SoftDualNorm(nn.Module):
    """Input-routed InstanceNorm residual: y = x + alpha * (0.5 tanh gamma) * ((1 + a) * IN(x) + b - x).
    Zero-init gamma -> exact step-0 identity; cleanly separates shifted statistics from static BN."""

    def __init__(self, c: int, rbox: RouteBox, stage_idx: int):
        super().__init__()
        self.rbox, self.stage_idx = rbox, stage_idx
        self.gamma = nn.Parameter(torch.zeros(c))
        self.a = nn.Parameter(torch.zeros(c))
        self.b = nn.Parameter(torch.zeros(c))

    def forward(self, module, inputs, out):
        x = out.float()
        mu = x.mean((2, 3), keepdim=True)
        sd = (x.var((2, 3), keepdim=True, unbiased=False) + 1e-4).sqrt()
        x_in = (x - mu) / sd
        x_in = x_in * (1.0 + self.a.float().view(1, -1, 1, 1)) + self.b.float().view(1, -1, 1, 1)
        alpha = self.rbox.alpha[:, self.stage_idx].view(-1, 1, 1, 1)
        g = 0.5 * torch.tanh(self.gamma.float()).view(1, -1, 1, 1)
        return (x + alpha * g * (x_in - x)).to(out.dtype)


def add_condroute(model: nn.Module) -> None:
    assert not any(isinstance(q, RepConv) for q in model.modules()), "condroute conflicts with rep"
    rbox = RouteBox()
    model.rbox = rbox
    model.condrouter = CondRouter(len(COND_STAGES), rbox)
    model.model[0].register_forward_pre_hook(_Hook(model.condrouter, "route", 0))
    model.model[-1].register_forward_hook(_Hook(model.condrouter, "clear", 0))
    stage_of = {layer: idx for idx, layer in enumerate(COND_STAGES)}
    for i in COND_CONV_LAYERS:
        convs = [q for q in model.model[i].modules() if type(q) is Conv and q.conv.kernel_size == (3, 3) and q.conv.groups == 1]
        for c in convs:
            to_condconv(c, rbox, stage_of[i])
    model.dualnorm = nn.ModuleList()
    for i in DUAL_NORM_LAYERS:
        dn = SoftDualNorm(model.model[i].cv2.conv.out_channels, rbox, stage_of[i])
        model.dualnorm.append(dn)
        model.model[i].register_forward_hook(dn)


def add_staticroute(model: nn.Module) -> None:
    """Severs input conditioning in ShiftFiLM and CondRouter (replaces image cues with learned constants)."""
    if hasattr(model, "film"):
        model.film.static_mode = True
        model.film.const_desc = nn.Parameter(torch.zeros(1, model.film.in_dim))
    if hasattr(model, "condrouter"):
        model.condrouter.static_mode = True
        model.condrouter.const_cues = nn.Parameter(torch.zeros(1, 12))


ADD = {
    "stock": add_stock,
    "rep": add_rep,
    "lk": add_lk,
    "film": add_film,
    "mix": add_mix,
    "cons": add_cons,
    "divdet": add_divdet,
    "divalign": add_divalign,
    "divalign_unscaled": add_divalign_unscaled,
    "divdet_phys": add_divdet_phys,
    "const_o2m": add_const_o2m,
    "dinov2kd": add_dinov2kd,
    "yolo26s_kd": add_yolo26s_kd,
    "yolo26m_kd": add_yolo26m_kd,
    "physaug": add_physaug,
    "wavenp": add_wavenp,
    "locqual": add_locqual,
    "spatialctx": add_spatialctx,
    "condroute": add_condroute,
    "staticroute": add_staticroute,
    "stylenull": add_stylenull,
    "pamrlite": add_pamrlite,
    "pamrloss": add_pamrloss,
}


def apply(model: nn.Module, mods: list[str]) -> nn.Module:
    alive = list(model.parameters())
    before = {id(p) for p in alive}
    n0 = sum(p.numel() for p in model.parameters())
    for name in mods:
        ADD[name](model)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps, m.momentum = 1e-3, 0.03
    total = sum(p.numel() for p in model.parameters())
    kept = sum(p.numel() for p in model.parameters() if id(p) in before) + sum(
        p.numel() for m in model.modules() if isinstance(m, RepConv) for p in m.conv1.parameters())
    print(f"[mods] mods={','.join(mods) or 'none'} train_params={total} stock_params={n0} "
          f"new_params={total - kept} pretrained_share={100 * kept / total:.2f}%", flush=True)
    return model


class ModTrainer(DetectionTrainer):
    mods: list[str] = []

    def get_model(self, cfg=None, weights=None, verbose=True):
        return apply(super().get_model(cfg, weights, verbose), self.mods)

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        opt = super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)
        target = unwrap_model(model)
        lq = getattr(target.model[-1], "locqual", None)
        if lq is not None:
            zero_ids = {id(blk.zero_out.weight) for blk in lq.strip_ctx}
            moved = []
            for pg in opt.param_groups:
                if pg.get("use_muon"):
                    keep = []
                    for p in pg["params"]:
                        (moved if id(p) in zero_ids else keep).append(p)
                    pg["params"] = keep
            if moved:
                opt.add_param_group({
                    "params": moved,
                    "lr": lr,
                    "momentum": momentum,
                    "nesterov": True,
                    "weight_decay": decay,
                    "use_muon": False,
                    "param_group": "locqual_zero_out_sgd",
                })
        vfm = getattr(target, "_vfm_box", None)
        if vfm is not None:
            dev = next(target.parameters()).device
            vfm.ensure_device(dev)
            proj_params = list(vfm.proj_l10.parameters()) + list(vfm.proj_p4.parameters())
            opt.add_param_group({
                "params": proj_params,
                "lr": lr * 2.0,
                "momentum": momentum,
                "nesterov": True,
                "weight_decay": decay,
                "use_muon": False,
                "param_group": "vfm_kd_proj_sgd",
            })
        kd = getattr(target, "_kd_box", None)
        if kd is not None:
            dev = next(target.parameters()).device
            kd.ensure_device(dev)
            opt.add_param_group({
                "params": list(kd.projs.parameters()),
                "lr": lr * 2.0,
                "momentum": momentum,
                "nesterov": True,
                "weight_decay": decay,
                "use_muon": False,
                "param_group": "yolo_kd_proj_sgd",
            })
        return opt


if __name__ == "__main__":  # exhaustive self-check for all Round-13 configs (baselines + LocQual)
    import copy
    import io
    from types import SimpleNamespace

    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import ModelEMA

    from bench import efficiency

    torch.manual_seed(0)
    base = YOLO("yolo26n.pt").model.float().eval()
    base_eff = efficiency.params_flops(base, 640)
    x_sq = torch.rand(2, 3, 256, 256)
    x_rect = torch.rand(2, 3, 192, 256)
    x_odd = torch.rand(2, 3, 224, 256)  # P5 = 7x8 (odd height!)
    ref_sq = base(x_sq)[0]
    ref_rect = base(x_rect)[0]
    ref_odd = base(x_odd)[0]
    batch = {
        "img": x_sq,
        "cls": torch.tensor([[0.0], [1.0], [2.0]]),
        "bboxes": torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.25, 0.25], [0.5, 0.5, 0.3, 0.3]]),
        "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
    }

    # Augmentation sanity checks (finite, [0, 1] bounded, non-trivial)
    for fn_name, fn in [("divalign_augment", divalign_augment), ("physaug_augment", physaug_augment)]:
        aug = fn(x_sq)
        assert aug.shape == x_sq.shape and torch.isfinite(aug).all(), f"{fn_name}: bad shape/non-finite"
        assert float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0, f"{fn_name}: out of [0,1]"
        assert float((aug - x_sq).abs().mean()) > 1e-3, f"{fn_name}: no-op"
        print(f"[aug OK] {fn_name}: mean={float(aug.mean()):.3f} std={float(aug.std()):.3f} diff={float((aug - x_sq).abs().mean()):.3f}")

    # WaveNP exact DWT->IDWT identity when std=0 (both even and odd spatial shapes!)
    wnp0 = WaveNPHook(p=1.0, std=0.0)
    dummy_m = nn.Identity().train()
    for shape in ((2, 16, 32, 32), (2, 16, 31, 33)):
        z = torch.randn(shape)
        y = wnp0(dummy_m, None, z)
        assert y is not None and torch.allclose(y, z, atol=1e-5), f"WaveNP DWT/IDWT identity failed for {shape}"
    print("[aug OK] WaveNP exact Haar DWT->IDWT identity verified on even & odd shapes")

    configs = [
        ("R13-B0:Stock    ", ["stock"]),
        ("R13-B1:DivAlign ", ["divalign"]),
        ("R13-B2:PhysAug  ", ["physaug"]),
        ("R13-B3:WaveNP   ", ["wavenp"]),
        ("R13-B4:SDG-Base+", ["divdet", "wavenp"]),
        ("R13-P1:LocQual  ", ["divdet", "locqual"]),
    ]
    for label, mod_list in configs:
        torch.manual_seed(0)
        r = apply(copy.deepcopy(base), mod_list).eval()
        # 1. Zero duplicate tensors in state_dict (protects ModelEMA)
        assert len(r.state_dict()) == len({id(v) for v in r.state_dict().values()}), f"{label}: duplicate tensor"
        # 2. Exact step-0 identity with pretrained COCO YOLO26n on square, rect, AND odd-P5 rect!
        assert torch.allclose(r(x_sq)[0], ref_sq, atol=1e-5), f"{label}: step-0 mismatch (sq)"
        assert torch.allclose(r(x_rect)[0], ref_rect, atol=1e-5), f"{label}: step-0 mismatch (rect)"
        assert torch.allclose(r(x_odd)[0], ref_odd, atol=1e-5), f"{label}: step-0 mismatch (odd 224x256)"

        # 3. Verify optimizer parameter groups (MuSGD): locqual NOT in 3x lr group, zero_out NOT in Muon group!
        det = r.model[-1]
        if hasattr(det, "locqual"):
            boosted = {id(p) for m in (det.cv3, det.one2one_cv3) for p in m.parameters()}
            assert not any(id(p) in boosted for p in det.locqual.parameters()), f"{label}: locqual leaked into 3x lr group!"
            tr_mock = ModTrainer.__new__(ModTrainer)
            tr_mock.args = get_cfg()
            tr_mock.data = {"nc": 80}
            opt_muon = tr_mock.build_optimizer(r, name="MuSGD", lr=0.01, momentum=0.9, decay=5e-4, iterations=20000)
            zero_ids = {id(blk.zero_out.weight) for blk in det.locqual.strip_ctx}
            for pg in opt_muon.param_groups:
                if pg.get("use_muon"):
                    assert not any(id(p) in zero_ids for p in pg["params"]), f"{label}: zero_out.weight still in Muon!"
            found_sgd = sum(
                1 for pg in opt_muon.param_groups if not pg.get("use_muon") for p in pg["params"] if id(p) in zero_ids
            )
            assert found_sgd == len(zero_ids), f"{label}: zero_out.weight missing from non-Muon SGD group!"

        # 4. Run 2 training steps + ModelEMA + epoch callbacks (tests loss, EMA buffer sync, grads)
        rt = apply(copy.deepcopy(base), mod_list)
        rt.args = get_cfg()
        rt.train()
        for q in rt.parameters():
            q.requires_grad_(True)
        ema = ModelEMA(rt)
        fake_tr = SimpleNamespace(model=rt, ema=ema, epoch=0)
        opt = torch.optim.SGD([p for p in rt.parameters() if p.requires_grad], lr=1e-2)
        for step in range(2):
            fake_tr.epoch = 5 if step == 1 else 0  # test alpha ramp on step 1
            on_r12_epoch_start(fake_tr)
            opt.zero_grad()
            loss, _ = rt.loss(batch)
            assert torch.isfinite(loss).all(), f"{label}: non-finite loss step {step}"
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(rt.parameters(), 10.0)
            opt.step()
            ema.update(rt)
            on_r12_epoch_end(fake_tr)

        if hasattr(rt.model[-1], "locqual"):
            lq = rt.model[-1].locqual
            lq_ema = ema.ema.model[-1].locqual
            assert float(lq_ema.iou_alpha.item()) > 0.0, f"{label}: EMA iou_alpha stayed 0!"
            assert torch.allclose(lq.iou_alpha, lq_ema.iou_alpha, atol=1e-6), f"{label}: EMA iou_alpha out of sync!"
            for i, blk in enumerate(lq.strip_ctx):
                for pname, p in blk.named_parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, (
                        f"{label}: zero grad strip_ctx[{i}].{pname}"
                    )
            for i, ih in enumerate(lq.iou_heads):
                for pname, p in ih.named_parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, (
                        f"{label}: zero grad iou_heads[{i}].{pname}"
                    )

        # 5. Eval model (from trained EMA): causal ablation, checkpoint round-trip, fuse, FP16, budget
        ev = copy.deepcopy(ema.ema).float().eval()
        if "locqual" in mod_list:
            with torch.no_grad():
                for blk in ev.model[-1].locqual.strip_ctx:
                    nn.init.normal_(blk.zero_out.weight, std=0.05)
                for ih in ev.model[-1].locqual.iou_heads:
                    nn.init.normal_(ih.pred.weight, std=0.1)
        out_sq, raw_sq = ev(x_sq)
        out_odd = ev(x_odd)[0]
        if "locqual" in mod_list:
            # Verify probs <= raw sigmoid scores (no low-score NMS inflation!)
            raw_p = raw_sq["one2many"]["scores"].sigmoid()
            assert (out_sq[:, 4:] <= raw_p + 1e-6).all(), f"{label}: score fusion inflated scores above raw p_cls!"
            # Verify partial (zero_iou_only) and full (zero_new_weights) causal zero-out
            ez_iou = copy.deepcopy(ev)
            ez_iou.zero_iou_only()
            o_ziou, r_ziou = ez_iou(x_sq)
            assert torch.allclose(r_ziou["one2many"]["boxes"], raw_sq["one2many"]["boxes"], atol=1e-5), f"{label}: zero_iou_only moved boxes!"
            assert not torch.allclose(o_ziou[:, 4:], out_sq[:, 4:], atol=1e-4), f"{label}: iou_alpha had zero effect!"
            ez_all = copy.deepcopy(ev)
            ez_all.zero_new_weights()
            o_zall, r_zall = ez_all(x_sq)
            assert not torch.allclose(r_zall["one2many"]["boxes"], raw_sq["one2many"]["boxes"], atol=1e-4), f"{label}: strip_ctx had zero effect!"

        # Checkpoint round-trip
        buf = io.BytesIO()
        torch.save(ev, buf)
        buf.seek(0)
        assert torch.allclose(torch.load(buf, weights_only=False).eval()(x_sq)[0], out_sq, atol=1e-5), f"{label}: ckpt"

        # Fuse check (no BN left inside locqual!)
        fz = copy.deepcopy(ev).fuse(verbose=False)
        if hasattr(fz.model[-1], "locqual"):
            assert not any(isinstance(k, Conv) and hasattr(k, "bn") for k in fz.model[-1].locqual.modules()), f"{label}: locqual BN unfused"
        o_fz_sq, o_fz_odd = fz(x_sq)[0], fz(x_odd)[0]
        assert torch.allclose(o_fz_sq[:, 4:], out_sq[:, 4:], atol=1e-4), f"{label}: fused sq cls mismatch"
        assert torch.allclose(o_fz_sq[:, :4], out_sq[:, :4], atol=5e-3, rtol=2e-3), f"{label}: fused sq box mismatch"
        assert torch.allclose(o_fz_odd[:, 4:], out_odd[:, 4:], atol=1e-4), f"{label}: fused odd cls mismatch"
        assert torch.allclose(o_fz_odd[:, :4], out_odd[:, :4], atol=5e-3, rtol=2e-3), f"{label}: fused odd box mismatch"

        # Native FP16 half+fuse and fuse+half checks on square & odd 224x256
        hf1 = copy.deepcopy(ev).half().fuse(verbose=False)
        o_hf1_sq = hf1(x_sq.half())[0].float()
        o_hf1_odd = hf1(x_odd.half())[0].float()
        assert torch.isfinite(o_hf1_sq).all() and torch.isfinite(o_hf1_odd).all(), f"{label}: NaN in half+fuse"
        assert torch.allclose(o_hf1_sq[:, 4:], out_sq[:, 4:], atol=1e-2, rtol=5e-2), f"{label}: half+fuse cls sq mismatch"
        assert torch.allclose(o_hf1_odd[:, 4:], out_odd[:, 4:], atol=1e-2, rtol=5e-2), f"{label}: half+fuse cls odd mismatch"
        hf2 = copy.deepcopy(ev).fuse(verbose=False).half()
        o_hf2_b1 = hf2(x_sq[:1].half())[0].float()
        assert torch.isfinite(o_hf2_b1).all() and torch.allclose(o_hf2_b1[:, 4:], out_sq[:1, 4:], atol=1e-2, rtol=5e-2), f"{label}: fuse+half b=1"

        # Exact deployed params & GFLOPs@640 after fuse() within <= +10% budget
        eff = efficiency.params_flops(ev, 640)
        dp = 100.0 * (eff["params_M"] - base_eff["params_M"]) / base_eff["params_M"]
        df = 100.0 * (eff["GFLOPs@640"] - base_eff["GFLOPs@640"]) / base_eff["GFLOPs@640"]
        assert dp <= 10.0 and df <= 10.0, f"{label}: exceeds +10% budget ({dp:.2f}%, {df:.2f}%)"
        if mod_list != ["divdet", "locqual"]:
            assert abs(dp) < 1e-6 and abs(df) < 1e-6, f"{label}: baseline must have 0 inference overhead ({dp}%, {df}%)"
        diag = ev.diag_report() if hasattr(ev, "diag_report") else {}
        print(f"[check OK] {label} | {eff} | dParams={dp:+.2f}% dFLOPs={df:+.2f}% | diag={diag} | loss={float(loss.detach().sum()):.3f}")

    print("ALL ROUND-13 SELF-CHECKS PASSED")
