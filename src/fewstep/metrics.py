"""FID / KID / precision-recall on pytorch-fid Inception pool3 features.

Pipeline (frozen): uint8 NHWC images -> float /255 (== torchvision ToTensor on the PNG the official runner
would write) -> pytorch_fid.inception.InceptionV3([pool3], resize_input=True (bilinear to 299,
align_corners=False), normalize_input=True) with the FID Inception weights pt_inception-2015-12-05.
This is the same feature extractor the official evaluate/fid_score.py imports. Reference statistics:
the official fid_stats_cifar10_train_pytorch.npz (CIFAR-10 train, 50k), see README.
"""
import numpy as np
import torch
from scipy import linalg

from . import paths

FEATURE_DIM = 2048


class InceptionFeatures:
    def __init__(self, device="cuda"):
        from pytorch_fid.inception import InceptionV3

        self.model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[FEATURE_DIM]]).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, images_uint8, batch_size=500):
        feats = []
        for i in range(0, len(images_uint8), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(images_uint8[i:i + batch_size])).to(self.device)
            b = b.permute(0, 3, 1, 2).float() / 255.0
            f = self.model(b)[0]
            feats.append(f.squeeze(-1).squeeze(-1).double().cpu().numpy().astype(np.float32))
        return np.concatenate(feats, 0)


def stats(feats):
    f = feats.astype(np.float64)
    return f.mean(0), np.cov(f, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2):
    from pytorch_fid.fid_score import calculate_frechet_distance

    return float(calculate_frechet_distance(mu1, sigma1, mu2, sigma2))


@torch.inference_mode()
def frechet_distance_gpu(mu1, sigma1, mu2, sigma2, device="cuda"):
    """Same quantity as pytorch-fid's calculate_frechet_distance:
    |mu1-mu2|^2 + tr(S1) + tr(S2) - 2 tr sqrt(S1 S2), with tr sqrt(S1 S2) = sum sqrt(eig(sqrt(S1) S2 sqrt(S1)))
    (similar matrices, PSD), in float64 on the GPU. Cross-checked against the scipy sqrtm path (scripts/fid_cpu.py)."""
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    m1, m2, s1, s2 = t(mu1), t(mu2), t(sigma1), t(sigma2)
    w, v = torch.linalg.eigh((s1 + s1.T) / 2)
    r1 = (v * w.clamp(min=0).sqrt()) @ v.T
    ev = torch.linalg.eigvalsh(r1 @ s2 @ r1)
    tr_covmean = ev.clamp(min=0).sqrt().sum()
    return float((m1 - m2).pow(2).sum() + s1.trace() + s2.trace() - 2 * tr_covmean)


def load_reference_stats(path=None):
    d = np.load(path or paths.FID_STATS)
    return d["mu"], d["sigma"]


def fid_from_feats(feats, ref=None):
    mu_r, s_r = ref if ref is not None else load_reference_stats()
    mu, s = stats(feats)
    return frechet_distance(mu, s, mu_r, s_r)


@torch.inference_mode()
def kid(feats_g, feats_r, num_subsets=100, subset_size=1000, seed=0, device="cuda"):
    """Unbiased MMD^2 with polynomial kernel k(x,y) = (x.y/d + 1)^3 (Binkowski et al. 2018),
    averaged over random subsets (same estimator as torch-fidelity / clean-fid). float64 on GPU."""
    rng = np.random.default_rng(seed)
    d = feats_g.shape[1]
    m = min(subset_size, len(feats_g), len(feats_r))
    G = torch.as_tensor(feats_g, dtype=torch.float64, device=device)
    Rr = torch.as_tensor(feats_r, dtype=torch.float64, device=device)
    vals = []
    for _ in range(num_subsets):
        x = G[torch.as_tensor(rng.choice(len(feats_g), m, replace=False), device=device)]
        y = Rr[torch.as_tensor(rng.choice(len(feats_r), m, replace=False), device=device)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        a = (kxx.sum() - kxx.trace()) / (m * (m - 1))
        b = (kyy.sum() - kyy.trace()) / (m * (m - 1))
        c = kxy.mean()
        vals.append(float(a + b - 2 * c))
    vals = np.array(vals)
    return float(vals.mean()), float(vals.std())


@torch.inference_mode()
def _kth_nn_radius(x, k, device, chunk=2500):
    """Distance from each row of x to its k-th nearest other row (chunked, exact)."""
    x = torch.from_numpy(x).to(device, torch.float64)
    radii = []
    for i in range(0, len(x), chunk):
        d = torch.cdist(x[i:i + chunk], x)
        # k+1 smallest because the point itself (distance 0) is included
        radii.append(d.kthvalue(k + 1, dim=1).values)
    return torch.cat(radii)


@torch.inference_mode()
def _covered(query, support, radii, device, chunk=2500):
    q = torch.from_numpy(query).to(device, torch.float64)
    s = torch.from_numpy(support).to(device, torch.float64)
    out = []
    for i in range(0, len(q), chunk):
        d = torch.cdist(q[i:i + chunk], s)
        out.append((d <= radii[None, :]).any(dim=1))
    return torch.cat(out).float().mean().item()


def precision_recall(feats_real, feats_gen, k=3, device="cuda"):
    """Improved precision/recall (Kynkaanniemi et al. 2019) with k-NN balls, chunked exact distances.
    NOTE: computed on Inception pool3 features (the original paper uses VGG-16 fc2 features)."""
    r_real = _kth_nn_radius(feats_real, k, device)
    r_gen = _kth_nn_radius(feats_gen, k, device)
    precision = _covered(feats_gen, feats_real, r_real, device)
    recall = _covered(feats_real, feats_gen, r_gen, device)
    return float(precision), float(recall)
