"""Bounded exact nearest-neighbour search shared by both PDF detectors and the index."""
import os
import sys
import subprocess

import torch


def device(request):
    if request == 'cpu':
        return request
    available = {'cuda': torch.cuda.is_available(), 'mps': torch.backends.mps.is_available()}
    if request == 'auto':
        return next((name for name, ok in available.items() if ok), 'cpu')
    if not available.get(request):
        raise ValueError(f'SA_DEVICE={request!r} invalid or unavailable; choose auto, cpu, mps or cuda')
    return request


def memory_profile():
    value = os.getenv('SA_MEMORY_GB', 'auto')
    if value in ('8', '16'):
        return int(value)
    if value != 'auto':
        raise ValueError('SA_MEMORY_GB must be auto, 8 or 16')
    try:
        if sys.platform == 'darwin':
            size = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize']))
        else:
            size = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        return 16 if size >= 16 * 2**30 else 8
    except (OSError, ValueError, subprocess.SubprocessError):
        return 8


DEV = device(os.getenv('SA_DEVICE', 'auto'))
# Kornia SIFT includes operators with incomplete Metal coverage.
FEATURE_DEVICE = 'cuda' if DEV == 'cuda' else 'cpu'
GB = memory_profile()
ROWS, COLS = (256, 8192) if GB == 8 else (512, 16384)


def merge(best, scores, offset, k, largest):
    """Only a tile's top k can contribute to the global top k."""
    values, ids = scores.topk(min(k, scores.size(1)), largest=largest)
    ids += offset
    if best is None:
        return values, ids
    values = torch.cat((best[0], values), 1)
    ids = torch.cat((best[1], ids), 1)
    values, order = values.topk(min(k, values.size(1)), largest=largest)
    return values, ids.gather(1, order)


def distance(x, y):
    if x.device.type != 'mps':
        return torch.cdist(x, y, compute_mode='use_mm_for_euclid_dist')
    # Equivalent to cdist(p=2), without relying on the MPS cdist kernel.
    d = (x @ y.T).mul_(-2)
    return d.add_(x.square().sum(1, keepdim=True)).add_(y.square().sum(1)).clamp_min_(0).sqrt_()


@torch.no_grad()
def lowe(D, K, src, gap, ratio):
    """K columns: region, x, y (already mapped back for mirrored features)."""
    pairs = []
    if len(D) >= 2 and len(src):
        for c in src.split(ROWS):
            x, a = D[c].to(DEV), K[c].to(DEV)
            best = None
            for start in range(0, len(D), COLS):
                b = K[start:start + COLS].to(DEV)
                dist = distance(x, D[start:start + COLS].to(DEV))
                delta = (a[:, 1:2] - b[:, 1]).square_()
                delta.add_((a[:, 2:3] - b[:, 2]).square_())
                dist.masked_fill_((a[:, :1] == b[:, 0]) & (delta < gap ** 2), 9)
                best = merge(best, dist, start, 2, False)
                del dist, delta
            v, j = (t.to(src.device) for t in best)
            good = v[:, 0] < ratio * v[:, 1]
            pairs.append(torch.stack([c[good], j[good, 0]], 1))
    return torch.cat(pairs).cpu().numpy() if pairs else torch.empty(0, 2, dtype=torch.long).numpy()


def panel_matches(V, threshold):
    # Keep row-major order: the first accepted pair suppresses later duplicates.
    rows = ROWS if len(V) <= COLS else 1
    for start in range(0, len(V), rows):
        a = V[start:start + rows].to(DEV)
        for offset in range(0, len(V), COLS):
            scores = (a @ V[offset:offset + COLS].to(DEV).T).cpu()
            for i, row in enumerate(scores):
                for j in (row > threshold).nonzero().flatten().tolist():
                    yield start + i, offset + j, float(row[j])
