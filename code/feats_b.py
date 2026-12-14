import cv2, numpy as np
from scipy import sparse
from skimage.segmentation import slic
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from multiprocessing import Pool
import bac_a as A

N_SEG, COMPACT = 800, 0.1
GLCM_PROPS = ['contrast', 'homogeneity', 'energy', 'correlation', 'dissimilarity']
LOCAL_NAMES = (A.FEATS + ['int_std', 'int_p10', 'int_p50', 'int_p90']
               + [f'glcm_{p}_d{d}' for d in (1, 3) for p in GLCM_PROPS]
               + [f'lbp_{i}' for i in range(10)] + ['sobel'])
CTX_KEYS = [0, 1, 5, 6, 11, 12, 13, 31]


def glcm_feats(patch, dists=(1, 3)):
    if patch.size < 4 or patch.min() == patch.max():
        return np.zeros(len(GLCM_PROPS) * len(dists))
    g = graycomatrix(patch, distances=list(dists), angles=[0, np.pi / 2], levels=16,
                     symmetric=True, normed=True)
    out = []
    for di in range(len(dists)):
        for p in GLCM_PROPS:
            out.append(np.nan_to_num(graycoprops(g, p)[di].mean()))
    return np.array(out)


def compute_image(x, y, cfg):
    xp = A.preprocess(x, cfg)
    seg = slic(xp.astype(np.float32) / 255, n_segments=N_SEG, compactness=COMPACT,
               channel_axis=None, start_label=0).astype(np.int32)
    n = seg.max() + 1
    e = cv2.Canny(xp, *cfg['canny']) > 0
    fa = A.region_features(xp, seg, e)

    flat = seg.ravel(); xf = x.astype(np.float32).ravel()
    order = np.argsort(flat, kind='stable'); bounds = np.searchsorted(flat[order], np.arange(n + 1))
    vals = [xf[order[bounds[i]:bounds[i + 1]]] for i in range(n)]
    fint = np.array([[v.std(), *np.percentile(v, [10, 50, 90])] if v.size else [0] * 4 for v in vals])

    q = (xp // 16).astype(np.uint8)
    ys, xs = np.divmod(order, x.shape[1])
    fg = np.zeros((n, 10))
    for i in range(n):
        yy, xx = ys[bounds[i]:bounds[i + 1]], xs[bounds[i]:bounds[i + 1]]
        if yy.size == 0:
            continue
        cy, cx = int(yy.mean()), int(xx.mean())
        y0, y1 = max(yy.min(), cy - 32), min(yy.max() + 1, cy + 32)
        x0, x1 = max(xx.min(), cx - 32), min(xx.max() + 1, cx + 32)
        fg[i] = glcm_feats(q[y0:y1, x0:x1])

    lbp = local_binary_pattern(xp, 8, 1, method='uniform').astype(np.int64).ravel()
    flbp = np.bincount(flat * 10 + lbp, minlength=n * 10).reshape(n, 10).astype(np.float64)
    flbp /= np.maximum(flbp.sum(1, keepdims=True), 1)
    sob = cv2.magnitude(cv2.Sobel(xp, cv2.CV_32F, 1, 0), cv2.Sobel(xp, cv2.CV_32F, 0, 1)).ravel()
    area = np.bincount(flat, minlength=n).astype(np.float64)
    fsob = np.bincount(flat, weights=sob, minlength=n) / np.maximum(area, 1)
    F_local = np.column_stack([fa, fint, fg, flbp, fsob]).astype(np.float32)

    pairs = np.concatenate([np.stack([seg[:, 1:].ravel(), seg[:, :-1].ravel()], 1),
                            np.stack([seg[1:].ravel(), seg[:-1].ravel()], 1)])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    Adj = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    Adj = ((Adj + Adj.T) > 0).astype(np.float32)
    A2 = ((Adj @ Adj) > 0).astype(np.float32) - Adj
    A2.setdiag(0); A2.eliminate_zeros(); A2 = (A2 > 0).astype(np.float32)
    K = F_local[:, CTX_KEYS]
    m1 = (Adj @ K) / np.maximum(np.asarray(Adj.sum(1)), 1)
    m2 = (A2 @ K) / np.maximum(np.asarray(A2.sum(1)), 1)
    glob = np.array([*np.percentile(xf, [10, 50, 90]), fa[:, 1].mean()])
    F_ctx = np.column_stack([m1, m2, K - m1, np.tile(glob, (n, 1))]).astype(np.float32)

    cy = (np.bincount(flat, weights=np.repeat(np.arange(x.shape[0]), x.shape[1]), minlength=n)
          / np.maximum(area, 1)).astype(int)
    cx = (np.bincount(flat, weights=np.tile(np.arange(x.shape[1]), x.shape[0]), minlength=n)
          / np.maximum(area, 1)).astype(int)
    xpf = xp.astype(np.float32); m1i = cv2.blur(xpf, (7, 7))
    lstd = np.sqrt(np.maximum(cv2.blur(xpf * xpf, (7, 7)) - m1i * m1i, 0)); ef = e.astype(np.float32)
    wide = []
    for k in (64, 128, 256):
        for mp in (xpf, lstd, ef):
            wide.append(cv2.blur(mp, (k, k), borderType=cv2.BORDER_REFLECT)[cy, cx])
    for cell in (64, 128):
        gr = x.shape[0] // cell
        G = np.array([[glcm_feats(q[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell], dists=(1,))[:4]
                       for j in range(gr)] for i in range(gr)])
        wide.extend(G[np.minimum(cy // cell, gr - 1), np.minimum(cx // cell, gr - 1)].T)
    F_wide = np.column_stack(wide).astype(np.float32)

    if y is not None:
        m = y.ravel() != 255
        H = np.bincount(flat[m] * 4 + y.ravel()[m].astype(np.int64), minlength=n * 4).reshape(n, 4)
    else:
        H = np.zeros((n, 4), np.int64)
    return F_local, F_ctx, F_wide, H.astype(np.int32), seg


def _job(args):
    return compute_image(*args)


def extract(X, Y, cfg, workers=2, keep_seg=False):
    Ys = Y if Y is not None else [None] * len(X)
    with Pool(workers) as p:
        out = p.map(_job, [(x, y, cfg) for x, y in zip(X, Ys)], chunksize=4)
    res = dict(F_local=np.concatenate([o[0] for o in out]), F_ctx=np.concatenate([o[1] for o in out]),
               F_wide=np.concatenate([o[2] for o in out]), H=np.concatenate([o[3] for o in out]),
               img=np.concatenate([np.full(len(o[3]), i, np.int32) for i, o in enumerate(out)]))
    if keep_seg:
        res['seg'] = np.stack([o[4].astype(np.int16) for o in out])
    return res
