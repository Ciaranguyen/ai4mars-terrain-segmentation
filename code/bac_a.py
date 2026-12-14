import cv2, numpy as np
from scipy import ndimage as ndi
from multiprocessing import Pool

DEFAULT = dict(clahe_tile=8, clahe_clip=2.0, denoise='median', block=4,
               morph=True, canny=(50, 150), min_area=64)
FEATS = ['mean', 'tex', 'ycen', 'area', 'circ', 'edge', 'contrast']


def preprocess(x, c):
    if c['clahe_tile']:
        x = cv2.createCLAHE(c['clahe_clip'], (c['clahe_tile'], c['clahe_tile'])).apply(x)
    if c['denoise'] == 'gaussian':
        x = cv2.GaussianBlur(x, (5, 5), 0)
    elif c['denoise'] == 'median':
        x = cv2.medianBlur(x, 5)
    elif c['denoise'] == 'bilateral':
        x = cv2.bilateralFilter(x, 7, 40, 7)
    return x


def threshold(x, c):
    otsu = lambda a: cv2.threshold(a, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    g = c['block']
    if g == 1:
        return otsu(x)
    h, w = x.shape
    b = np.zeros_like(x)
    for i in range(g):
        for j in range(g):
            ys = slice(i * h // g, (i + 1) * h // g)
            xs = slice(j * w // g, (j + 1) * w // g)
            blk = x[ys, xs]
            b[ys, xs] = (blk > x.mean()).astype(np.uint8) if blk.std() < 2 else otsu(blk)
    return (cv2.medianBlur(b * 255, 5) > 127).astype(np.uint8)


def regions(xp, c):
    b = threshold(xp, c)
    if c['morph']:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    e = cv2.Canny(xp, *c['canny']) > 0
    ed = cv2.dilate(e.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    R = np.zeros(xp.shape, np.int32)
    n = 0
    for v in (0, 1):
        k_, lab = cv2.connectedComponents(((b == v) & ~ed).astype(np.uint8), connectivity=4)
        lab = lab.astype(np.int32)
        R[lab > 0] = lab[lab > 0] + n
        n += k_ - 1
    sizes = np.bincount(R.ravel(), minlength=n + 1)
    small = sizes[R] < c['min_area']
    if not (R[~small] > 0).any():      # mọi vùng đều nhỏ: giữ nguyên, tránh gộp cả ảnh thành một vùng
        small = R == 0
    R[small] = 0
    if (R == 0).any() and (R > 0).any():
        idx = ndi.distance_transform_edt(R == 0, return_distances=False, return_indices=True)
        R = R[tuple(idx)]
    _, inv = np.unique(R, return_inverse=True)
    return inv.reshape(xp.shape).astype(np.int32), e


def region_features(xp, R, e):
    n = R.max() + 1
    xf = xp.astype(np.float32)
    s = lambda v: np.bincount(R.ravel(), weights=v.ravel(), minlength=n)
    area = np.bincount(R.ravel(), minlength=n).astype(np.float64)
    mean = s(xf) / area
    m1 = cv2.blur(xf, (7, 7))
    m2 = cv2.blur(xf * xf, (7, 7))
    tex = s(np.sqrt(np.maximum(m2 - m1 * m1, 0))) / area
    yy = np.broadcast_to(np.arange(xp.shape[0], dtype=np.float32)[:, None] / xp.shape[0], xp.shape)
    ycen = s(yy) / area
    edge = s(e.astype(np.float32)) / area
    bnd = (R != ndi.grey_erosion(R, size=3)) | (R != ndi.grey_dilation(R, size=3))
    per = s(bnd.astype(np.float32))
    circ = 4 * np.pi * area / np.maximum(per, 1) ** 2
    contrast = np.abs(mean - xf.mean())
    return np.stack([mean, tex, ycen, area / xp.size, circ, edge, contrast], 1)


def gt_hist(R, y, k=4):
    m = y != 255
    return np.bincount(R[m] * k + y[m].astype(np.int64), minlength=(R.max() + 1) * k).reshape(-1, k)


def _one(args):
    x, y, c = args
    xp = preprocess(x, c)
    R, e = regions(xp, c)
    F = region_features(xp, R, e)
    H = gt_hist(R, y) if y is not None else None
    return F, H, R


def extract(X, Y, c, workers=2, keep_R=False):
    Ys = Y if Y is not None else [None] * len(X)
    with Pool(workers) as p:
        out = p.map(_one, [(x, y, c) for x, y in zip(X, Ys)], chunksize=8)
    Fs = [o[0] for o in out]
    Hs = [o[1] for o in out]
    Rs = [o[2] for o in out] if keep_R else None
    return Fs, Hs, Rs


def rule(F, t):
    mean, tex, ycen, area, circ, edge, con = F.T
    tex = tex * (1 - t['y_corr'] * (1 - ycen))   # bù phối cảnh: vùng xa ở trên ảnh trông mịn hơn
    cls = np.zeros(len(F), np.int64)             # mặc định soil
    cls[(tex < t['sand_tex_max']) & (t['sand_dir'] * (mean - t['sand_mean']) > 0)] = 2
    cls[tex >= t['bed_tex_min']] = 1
    br = ((area <= t['br_area_max']) & (circ >= t['br_circ_min'])
          & (con >= t['br_con_min']) & (edge >= t['br_edge_min']))
    cls[br] = 3
    return cls


def cm_from(F, H, t):
    pred = rule(F, t)
    cm = np.zeros((4, 4))
    for p in range(4):
        cm[:, p] = H[pred == p].sum(0)
    return cm


def miou(cm):
    tp = np.diag(cm)
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    return float(np.nanmean(iou)), iou


def search(Fs, Hs, n_iter=3000, seed=42):
    F = np.concatenate(Fs)
    H = np.concatenate(Hs)
    q = lambda col, lo, hi: np.quantile(F[:, col], [lo, hi])
    rng = np.random.default_rng(seed)
    u = lambda lo_hi: rng.uniform(*lo_hi)
    rg = dict(tex=q(1, .05, .95), mean=q(0, .05, .95), area=q(3, .0, .5),
              circ=q(4, .1, .95), edge=q(5, .0, .9), con=q(6, .0, .95))
    best = (-1, None)
    for _ in range(n_iter):
        a, b = sorted([u(rg['tex']), u(rg['tex'])])
        t = dict(sand_tex_max=a, bed_tex_min=b, sand_mean=u(rg['mean']),
                 sand_dir=rng.choice([-1, 1]), y_corr=rng.uniform(0, 0.8),
                 br_area_max=u(rg['area']), br_circ_min=u(rg['circ']),
                 br_edge_min=u(rg['edge']), br_con_min=u(rg['con']))
        m, _ = miou(cm_from(F, H, t))
        if m > best[0]:
            best = (m, t)
    return best


def merge3(cm):
    # soil và sand gộp thành một lớp: thứ tự lớp mới là soil_sand, bedrock, big_rock
    M = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    return M @ cm @ M.T


def run_variant(c, Xf, Yf, Xv, Yv, n_iter=3000, workers=2):
    Ff, Hf, _ = extract(Xf, Yf, c, workers)
    fit_miou, t = search(Ff, Hf, n_iter)
    Fv, Hv, _ = extract(Xv, Yv, c, workers)
    cm = cm_from(np.concatenate(Fv), np.concatenate(Hv), t)
    m, iou = miou(cm)
    m3, _ = miou(merge3(cm))
    nreg = np.array([len(f) for f in Fv])
    return dict(fit_miou=fit_miou, val_miou=m, val_iou=iou.round(4).tolist(), val_miou_3class=m3,
                regions_per_img=float(nreg.mean()), theta=t, cm=cm)
