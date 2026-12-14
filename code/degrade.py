import cv2, numpy as np

CONDITIONS = ([(f'gamma_{g}', ('gamma', g)) for g in (0.5, 0.7, 1.5, 1.8)]
              + [(f'noise_{s}', ('noise', s)) for s in (5, 10, 20)]
              + [(f'blur_{k}', ('blur', k)) for k in (5, 9, 15)])


def apply(x, spec, seed=0):
    """Suy giảm ảnh xám uint8 ở độ phân giải 512. Cùng seed cho cùng ảnh ở mọi bậc."""
    if spec is None:
        return x
    kind, v = spec
    if kind == 'gamma':
        lut = (np.linspace(0, 1, 256) ** v * 255).round().astype(np.uint8)
        return lut[x]
    if kind == 'noise':
        r = np.random.default_rng(seed)
        return np.clip(x.astype(np.float32) + r.normal(0, v, x.shape), 0, 255).astype(np.uint8)
    if kind == 'blur':
        k = np.zeros((v, v), np.float32)
        k[v // 2, :] = 1.0 / v
        return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    raise ValueError(kind)
