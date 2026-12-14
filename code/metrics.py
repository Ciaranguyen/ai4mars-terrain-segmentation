import numpy as np

IGNORE = 255

def confusion_matrix(gt, pred, k=4, ignore=IGNORE):
    gt = np.asarray(gt); pred = np.asarray(pred)
    assert gt.shape == pred.shape, f'shape khác nhau {gt.shape} {pred.shape}'
    v = gt != ignore
    g = gt[v].astype(np.int64); p = pred[v].astype(np.int64)
    if p.size and (p.min() < 0 or p.max() >= k):
        raise ValueError('dự đoán có nhãn không hợp lệ tại pixel hợp lệ')
    return np.bincount(g * k + p, minlength=k * k).reshape(k, k)

def metrics_from_cm(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    with np.errstate(divide='ignore', invalid='ignore'):
        iou  = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        dice = np.where(2*tp + fp + fn > 0, 2*tp / (2*tp + fp + fn), np.nan)
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec  = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
    return {'iou': iou, 'dice': dice, 'precision': prec, 'recall': rec}

class SegEvaluator:
    def __init__(self, k=4, names=('soil', 'bedrock', 'sand', 'big_rock')):
        self.k = k; self.names = list(names)
        self.total = np.zeros((k, k), np.int64); self.cms = []; self.ids = []
    def update(self, gt, pred, image_id=None):
        cm = confusion_matrix(gt, pred, self.k)
        self.total += cm; self.cms.append(cm); self.ids.append(image_id)
    def aggregate(self):
        m = metrics_from_cm(self.total)
        out = {f'{k}/{n}': float(v) for k, vals in m.items() for n, v in zip(self.names, vals)}
        out.update({f'm{k}': float(np.nanmean(v)) for k, v in m.items()})
        return out
    def per_image(self, metric='iou'):
        return np.stack([metrics_from_cm(c)[metric] for c in self.cms])
    def per_image_mean(self, metric='iou'):
        a = self.per_image(metric); out = np.full(len(a), np.nan)
        ok = ~np.all(np.isnan(a), 1); out[ok] = np.nanmean(a[ok], 1); return out
    def images_with_class(self, c):
        return np.array([c_[c].sum() > 0 for c_ in self.cms])

def remap(arr, mapping, ignore=IGNORE):
    lut = np.full(256, ignore, np.uint8)
    for s, d in mapping.items(): lut[s] = d
    return lut[np.asarray(arr, np.uint8)]

MAP_3CLASS = {0: 0, 1: 1, 2: 0, 3: 2}
