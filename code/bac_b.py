import os, json, tarfile, time, cv2, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import bac_a as A
from metrics import confusion_matrix

LEVELS = ['min1', 'min2', 'min3']


def load(P, name):
    d = np.load(f'{P}/feats/{name}.npz')
    return {k: d[k] for k in d.files}


def cols(F, tier):
    if tier in ('B0', 'B'):
        return F['F_local']
    if tier == 'B+':
        return np.hstack([F['F_local'], F['F_ctx']])
    if tier == 'B++':
        return np.hstack([F['F_local'], F['F_ctx'], F['F_wide']])
    raise ValueError(tier)


def make(tier, seed):
    if tier == 'B0':
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=500))
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=3, max_samples=0.2,
                                  class_weight='balanced', n_jobs=-1, random_state=seed)


def fit(tier, F, seed=42, imgs=None):
    m = F['H'].sum(1) > 0
    if imgs is not None:
        m &= np.isin(F['img'], imgs)
    clf = make(tier, seed)
    clf.fit(cols(F, tier)[m], F['H'][m].argmax(1))
    return clf


def cm_from_H(H, pred):
    cm = np.zeros((4, 4))
    for p in range(4):
        cm[:, p] = H[pred == p].sum(0)
    return cm


def _iou(cm):
    tp = np.diag(cm)
    with np.errstate(invalid='ignore', divide='ignore'):
        return tp / (cm.sum(0) + cm.sum(1) - tp)


def summary(cm):
    tp = np.diag(cm); iou = _iou(cm)
    with np.errstate(invalid='ignore', divide='ignore'):
        rec = tp / cm.sum(1)
    return dict(miou=float(np.nanmean(iou)), iou=np.round(iou, 4).tolist(),
                recall=np.round(rec, 4).tolist(), pixel_acc=float(tp.sum() / cm.sum()),
                miou_3class=float(np.nanmean(_iou(A.merge3(cm)))))


def val_eval(F, pred):
    return summary(cm_from_H(F['H'], pred))


def test_raw(P, TR='/content/test_raw'):
    if not os.path.exists(TR):
        tarfile.open(f'{P}/test_raw.tar').extractall(TR)
    return TR


def test_eval(P, label_maps_512, out_dir, ids, TR='/content/test_raw'):
    TR = test_raw(P, TR)
    os.makedirs(out_dir, exist_ok=True)
    cms = {l: np.zeros((len(ids), 4, 4), np.int64) for l in LEVELS}
    preds = np.zeros((len(ids), 1024, 1024), np.uint8)
    for i, sid in enumerate(ids):
        pr = cv2.resize(label_maps_512[i].astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST)
        preds[i] = pr
        for l in LEVELS:
            cms[l][i] = confusion_matrix(cv2.imread(f'{TR}/{l}/{sid}_merged.png', 0), pr, 4)
    out = {l: summary(cms[l].sum(0).astype(float)) for l in LEVELS}
    np.savez_compressed(f'{out_dir}/test_eval.npz', ids=np.array(ids), preds=preds,
                        **{f'cm_{l}': cms[l] for l in LEVELS})
    json.dump(out, open(f'{out_dir}/test_metrics.json', 'w'), indent=1)
    return out


def paint(F, pred):
    maps = np.zeros(F['seg'].shape, np.uint8)
    for i in range(len(maps)):
        maps[i] = pred[F['img'] == i][F['seg'][i]]
    return maps
