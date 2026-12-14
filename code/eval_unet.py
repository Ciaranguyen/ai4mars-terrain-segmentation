import argparse, json, os, tarfile, cv2, numpy as np, torch, torch.nn.functional as F
import segmentation_models_pytorch as smp, sys
P = '/content/drive/MyDrive/nhom15_mars'; sys.path.insert(0, P)
from metrics import confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--depth', type=int, default=5)
a = ap.parse_args()
OUT = f'{P}/runs/{a.name}'
if os.path.exists(f'{OUT}/test_metrics.json'):
    print(a.name, 'đã đánh giá test trước đó, bỏ qua'); raise SystemExit

TR = '/content/test_raw'
if not os.path.exists(TR):
    tarfile.open(f'{P}/test_raw.tar').extractall(TR)
ids = open(f'{P}/splits/test.txt').read().split()
dec = (256, 128, 64, 32, 16)[:a.depth]
model = smp.Unet('resnet18', encoder_weights=None, in_channels=1, classes=4,
                 encoder_depth=a.depth, decoder_channels=dec).cuda().eval()
model.load_state_dict(torch.load(f'{OUT}/best.pt', map_location='cuda'))

levels = ['min1', 'min2', 'min3']
cms = {l: np.zeros((len(ids), 4, 4), np.int64) for l in levels}
preds = np.zeros((len(ids), 1024, 1024), np.uint8)
with torch.no_grad():
    for i, sid in enumerate(ids):
        x = cv2.imread(f'{TR}/edr/{sid}.JPG', 0)
        x5 = cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        t = torch.from_numpy((x5 - 0.5) / 0.25)[None, None].cuda()
        with torch.amp.autocast('cuda'):
            logit = model(t)
        logit = F.interpolate(logit.float(), size=x.shape, mode='bilinear', align_corners=False)
        pr = logit.argmax(1)[0].cpu().numpy().astype(np.uint8)
        preds[i] = pr
        for l in levels:
            y = cv2.imread(f'{TR}/{l}/{sid}_merged.png', 0)
            cms[l][i] = confusion_matrix(y, pr)

out = {}
for l in levels:
    cm = cms[l].sum(0).astype(float); tp = np.diag(cm)
    iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    out[l] = {'pixel_acc': float(tp.sum() / cm.sum()), 'miou': float(np.nanmean(iou)),
              'iou': iou.round(4).tolist(), 'recall': (tp / cm.sum(1)).round(4).tolist()}
    print(f"{a.name} {l}: pixel acc {out[l]['pixel_acc']*100:.2f}%  mIoU {out[l]['miou']:.4f}  IoU {out[l]['iou']}")
np.savez_compressed(f'{OUT}/test_eval.npz', ids=np.array(ids), preds=preds,
                    **{f'cm_{l}': cms[l] for l in levels})
json.dump(out, open(f'{OUT}/test_metrics.json', 'w'), indent=1)
