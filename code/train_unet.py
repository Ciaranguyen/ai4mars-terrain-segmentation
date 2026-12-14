import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--epochs', type=int, default=40)
p.add_argument('--bs', type=int, default=16)
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--weights', default='imagenet')
p.add_argument('--depth', type=int, default=5)
p.add_argument('--bigrock_frac', type=float, default=0.3)
p.add_argument('--train', default='train_sub')
p.add_argument('--val', default='val_sub')
p.add_argument('--root', default='/content/drive/MyDrive/nhom15_mars')
a = p.parse_args()

OUT = f'{a.root}/runs/{a.name}'; os.makedirs(OUT, exist_ok=True)
if os.path.exists(f'{OUT}/done.json'):
    print(a.name, 'đã train xong trước đó, bỏ qua'); raise SystemExit
json.dump(vars(a), open(f'{OUT}/args.json', 'w'), indent=2)
torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cudnn.benchmark = True
dev = 'cuda'

FREQ = np.array([37.24, 49.80, 12.03, 0.92])
CLASS_W = torch.tensor(np.median(FREQ) / FREQ, dtype=torch.float32, device=dev)

def load(n):
    d = np.load(f'{a.root}/cache512/{n}.npz'); return d['X'], d['Y']
Xtr, Ytr = load(a.train); Xva, Yva = load(a.val)

class DS(Dataset):
    def __init__(s, X, Y, train): s.X, s.Y, s.train = X, Y, train
    def __len__(s): return len(s.X)
    def __getitem__(s, i):
        x = s.X[i].astype(np.float32) / 255.0; y = s.Y[i].astype(np.int64)
        if s.train and np.random.rand() < 0.5:
            x = x[:, ::-1]; y = y[:, ::-1]
        x = (x - 0.5) / 0.25
        return torch.from_numpy(x.copy())[None], torch.from_numpy(y.copy())

has = (Ytr == 3).any((1, 2)); n1, n0 = has.sum(), (~has).sum()
w = np.where(has, a.bigrock_frac / n1, (1 - a.bigrock_frac) / n0)
g = torch.Generator().manual_seed(a.seed)
sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(w), True, generator=g)
wif = lambda wid: np.random.seed(a.seed * 100 + wid + int(time.time()) % 1000)
tl = DataLoader(DS(Xtr, Ytr, True), a.bs, sampler=sampler, num_workers=2,
                drop_last=True, pin_memory=True, worker_init_fn=wif)
vl = DataLoader(DS(Xva, Yva, False), a.bs, num_workers=2, pin_memory=True)

dec = (256, 128, 64, 32, 16)[:a.depth]
model = smp.Unet('resnet18', encoder_weights=None if a.weights == 'none' else 'imagenet',
                 in_channels=1, classes=4, encoder_depth=a.depth, decoder_channels=dec).to(dev)
ce = nn.CrossEntropyLoss(weight=CLASS_W, ignore_index=255)
dice = smp.losses.DiceLoss('multiclass', ignore_index=255)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
scaler = torch.amp.GradScaler('cuda')

start, best, hist = 0, -1.0, []
if os.path.exists(f'{OUT}/last.pt'):
    ck = torch.load(f'{OUT}/last.pt', map_location=dev, weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
    sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler'])
    start, best, hist = ck['epoch'] + 1, ck['best'], ck['hist']
    print(f'Tiếp tục từ epoch {start}, best val mIoU {best:.4f}')

@torch.no_grad()
def evaluate():
    model.eval(); cm = torch.zeros(16, dtype=torch.long, device=dev)
    for x, y in vl:
        x, y = x.to(dev), y.to(dev)
        with torch.amp.autocast('cuda'):
            pr = model(x).argmax(1)
        m = y != 255
        cm += torch.bincount(y[m] * 4 + pr[m], minlength=16)
    cm = cm.view(4, 4).double(); tp = cm.diag()
    iou = (tp / (cm.sum(0) + cm.sum(1) - tp)).cpu().numpy()
    return float(np.nanmean(iou)), iou.tolist()

for ep in range(start, a.epochs):
    model.train(); t0 = time.time(); tot = 0.0
    for x, y in tl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            out = model(x); loss = ce(out, y) + dice(out, y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item()
    sched.step()
    miou, iou = evaluate()
    hist.append({'epoch': ep, 'loss': tot / len(tl), 'val_miou': miou, 'val_iou': iou,
                 'sec': time.time() - t0})
    if miou > best:
        best = miou; torch.save(model.state_dict(), f'{OUT}/best.pt')
    ck = {'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
          'scaler': scaler.state_dict(), 'epoch': ep, 'best': best, 'hist': hist}
    torch.save(ck, f'{OUT}/last.tmp'); os.replace(f'{OUT}/last.tmp', f'{OUT}/last.pt')
    json.dump(hist, open(f'{OUT}/history.json', 'w'), indent=1)
    print(f'{a.name} ep {ep:2d} loss {tot/len(tl):.4f} val mIoU {miou:.4f} '
          f'IoU {[round(v, 3) for v in iou]} {time.time()-t0:.0f}s', flush=True)
json.dump({'best': best}, open(f'{OUT}/done.json', 'w'))
os.remove(f'{OUT}/last.pt')
print(a.name, 'xong. best val mIoU', best)
