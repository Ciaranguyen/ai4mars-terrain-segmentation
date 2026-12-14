import json, numpy as np, torch, torch.nn.functional as F
import segmentation_models_pytorch as smp

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_unet(P, name):
    args = json.load(open(f'{P}/runs/{name}/args.json'))
    depth = args.get('depth', 5)
    m = smp.Unet('resnet18', encoder_weights=None, in_channels=1, classes=4,
                 encoder_depth=depth, decoder_channels=(256, 128, 64, 32, 16)[:depth]).to(DEV).eval()
    m.load_state_dict(torch.load(f'{P}/runs/{name}/best.pt', map_location=DEV))
    return m


@torch.no_grad()
def predict(model, X512, out_size=1024, bs=8):
    """X512: (n, 512, 512) uint8 -> nhãn (n, out_size, out_size) uint8, cùng cách với eval_unet.py."""
    out = np.zeros((len(X512), out_size, out_size), np.uint8)
    for i in range(0, len(X512), bs):
        x = torch.from_numpy((X512[i:i + bs].astype(np.float32) / 255 - 0.5) / 0.25)[:, None].to(DEV)
        with torch.autocast(DEV, enabled=DEV == 'cuda'):
            lg = model(x)
        lg = F.interpolate(lg.float(), size=(out_size, out_size), mode='bilinear', align_corners=False)
        out[i:i + bs] = lg.argmax(1).cpu().numpy().astype(np.uint8)
    return out
