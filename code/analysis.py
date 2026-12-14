"""Thống kê và hình cho báo cáo/slide. Chạy run_all(P); phần nào thiếu dữ liệu thì bỏ qua và báo."""
import os, json, glob, time, tarfile, numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.stats import wilcoxon, spearmanr

NAMES = ['soil', 'bedrock', 'sand', 'big rock']
LEVELS = ['min1', 'min2', 'min3']
CLASS_COLORS = ['#c8a165', '#5f6f86', '#e8cf6a', '#d1342f']
CMAP = ListedColormap(CLASS_COLORS + ['#000000'])
TIER_COLOR = {'A': '#8c8c8c', "A'": '#a8a8a8', 'B0': '#7fa7d6', 'B': '#4c84c4', 'B+': '#2a62a8',
              'B++': '#163f7a', 'C-': '#e08a3c', 'C': '#c4501b', 'C nopre': '#7a3e9d'}
# Chi phí nhầm lẫn: hàng = nhãn thật, cột = dự đoán. Bỏ sót đá lớn là nguy hiểm nhất.
COST = np.array([[0, 1, 1, 2],
                 [1, 0, 1, 2],
                 [1, 1, 0, 2],
                 [10, 5, 10, 0]], dtype=float)

# bậc -> danh sách thư mục chứa test_eval.npz
TIERS = {
    'A': ['runs_b/A'], "A'": ['runs_b/Aprime'], 'B0': ['runs_b/B0_seed42'],
    'B': [f'runs_b/B_seed{s}' for s in (42, 43, 44)], 'B+': [f'runs_b/B+_seed{s}' for s in (42, 43, 44)],
    'B++': ['runs_b/B++_seed42'], 'C-': ['runs/Cminus_seed42'],
    'C': [f'runs/C_seed{s}' for s in (42, 43, 44)], 'C nopre': ['runs/C_nopretrain_seed42'],
}


def iou(cm):
    cm = np.asarray(cm, float); tp = np.diag(cm)
    with np.errstate(invalid='ignore', divide='ignore'):
        return tp / (cm.sum(0) + cm.sum(1) - tp)


def miou(cm):
    return float(np.nanmean(iou(cm)))


def merge3(cm):
    M = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    return M @ np.asarray(cm, float) @ M.T


def per_image_miou(cms):
    with np.errstate(invalid='ignore', divide='ignore'):
        tp = np.diagonal(cms, axis1=1, axis2=2).astype(float)
        u = cms.sum(1) + cms.sum(2) - tp
        v = np.where(u > 0, tp / np.where(u > 0, u, 1), np.nan)
    out = np.full(len(cms), np.nan); ok = ~np.all(np.isnan(v), 1)
    out[ok] = np.nanmean(v[ok], 1)
    return out, v


def risk(cm):
    cm = np.asarray(cm, float)
    return float((cm * COST).sum() / cm.sum() * 100)


def bootstrap_ci(cms, n=1000, seed=0):
    r = np.random.default_rng(seed); k = len(cms)
    vals = [miou(cms[r.integers(0, k, k)].sum(0)) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def holm(ps):
    ps = np.asarray(ps, float); adj = np.full(len(ps), np.nan)
    ok = np.where(~np.isnan(ps))[0]; m = len(ok); run = 0
    for rank, i in enumerate(ok[np.argsort(ps[ok])]):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def load_runs(P):
    data = {}
    for tier, dirs in TIERS.items():
        runs = [np.load(f'{P}/{d}/test_eval.npz') for d in dirs if os.path.exists(f'{P}/{d}/test_eval.npz')]
        if runs:
            data[tier] = [{l: r[f'cm_{l}'] for l in LEVELS} for r in runs]
    return data


def main_table(data):
    rows = {}
    for tier, runs in data.items():
        row = {}
        for l in LEVELS:
            ms = [miou(r[l].sum(0)) for r in runs]
            row[f'miou_{l}'] = (float(np.mean(ms)), float(np.std(ms)))
        r0 = runs[0]['min3'].sum(0)
        row['miou3class_min3'] = float(np.mean([miou(merge3(r['min3'].sum(0))) for r in runs]))
        row['iou_min3'] = np.nanmean([iou(r['min3'].sum(0)) for r in runs], 0).round(4).tolist()
        row['pixel_acc_min3'] = float(np.mean([np.trace(r['min3'].sum(0)) / r['min3'].sum() for r in runs]))
        cm = runs[0]['min3'].sum(0).astype(float)
        row['recall_bigrock_min3'] = float(np.mean([r['min3'].sum(0)[3, 3] / max(r['min3'].sum(0)[3].sum(), 1) for r in runs]))
        row['risk_min3'] = float(np.mean([risk(r['min3'].sum(0)) for r in runs]))
        row['ci95_min3_seed0'] = bootstrap_ci(runs[0]['min3'])
        row['n_seeds'] = len(runs)
        rows[tier] = row
    return rows


def tests(data):
    pairs = [('A', "A'"), ("A'", 'B0'), ('B0', 'B'), ('B', 'B+'), ('B+', 'B++'), ('B++', 'C'), ('C-', 'C'), ('B+', 'C')]
    out = []
    for a, b in pairs:
        if a not in data or b not in data:
            continue
        ma, _ = per_image_miou(data[a][0]['min3']); mb, _ = per_image_miou(data[b][0]['min3'])
        ok = ~np.isnan(ma) & ~np.isnan(mb)
        p = wilcoxon(mb[ok], ma[ok]).pvalue if ok.sum() > 5 else np.nan
        out.append({'pair': f'{a} -> {b}', 'n': int(ok.sum()), 'mean_diff': float(np.mean(mb[ok] - ma[ok])),
                    'median_diff': float(np.median(mb[ok] - ma[ok])), 'p': float(p)})
    ps = holm([o['p'] for o in out])
    for o, q in zip(out, ps):
        o['p_holm'] = float(q)
    br = []
    for a, b in [('B+', 'C'), ('A', 'C')]:
        if a in data and b in data:
            _, va = per_image_miou(data[a][0]['min3']); _, vb = per_image_miou(data[b][0]['min3'])
            has = data[a][0]['min3'][:, 3].sum(1) > 0
            ia, ib = np.nan_to_num(va[has, 3]), np.nan_to_num(vb[has, 3])
            br.append({'pair': f'big rock IoU {a} -> {b}', 'n_images_with_bigrock': int(has.sum()),
                       'mean_a': float(ia.mean()), 'mean_b': float(ib.mean()),
                       'p': float(wilcoxon(ib, ia).pvalue) if has.sum() > 5 else None})
    return out, br


def fig_waterfall(rows, P):
    order = [t for t in TIERS if t in rows and t != 'C nopre']
    m = [rows[t]['miou_min3'][0] for t in order]; s = [rows[t]['miou_min3'][1] for t in order]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(order, m, yerr=s, capsize=4, color=[TIER_COLOR[t] for t in order], edgecolor='none')
    for i, t in enumerate(order):
        ax.text(i, m[i] + 0.015, f'{m[i]:.3f}', ha='center', fontsize=9)
        if i:
            d = m[i] - m[i - 1]
            ax.annotate(f'{d:+.3f}', (i - 0.5, max(m[i], m[i - 1]) + 0.08), ha='center', fontsize=8,
                        color='#1a7f37' if d > 0 else '#b42318',
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none'))
    ax.set_ylim(0, 1.15); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_ylabel('mIoU, test min3')
    ax.set_title('Thang phân rã: mỗi bậc thêm đúng một yếu tố', pad=12)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{P}/figs/01_waterfall.png', dpi=200); plt.close(fig)


def fig_levels(rows, P):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for t in rows:
        ax.plot(LEVELS, [rows[t][f'miou_{l}'][0] for l in LEVELS], marker='o', label=t, color=TIER_COLOR[t])
    ax.set_ylabel('mIoU'); ax.set_xlabel('Mức đồng thuận của chuyên gia trên tập test')
    ax.set_title('Hiệu năng tăng khi bỏ dần các pixel chuyên gia bất đồng')
    ax.legend(ncol=2, fontsize=8, frameon=False); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{P}/figs/02_label_levels.png', dpi=200); plt.close(fig)


def label_noise_fp(P, run='runs/C_seed42'):
    """Pixel bị đoán big rock sai ở min1: bao nhiêu phần trăm bị loại ở min3, tức vùng chuyên gia không thống nhất."""
    from bac_b import test_raw
    TR = test_raw(P)
    d = np.load(f'{P}/{run}/test_eval.npz'); ids = d['ids']; preds = d['preds']
    fp_tot = fp_void3 = valid1 = void3_of_valid1 = 0
    for i, sid in enumerate(ids):
        y1 = cv2.imread(f'{TR}/min1/{sid}_merged.png', 0); y3 = cv2.imread(f'{TR}/min3/{sid}_merged.png', 0)
        v1 = y1 != 255
        fp = (preds[i] == 3) & v1 & (y1 != 3)
        fp_tot += fp.sum(); fp_void3 += (fp & (y3 == 255)).sum()
        valid1 += v1.sum(); void3_of_valid1 += (v1 & (y3 == 255)).sum()
    return {'run': run, 'fp_bigrock_pixels_min1': int(fp_tot),
            'pct_fp_in_disputed_regions': float(100 * fp_void3 / max(fp_tot, 1)),
            'pct_all_min1_pixels_disputed': float(100 * void3_of_valid1 / max(valid1, 1))}


def robustness(P):
    from bac_b import summary
    import degrade
    rows, scat = {}, {}
    for cond, _ in degrade.CONDITIONS:
        f = f'{P}/robust/AB_{cond}.npz'
        if not os.path.exists(f):
            continue
        d = np.load(f); fc = f'{P}/robust/C_{cond}.npz'
        dc = np.load(fc) if os.path.exists(fc) else None
        entry = {'psnr': float(np.nanmean(d['psnr'])), 'ssim': float(d['ssim'].mean())}
        for t in ['A', 'B', 'B+']:
            entry[t] = miou(d[f'{t}__min3'].sum(0))
            scat.setdefault(t, []).append((d['ssim'], per_image_miou(d[f'{t}__min3'])[0]))
        if dc is not None:
            cs = [k for k in dc.files if k.startswith('C_seed') and k.endswith('__min3')]
            if cs:
                entry['C'] = float(np.mean([miou(dc[k].sum(0)) for k in cs]))
                scat.setdefault('C', []).append((dc['ssim'], np.nanmean([per_image_miou(dc[k])[0] for k in cs], 0)))
            if 'Cminus_seed42__min3' in dc.files:
                entry['C-'] = miou(dc['Cminus_seed42__min3'].sum(0))
        rows[cond] = entry
    corr = {}
    for t, lst in scat.items():
        s = np.concatenate([a for a, _ in lst]); m = np.concatenate([b for _, b in lst]); ok = ~np.isnan(m)
        rho = spearmanr(s[ok], m[ok])
        corr[t] = {'spearman_ssim_vs_miou': float(rho.correlation), 'p': float(rho.pvalue), 'n': int(ok.sum())}
    return rows, corr, scat


def fig_robust(rows, clean, P):
    if not rows:
        return
    conds = ['clean'] + list(rows)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for t in ['A', 'B', 'B+', 'C-', 'C']:
        if t not in clean:
            continue
        ys = [clean[t]] + [rows[c].get(t, np.nan) for c in rows]
        ax.plot(conds, ys, marker='o', label=t, color=TIER_COLOR[t])
    ax.set_ylabel('mIoU, test min3'); ax.set_title('Độ bền trước suy giảm chất lượng ảnh')
    ax.tick_params(axis='x', rotation=35); ax.legend(frameon=False, ncol=5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{P}/figs/03_robustness.png', dpi=200); plt.close(fig)


def fig_scatter(scat, corr, P):
    ts = [t for t in ['A', 'B', 'B+', 'C'] if t in scat]
    if not ts:
        return
    fig, axs = plt.subplots(1, len(ts), figsize=(3.4 * len(ts), 3.4), sharey=True)
    for ax, t in zip(np.atleast_1d(axs), ts):
        s = np.concatenate([a for a, _ in scat[t]]); m = np.concatenate([b for _, b in scat[t]])
        ax.scatter(s, m, s=3, alpha=0.25, color=TIER_COLOR[t])
        ax.set_title(f"{t}: Spearman ρ = {corr[t]['spearman_ssim_vs_miou']:.2f}", fontsize=10)
        ax.set_xlabel('SSIM so với ảnh gốc')
    np.atleast_1d(axs)[0].set_ylabel('mIoU từng ảnh')
    fig.tight_layout(); fig.savefig(f'{P}/figs/04_ssim_vs_miou.png', dpi=200); plt.close(fig)


def fig_curves(P, lc):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for n, c in [('C_seed42', '#c4501b'), ('C_seed43', '#d9773f'), ('C_seed44', '#eba06f'), ('Cminus_seed42', '#7a3e9d')]:
        f = f'{P}/runs/{n}/history.json'
        if os.path.exists(f):
            h = json.load(open(f)); axs[0].plot([e['val_miou'] for e in h], label=n, color=c)
    axs[0].set_xlabel('epoch'); axs[0].set_ylabel('val mIoU'); axs[0].set_title('Huấn luyện U-Net')
    axs[0].legend(frameon=False, fontsize=8)
    if lc:
        ks = sorted(int(k) for k in lc)
        axs[1].plot(ks, [lc[str(k)] if str(k) in lc else lc[k] for k in ks], marker='o', color=TIER_COLOR['B+'])
        axs[1].set_xscale('log'); axs[1].set_xlabel('số ảnh huấn luyện, thang log'); axs[1].set_ylabel('val mIoU')
        axs[1].set_title('Learning curve của B+')
    for ax in axs:
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{P}/figs/05_training_curves.png', dpi=200); plt.close(fig)


def fig_split2(P):
    f = f'{P}/split2_summary.json'
    if not os.path.exists(f):
        return None
    s = json.load(open(f)); ts = list(s)
    x = np.arange(len(ts)); w = 0.38
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(x - w / 2, [s[t]['val_2s']['miou'] for t in ts], w, label='đầu nhiệm vụ, val_2s', color='#9aa5b1')
    ax.bar(x + w / 2, [s[t]['test_2s']['miou'] for t in ts], w, label='cuối nhiệm vụ, test_2s', color='#c4501b')
    ax.set_xticks(x, ts); ax.set_ylabel('mIoU'); ax.set_ylim(0, 1)
    ax.set_title('Dịch chuyển phân bố theo thời gian nhiệm vụ'); ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{P}/figs/06_split2.png', dpi=200); plt.close(fig)
    return s


def fig_failures(P, data):
    from bac_b import test_raw
    if 'A' not in data or 'C' not in data:
        return None
    TR = test_raw(P)
    ids = np.load(f'{P}/runs/C_seed42/test_eval.npz')['ids']
    ma, _ = per_image_miou(data['A'][0]['min3']); mc, _ = per_image_miou(data['C'][0]['min3'])
    nvalid = data['C'][0]['min3'].sum((1, 2))
    ok = (nvalid > 0.05 * 1024 * 1024) & ~np.isnan(ma) & ~np.isnan(mc)
    cmC = data['C'][0]['min3']
    fp_br = cmC[:, :3, 3].sum(1)
    scores = {
        'Cổ điển thắng': np.where(ok, ma - mc, -np.inf),
        'U-Net thắng': np.where(ok, mc - ma, -np.inf),
        'Cả hai cùng kém': np.where(ok, -np.maximum(ma, mc), -np.inf),
        'U-Net ảo giác big rock': np.where(ok, fp_br.astype(float), -np.inf),
    }
    cand, used = {}, set()
    for k, sc in scores.items():
        for i in np.argsort(-sc):
            if int(i) not in used:
                cand[k] = int(i); used.add(int(i)); break
    preds = {t: np.load(f'{P}/{TIERS[t][0]}/test_eval.npz')['preds'] for t in ['A', 'B+', 'C'] if t in data}
    cols = ['Ảnh', 'Nhãn min3'] + list(preds)
    fig, axs = plt.subplots(len(cand), len(cols), figsize=(2.6 * len(cols), 2.7 * len(cand)))
    info = {}
    for r, (title, i) in enumerate(cand.items()):
        sid = ids[i]
        img = cv2.imread(f'{TR}/edr/{sid}.JPG', 0); y = cv2.imread(f'{TR}/min3/{sid}_merged.png', 0)
        show = [img, np.where(y == 255, 4, y)] + [np.where(y == 255, 4, preds[t][i]) for t in preds]
        for c, im in enumerate(show):
            ax = axs[r, c]
            ax.imshow(im, cmap='gray' if c == 0 else CMAP, vmin=0, vmax=255 if c == 0 else 4, interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=10)
        axs[r, 0].set_ylabel(title, fontsize=10)
        info[title] = {'id': str(sid), 'miou_A': float(ma[i]), 'miou_C': float(mc[i])}
    fig.text(0.5, 0.005, 'Màu: soil nâu nhạt, bedrock xám xanh, sand vàng, big rock đỏ, đen là pixel không có nhãn hoặc bị loại',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f'{P}/figs/07_failure_cases.png', dpi=160); plt.close(fig)
    return info


def latency(P, rows, n=10):
    """Thời gian suy luận mỗi ảnh 512 trên CPU, một luồng xử lý, đã tính cả tiền xử lý và trích đặc trưng."""
    import joblib, bac_a as A, bac_b as B, feats_b as FB
    comp = json.load(open(f'{P}/bacA_components.json'))
    best = max(comp, key=lambda k: comp[k]['val_miou']); CFG, theta = comp[best]['cfg'], comp[best]['theta']
    X = np.load(f'{P}/cache512/test.npz')['X'][:n]
    out = {}
    t0 = time.perf_counter()
    for x in X:
        xp = A.preprocess(x, CFG); R, e = A.regions(xp, CFG); A.rule(A.region_features(xp, R, e), theta)[R]
    out['A'] = (time.perf_counter() - t0) / n * 1000
    for tier in ['B', 'B+']:
        fp = f'{P}/models_b/{tier}_seed42.joblib'
        if not os.path.exists(fp):
            continue
        clf = joblib.load(fp); clf.set_params(n_jobs=1)
        t0 = time.perf_counter()
        for x in X:
            Fl, Fc, Fw, _, seg = FB.compute_image(x, None, CFG)
            F = {'F_local': Fl, 'F_ctx': Fc, 'F_wide': Fw}
            clf.predict(B.cols(F, tier))[seg]
        out[tier] = (time.perf_counter() - t0) / n * 1000
    try:
        import torch, unet_io as U
        torch.set_num_threads(1); U.DEV = 'cpu'
        for tier, name in [('C', 'C_seed42'), ('C-', 'Cminus_seed42')]:
            if os.path.exists(f'{P}/runs/{name}/best.pt'):
                m = U.load_unet(P, name).cpu(); U.predict(m, X[:1], 512, 1)
                t0 = time.perf_counter(); U.predict(m, X, 512, 1)
                out[tier] = (time.perf_counter() - t0) / n * 1000
    except Exception as e:
        print('Bỏ qua đo thời gian U-Net:', e)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for t, ms in out.items():
        if t in rows:
            ax.scatter(ms, rows[t]['miou_min3'][0], s=70, color=TIER_COLOR[t], zorder=3)
            ax.annotate(t, (ms, rows[t]['miou_min3'][0]), xytext=(6, 4), textcoords='offset points')
    ax.set_xscale('log'); ax.set_xlabel('ms mỗi ảnh 512, CPU một luồng, thang log'); ax.set_ylabel('mIoU, test min3')
    ax.set_title('Đánh đổi độ chính xác và thời gian suy luận'); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{P}/figs/08_pareto.png', dpi=200); plt.close(fig)
    return out


def run_all(P):
    os.makedirs(f'{P}/figs', exist_ok=True)
    S = {}
    data = load_runs(P)
    print('Có dữ liệu cho các bậc:', list(data))
    rows = main_table(data); S['main_table'] = rows
    S['wilcoxon'], S['bigrock_tests'] = tests(data)
    fig_waterfall(rows, P); fig_levels(rows, P)
    ab = json.load(open(f'{P}/results_AB.json')) if os.path.exists(f'{P}/results_AB.json') else {}
    S['oracle_superpixel_val'] = ab.get('oracle_superpixel', {}).get('val', {}).get('miou')
    S['learning_curve_Bplus'] = ab.get('learning_curve_Bplus')
    fig_curves(P, S['learning_curve_Bplus'])
    try:
        S['label_noise_fp'] = label_noise_fp(P)
    except Exception as e:
        print('Bỏ qua phân tích nhiễu nhãn:', e)
    rob, corr, scat = robustness(P)
    S['robustness'] = rob; S['robust_corr'] = corr
    fig_robust(rob, {t: rows[t]['miou_min3'][0] for t in rows}, P); fig_scatter(scat, corr, P)
    S['split2'] = fig_split2(P)
    S['failure_cases'] = fig_failures(P, data)
    try:
        S['latency_ms'] = latency(P, rows)
    except Exception as e:
        print('Bỏ qua đo thời gian:', e)
    json.dump(S, open(f'{P}/summary.json', 'w'), indent=1, ensure_ascii=False, default=float)
    print_summary(S)
    return S


def print_summary(S):
    print('\nBẢNG CHÍNH, test min3')
    print(f"{'bậc':5s} {'mIoU':>14s} {'CI95':>15s} {'3 lớp':>6s} {'acc':>6s} {'rec BR':>6s} {'risk':>6s}  IoU từng lớp")
    for t, r in S['main_table'].items():
        m, s = r['miou_min3']; lo, hi = r['ci95_min3_seed0']
        print(f"{t:5s} {m:.4f} ± {s:.4f} [{lo:.3f}, {hi:.3f}] {r['miou3class_min3']:.3f} "
              f"{r['pixel_acc_min3']:.3f} {r['recall_bigrock_min3']:.3f} {r['risk_min3']:6.2f}  {r['iou_min3']}")
    print('\nmIoU theo mức nhãn min1 / min2 / min3')
    for t, r in S['main_table'].items():
        print(f"{t:5s} " + ' / '.join(f"{r[f'miou_{l}'][0]:.3f}" for l in LEVELS))
    print('\nWILCOXON ghép cặp theo ảnh, mIoU min3, hiệu chỉnh Holm')
    for o in S['wilcoxon']:
        print(f"{o['pair']:12s} n={o['n']} chênh TB {o['mean_diff']:+.4f} trung vị {o['median_diff']:+.4f} p={o['p']:.2e} p_holm={o['p_holm']:.2e}")
    for o in S['bigrock_tests']:
        print(o)
    for k in ['latency_ms', 'oracle_superpixel_val', 'learning_curve_Bplus', 'label_noise_fp', 'robust_corr', 'split2', 'failure_cases']:
        print(f'\n{k}:', json.dumps(S.get(k), ensure_ascii=False, default=float)[:1500])
    if S.get('robustness'):
        print('\nROBUSTNESS mIoU min3')
        for c, e in S['robustness'].items():
            print(f"{c:10s} PSNR {e['psnr']:5.1f} SSIM {e['ssim']:.3f} " + ' '.join(f"{t} {e[t]:.3f}" for t in ['A', 'B', 'B+', 'C-', 'C'] if t in e))
