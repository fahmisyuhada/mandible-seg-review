"""
macf_lib.py - inti MACF (Margin-Aware Calibrated Fusion).

Ide:
  * tiap anggota k menghasilkan masker biner M_k -> jarak bertanda phi_k (mm, negatif di dalam).
  * phi_s = soft-min berbobot:  phi_min - tau * log( sum_k w_k * exp(-(phi_k - phi_min)/tau) )
        tau = 0   -> min keras atas anggota ber-bobot > 0   (= union)
        tau = inf -> rata-rata berbobot dari phi             (interpolasi bentuk)
  * masker akhir = { phi_s <= delta }   (delta dalam mm: > 0 melebarkan, < 0 mengikis)
  * (w, tau, delta) dikalibrasi - lihat 07_calibrate_and_evaluate.py.

Seluruh perhitungan inti hanya memakai numpy/scipy (+ SimpleITK hanya untuk I/O).
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import macf_config as C

BIG = 1.0e4  # jarak "tak hingga" untuk masker kosong (mm)


# ============================================================================== I/O
def _sitk():
    import SimpleITK as sitk  # impor malas supaya modul inti bisa diuji tanpa SimpleITK
    return sitk


def read_image(path):
    """-> (array[z,y,x], spacing_zyx). Konvensi sama dengan skrip evaluasi Anda (GetSpacing()[::-1])."""
    sitk = _sitk()
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    sp = tuple(float(s) for s in img.GetSpacing()[::-1])
    return arr, sp


def read_mask(path):
    arr, sp = read_image(path)
    return arr > 0, sp


def read_prob_fg(path):
    """Probabilitas foreground (kanal 1) dari .npz hasil `nnUNetv2_predict --save_probabilities`."""
    with np.load(str(path)) as z:
        p = z["probabilities"]
        return np.asarray(p[1], dtype=np.float32)


def write_mask_like(mask, ref_path, out_path):
    sitk = _sitk()
    ref = sitk.ReadImage(str(ref_path))
    out = sitk.GetImageFromArray(mask.astype(np.uint8))
    out.CopyInformation(ref)
    sitk.WriteImage(out, str(out_path))


# ============================================================================== id kasus
def dataset_dir(root: Path, dataset_id: str) -> Path:
    c = sorted(Path(root).glob(f"Dataset{dataset_id}_*"))
    if not c:
        raise FileNotFoundError(f"Dataset{dataset_id}_* tidak ditemukan di {root}")
    return c[0]


def list_cases(dataset_id: str, root: Path | None = None):
    d = dataset_dir(root or C.RAW, dataset_id) / "imagesTr"
    return sorted(p.name[: -len("_0000.nii.gz")] for p in d.glob("*_0000.nii.gz"))


def canon_from_ds(dataset_id: str, key: str) -> str:
    """Kunci kasus dataset -> id kanonik (pddca_<id001> / segrap_XXXX)."""
    if dataset_id == "001" and not key.startswith("pddca_"):
        return "pddca_" + key
    return key


def ds_key(dataset_id: str, cid: str) -> str:
    if dataset_id == "001" and cid.startswith("pddca_"):
        return cid[len("pddca_"):]
    return cid


def domain_of(cid: str) -> str:
    return "pddca" if cid.startswith("pddca_") else "segrap"


def universe_cases():
    """Semesta stacking = kasus Dataset003 (kanonik)."""
    return [canon_from_ds(C.UNIVERSE_DATASET_ID, k) for k in list_cases(C.UNIVERSE_DATASET_ID)]


def universe_image(cid):
    return dataset_dir(C.RAW, C.UNIVERSE_DATASET_ID) / "imagesTr" / f"{ds_key(C.UNIVERSE_DATASET_ID, cid)}_0000.nii.gz"


def universe_label(cid):
    return dataset_dir(C.RAW, C.UNIVERSE_DATASET_ID) / "labelsTr" / f"{ds_key(C.UNIVERSE_DATASET_ID, cid)}.nii.gz"


def ext_image(pid):
    for d in (C.EXT_IMAGES, C.EXT_LABELS):
        p = Path(d) / f"pat{pid}_0000.nii.gz"
        if p.exists():
            return p
    return Path(C.EXT_IMAGES) / f"pat{pid}_0000.nii.gz"


def ext_label(pid, rater):
    return Path(C.EXT_LABELS) / f"pat{pid}_{rater}.nii.gz"


# ============================================================================== split
def splits_dir():
    return C.WORK / "splits"


def make_assignment(pddca_ids, segrap_ids, seed=None, n_folds=None):
    """Fold per kasus, distratifikasi per domain, SAMA untuk semua dataset (anti-bocor)."""
    seed = C.SPLIT_SEED if seed is None else seed
    n_folds = n_folds or C.N_FOLDS
    rng = np.random.RandomState(seed)
    out = {}
    for ids in (sorted(pddca_ids), sorted(segrap_ids)):
        perm = rng.permutation(len(ids))
        for rank, i in enumerate(perm):
            out[ids[i]] = int(rank % n_folds)
    return out


def load_assignment():
    p = splits_dir() / "assignment.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} belum ada - jalankan 01_make_crossfit_splits.py dulu")
    return json.loads(p.read_text())


# ============================================================================== SDF / bbox
def signed_distance(m, sp):
    """Jarak bertanda (mm) ke permukaan; negatif di dalam. Level-set nol berada setengah voxel dari
    pusat voxel, sehingga {phi <= 0} == m persis."""
    m = np.asarray(m, bool)
    if not m.any():
        return np.full(m.shape, BIG, np.float32)
    h = 0.5 * min(sp)
    out = ndi.distance_transform_edt(~m, sampling=sp)
    if m.all():
        return np.full(m.shape, -BIG, np.float32)
    inn = ndi.distance_transform_edt(m, sampling=sp)
    return np.where(m, -(inn - h), out - h).astype(np.float32)


def bbox_of(masks, margin_vox):
    u = np.zeros(masks[0].shape, bool)
    for m in masks:
        u |= m
    if not u.any():
        return None
    sl = []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        idx = np.where(u.any(axis=other))[0]
        sl.append(slice(max(0, int(idx[0]) - margin_vox[ax]),
                        min(u.shape[ax], int(idx[-1]) + 1 + margin_vox[ax])))
    return tuple(sl)


# ============================================================================== grid
def simplex_grid(k, step):
    n = int(round(1.0 / step))
    rows = []
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            rows.append(tuple(c) + (n - sum(c),))
    return np.array(rows, float) / n


class Grid:
    def __init__(self, k, taus=None, deltas=None, step=None):
        self.k = k
        step = step or C.simplex_step_for(k)
        W = simplex_grid(k, step)
        u = np.full((1, k), 1.0 / k)
        if not (np.abs(W - u).sum(1) < 1e-9).any():
            W = np.vstack([W, u])
        self.W = W
        self.taus = list(C.TAUS_MM if taus is None else taus)
        if deltas is None:
            n = int(round((C.DELTA_MAX - C.DELTA_MIN) / C.DELTA_STEP))
            deltas = [round(C.DELTA_MIN + i * C.DELTA_STEP, 4) for i in range(n + 1)]
        self.deltas = np.array(deltas, float)
        self.d32 = self.deltas.astype(np.float32)

    @property
    def n_cells(self):
        return len(self.W) * len(self.taus)

    def cell(self, wi, ti):
        return wi * len(self.taus) + ti

    def cell_wt(self, c):
        T = len(self.taus)
        return self.W[c // T], self.taus[c % T]

    def find_cell(self, w, tau):
        w = np.asarray(w, float)
        wi = int(np.argmin(np.abs(self.W - w).sum(1)))
        if np.abs(self.W[wi] - w).sum() > 1e-6:
            raise KeyError(f"bobot {w} tidak ada pada grid")
        ti = [i for i, t in enumerate(self.taus) if (t == tau) or (math.isinf(t) and math.isinf(tau))]
        if not ti:
            raise KeyError(f"tau {tau} tidak ada pada grid")
        return self.cell(wi, ti[0])

    def label(self, c, members=None):
        w, tau = self.cell_wt(c)
        names = members or [f"m{i}" for i in range(self.k)]
        ws = ",".join(f"{n}={x:.2f}" for n, x in zip(names, w) if x > 0)
        ts = "inf" if math.isinf(tau) else f"{tau:g}"
        return f"w[{ws}] tau={ts}"

    def to_json(self):
        return dict(k=self.k, W=self.W.tolist(),
                    taus=["inf" if math.isinf(t) else t for t in self.taus],
                    deltas=self.deltas.tolist())

    @staticmethod
    def from_json(d):
        g = Grid.__new__(Grid)
        g.k = d["k"]
        g.W = np.array(d["W"], float)
        g.taus = [float("inf") if t == "inf" else float(t) for t in d["taus"]]
        g.deltas = np.array(d["deltas"], float)
        g.d32 = g.deltas.astype(np.float32)
        return g


# ============================================================================== fusi
def softmin_phi(Phi, w, tau):
    """Phi: [K, ...] float32; w: [K]; tau >= 0 (boleh inf). Anggota ber-bobot 0 diabaikan."""
    w = np.asarray(w, float)
    pos = w > 0
    P = Phi[pos]
    ww = w[pos] / w[pos].sum()
    if len(P) == 1:
        return P[0]
    if tau == 0:
        return P.min(axis=0)
    if math.isinf(tau):
        out = np.zeros(P.shape[1:], np.float32)
        for wk, pk in zip(ww, P):
            out += np.float32(wk) * pk
        return out
    pmin = P.min(axis=0)
    s = np.zeros_like(pmin)
    t = np.float32(tau)
    for wk, pk in zip(ww, P):
        s += np.float32(wk) * np.exp(-(pk - pmin) / t)
    return pmin - t * np.log(s)


def _cum_counts(vals, d32):
    """#(vals <= d32[j]) untuk semua j, lewat trik 'band' (tanpa sort seluruh array)."""
    nd = len(d32)
    below = int((vals < d32[0]).sum())
    band = vals[(vals >= d32[0]) & (vals <= d32[-1])]
    idx = np.searchsorted(d32, band, side="left")
    cnt = np.bincount(idx, minlength=nd)[:nd]
    return below + np.cumsum(cnt)


class CaseFusion:
    """Satu kasus: anggota -> SDF pada crop; tabel (P, TP) untuk seluruh grid; pembuat masker."""

    def __init__(self, masks, sp, extra=(), margin_mm=10.0):
        self.sp = tuple(sp)
        self.full_shape = masks[0].shape
        mv = tuple(int(math.ceil(margin_mm / s)) + 2 for s in self.sp)
        self.sl = bbox_of(list(masks) + list(extra), mv)
        if self.sl is None:
            raise ValueError("semua masker kosong")
        self.K = len(masks)
        self.masks = [np.asarray(m, bool)[self.sl] for m in masks]
        self.Phi = np.stack([signed_distance(m, self.sp) for m in self.masks])

    def crop(self, vol):
        return np.asarray(vol)[self.sl]

    def phi_s(self, w, tau):
        return softmin_phi(self.Phi, w, tau)

    def mask(self, w, tau, delta):
        return self.phi_s(w, tau) <= np.float32(delta)

    def embed(self, m):
        out = np.zeros(self.full_shape, bool)
        out[self.sl] = m
        return out

    def tables(self, grid: Grid, gts_full):
        """P[c, j] = |{phi_s <= delta_j}|;  TP[r, c, j] = |{phi_s <= delta_j} & GT_r|;  G[r]."""
        gts = [self.crop(g).astype(bool) for g in gts_full]
        flat = self.Phi.reshape(self.K, -1)
        active = flat.min(axis=0) <= grid.d32[-1]     # di luar ini tak mungkin masuk masker mana pun
        PA = np.ascontiguousarray(flat[:, active])
        gA = [g.reshape(-1)[active] for g in gts]
        nd = len(grid.d32)
        P = np.zeros((grid.n_cells, nd), np.int64)
        TP = np.zeros((len(gts), grid.n_cells, nd), np.int64)
        for c in range(grid.n_cells):
            w, tau = grid.cell_wt(c)
            ps = softmin_phi(PA, w, tau)
            P[c] = _cum_counts(ps, grid.d32)
            for r, g in enumerate(gA):
                TP[r, c] = _cum_counts(ps[g], grid.d32)
        G = np.array([int(np.asarray(g).astype(bool).sum()) for g in gts_full], np.int64)
        return P, TP, G


BASELINES = ["vote", "intersect", "probavg"]


def baseline_masks(masks, probs=None):
    K = len(masks)
    cnt = np.sum([np.asarray(m, bool) for m in masks], axis=0)
    out = {"vote": cnt * 2 > K, "intersect": cnt == K}
    if probs is not None:
        out["probavg"] = np.mean(probs, axis=0) > C.THRESH
    else:
        out["probavg"] = out["vote"]
    return out


def count_vs_gts(m, gts):
    return int(m.sum()), [int((m & g).sum()) for g in gts]


# ============================================================================== metrik
def _surface(m):
    from scipy.ndimage import binary_erosion, generate_binary_structure
    st = generate_binary_structure(m.ndim, 1)
    return m ^ binary_erosion(m, structure=st, iterations=1)


def _own_surface_metrics(a, b, sp):
    """Setara medpy.metric.binary.hd95 / assd (konektivitas 1; pooled percentile; mean dua arah)."""
    ba, bb = _surface(a), _surface(b)
    da = ndi.distance_transform_edt(~bb, sampling=sp)[ba]
    db = ndi.distance_transform_edt(~ba, sampling=sp)[bb]
    hd95 = float(np.percentile(np.hstack((da, db)), 95))
    assd = float(np.mean((da.mean(), db.mean())))
    return hd95, assd


def seg_metrics(pred, gt, sp, backend="auto"):
    """dsc, jc, precision, recall, hd95 (mm), assd (mm). pred/gt: bool 3D pada grid yang sama."""
    pred = np.asarray(pred, bool)
    gt = np.asarray(gt, bool)
    tp = float((pred & gt).sum())
    p, g = float(pred.sum()), float(gt.sum())
    res = dict(dsc=2 * tp / (p + g) if p + g else np.nan,
               jc=tp / (p + g - tp) if p + g - tp else np.nan,
               precision=tp / p if p else np.nan,
               recall=tp / g if g else np.nan)
    if p == 0 or g == 0:
        res.update(hd95=np.nan, assd=np.nan)
        return res
    if backend in ("auto", "medpy"):
        try:
            from medpy.metric import binary as mb
            res["dsc"] = float(mb.dc(pred, gt))
            res["jc"] = float(mb.jc(pred, gt))
            res["hd95"] = float(mb.hd95(pred, gt, voxelspacing=sp))
            res["assd"] = float(mb.assd(pred, gt, voxelspacing=sp))
            return res
        except ImportError:
            if backend == "medpy":
                raise
    res["hd95"], res["assd"] = _own_surface_metrics(pred, gt, sp)
    return res


# ============================================================================== tabel per kasus
def tables_dir(setname):
    return C.WORK / "tables" / setname


def save_meta(grid, members, setname_info=None):
    meta = dict(members=members, grid=grid.to_json(), baselines=BASELINES, thresh=C.THRESH)
    p = C.WORK / "tables" / "meta.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=1))
    return meta


def load_meta():
    p = C.WORK / "tables" / "meta.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} belum ada - jalankan 06_build_tables.py")
    meta = json.loads(p.read_text())
    return meta, Grid.from_json(meta["grid"])


def load_set(setname, meta=None):
    """Gabungkan tabel per kasus -> dict array. Urutan kasus = urutan nama berkas."""
    d = tables_dir(setname)
    files = sorted(d.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"tidak ada tabel di {d}")
    cases, P, TP, G, BP, BTP, raters = [], [], [], [], [], [], None
    for f in files:
        z = np.load(f, allow_pickle=False)
        cases.append(f.stem)
        P.append(z["P"]); TP.append(z["TP"]); G.append(z["G"])
        BP.append(z["BP"]); BTP.append(z["BTP"])
        raters = [str(x) for x in z["raters"]]
    return dict(cases=cases, P=np.stack(P), TP=np.stack(TP), G=np.stack(G),
                BP=np.stack(BP), BTP=np.stack(BTP), raters=raters)


def dsc_table(S):
    """-> DSC [n, R, C, nd] dan rata-rata antar rater [n, C, nd]."""
    num = 2.0 * S["TP"]
    den = S["P"][:, None, :, :] + S["G"][:, :, None, None]
    d = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return d, np.nanmean(d, axis=1)


def prf_table(S):
    P = S["P"][:, None, :, :].astype(float)
    TP = S["TP"].astype(float)
    G = S["G"][:, :, None, None].astype(float)
    prec = np.where(P > 0, TP / np.maximum(P, 1), np.nan)
    rec = np.where(G > 0, TP / np.maximum(G, 1), np.nan)
    return prec, rec


def baseline_dsc(S):
    """-> [n, nb] DSC baseline (rata-rata antar rater)."""
    num = 2.0 * S["BTP"]                       # [n, R, nb]
    den = S["BP"][:, None, :] + S["G"][:, :, None]
    return np.nanmean(np.where(den > 0, num / np.maximum(den, 1), np.nan), axis=1)


# ============================================================================== kalibrasi
def argmax_pref(score, absd):
    """argmax dengan tie-break ke |delta| terkecil. score & absd: array datar sama panjang."""
    return int(np.argmax(np.where(np.isnan(score), -np.inf, score) - 1e-7 * absd))


def fewshot_lopo(D, deltas, k, mode="full", fixed_cell=None, reps=20, seed=0):
    """
    Leave-one-patient-out few-shot. D: DSC [n, C, nd] (rata-rata antar rater).
    Untuk pasien p: pilih konfigurasi dari k pasien LAIN (label tersedia) -> nilai DSC pada p.
    mode 'full' : cari (w,tau,delta);  'delta_only': (w,tau)=fixed_cell, hanya cari delta.
    Mengembalikan DSC per pasien (rata-rata atas `reps` undian subset bila k < n-1).
    """
    n, Cn, nd = D.shape
    flat = D.reshape(n, Cn * nd)
    absd = np.tile(np.abs(deltas), Cn)
    rng = np.random.RandomState(seed)
    out = np.zeros(n)
    for p in range(n):
        others = [i for i in range(n) if i != p]
        subs = [others] if k >= len(others) else [rng.choice(others, k, replace=False) for _ in range(reps)]
        vals = []
        for sub in subs:
            score = flat[sub].mean(axis=0)
            if mode == "delta_only":
                j = argmax_pref(score.reshape(Cn, nd)[fixed_cell], np.abs(deltas))
                idx = fixed_cell * nd + j
            else:
                idx = argmax_pref(score, absd)
            vals.append(flat[p, idx])
        out[p] = float(np.mean(vals))
    return out


def paired_wilcoxon(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = a - b
    if len(d) == 0 or np.allclose(d, 0):
        return dict(n=int(len(d)), median_diff=0.0, p=1.0)
    return dict(n=int(len(d)), median_diff=float(np.median(d)), p=float(wilcoxon(a, b).pvalue))
