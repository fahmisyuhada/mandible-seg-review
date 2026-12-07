"""
99_selftest_synthetic.py - uji mandiri pada data SINTETIS (tanpa GPU, tanpa nnU-Net, tanpa data asli).
Menguji: SDF, union==min, sel tunggal, mean-SDF, trik band vs brute force, metrik permukaan vs brute force,
identitas fold lintas dataset, 01/02/03/04/05(dry-run)/06/07 end-to-end, parser log 03b.
    python 99_selftest_synthetic.py
Semua direktori sementara dibuat di folder temp dan dihapus. Tidak menyentuh data Anda.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import macf_lib as L  # noqa: E402

ok_count = 0


def check(cond, msg):
    global ok_count
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        raise SystemExit(f"SELFTEST GAGAL: {msg}")
    ok_count += 1


# ----------------------------------------------------------------------------- 1. inti numerik
print("[1] inti numerik")
sp = (1.5, 0.5, 0.7)
shape = (40, 80, 70)


def blob(c, r):
    z, y, x = np.indices(shape)
    return (((z - c[0]) * sp[0] / r[0]) ** 2 + ((y - c[1]) * sp[1] / r[1]) ** 2 + ((x - c[2]) * sp[2] / r[2]) ** 2) <= 1


gt = blob((20, 40, 35), (14, 12, 12))
masks = [blob((20, 42, 35), (14, 12, 12)), blob((20, 40, 38), (14, 12, 12)), blob((20, 38, 33), (12, 10, 10))]
cf = L.CaseFusion(masks, sp, extra=[gt])
for m in masks:
    check(((L.signed_distance(m, sp) <= 0) == m).all(), "SDF: {phi<=0} == masker")
u = masks[0] | masks[1] | masks[2]
check((cf.embed(cf.mask([1 / 3] * 3, 0.0, 0.0)) == u).all(), "tau=0, delta=0 == union persis")
for tau in (0, 1.0, np.inf):
    check((cf.embed(cf.mask([0, 1, 0], tau, 0.0)) == masks[1]).all(), f"bobot one-hot == anggota (tau={tau})")
w = np.array([.5, .25, .25])
check(np.allclose(cf.phi_s(w, np.inf), (w[:, None, None, None] * cf.Phi).sum(0), atol=1e-4), "tau=inf == rata-rata SDF")
s = cf.phi_s(w, 2.0)
check((s >= cf.Phi.min(0) - 1e-4).all(), "soft-min >= min")
cf2 = L.CaseFusion([masks[0], masks[0]], sp)
check(np.allclose(cf2.phi_s([.5, .5], 3.0), cf2.Phi[0], atol=1e-4), "anggota identik -> phi_s == phi")
g = L.Grid(3)
P, TP, G = cf.tables(g, [gt])
bad = 0
for c in range(0, g.n_cells, 5):
    ww, tau = g.cell_wt(c)
    ps = cf.phi_s(ww, tau)
    for j, d in enumerate(g.d32):
        mm = ps <= d
        bad += (mm.sum() != P[c, j]) or ((mm & cf.crop(gt)).sum() != TP[0, c, j])
check(bad == 0, "trik band == brute force (P dan TP)")
from scipy.spatial import cKDTree  # noqa: E402
a, b = masks[0], gt
r = L.seg_metrics(a, b, sp, backend="own")
pa, pb = np.argwhere(L._surface(a)) * np.array(sp), np.argwhere(L._surface(b)) * np.array(sp)
da, db = cKDTree(pb).query(pa)[0], cKDTree(pa).query(pb)[0]
check(abs(r["hd95"] - np.percentile(np.r_[da, db], 95)) < 1e-6 and abs(r["assd"] - np.mean([da.mean(), db.mean()])) < 1e-6,
      "HD95/ASSD sendiri == brute force KD-tree")
v = L.fewshot_lopo(np.random.RandomState(0).rand(6, 4, 5), np.linspace(-1, 1, 5), 3, "full", reps=5)
check(v.shape == (6,) and np.isfinite(v).all(), "fewshot_lopo berjalan")

# ----------------------------------------------------------------------------- 2. proyek sintetis
print("[2] proyek sintetis end-to-end")
tmp = Path(tempfile.mkdtemp(prefix="macf_selftest_"))
try:
    shim = tmp / "shim"
    shim.mkdir()
    (shim / "SimpleITK.py").write_text('''
import numpy as np
class Image:
    def __init__(s, arr, sp=(1.,1.,1.)): s.arr=np.asarray(arr); s.sp=tuple(sp)
    def GetSpacing(s): return s.sp
    def CopyInformation(s, o): s.sp=o.sp
def ReadImage(p):
    z=np.load(str(p)); return Image(z["a"], tuple(z["sp"]))
def GetArrayFromImage(i): return i.arr
def GetImageFromArray(a): return Image(a)
def WriteImage(i, p):
    with open(str(p),"wb") as fh: np.savez(fh, a=i.arr, sp=np.array(i.sp))
''')
    base = tmp / "MAND"
    raw = base / "nnUNet_raw"
    work = base / "macf_work"
    shp = (24, 44, 40)
    spx = (2.0, 1.0, 1.0)  # (x,y,z) di SimpleITK
    rng = np.random.RandomState(1)

    def wr(path, arr, sp=spx):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            np.savez(fh, a=arr, sp=np.array(sp))

    def make_gt(i):
        z, y, x = np.indices(shp)
        c = (12 + rng.randn(), 22 + rng.randn() * 2, 20 + rng.randn() * 2)
        r = (7 + rng.rand() * 2, 10 + rng.rand() * 2, 9 + rng.rand() * 2)
        return ((((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2) <= 1).astype(np.uint8)

    pd_ids = [f"0522c{i:04d}" for i in range(10)]      # 10 PDDCA di 001, 9 di 003 (yang ke-10 hanya di 001)
    sg_ids = [f"segrap_{i:04d}" for i in range(20)]
    gts = {}
    for k in pd_ids + sg_ids:
        gts[k] = make_gt(k)
    for dsid, name, keys in [("001", "Dataset001_MandibleHealthy", pd_ids),
                             ("002", "Dataset002_MandibleSegRap", sg_ids),
                             ("003", "Dataset003_MandibleCombined", ["pddca_" + k for k in pd_ids[:9]] + sg_ids)]:
        for k in keys:
            kk = k.replace("pddca_", "")
            wr(raw / name / "imagesTr" / f"{k}_0000.nii.gz", rng.rand(*shp))
            wr(raw / name / "labelsTr" / f"{k}.nii.gz", gts[kk if kk in gts else k])
    ext_dir = base / "wallner_egger_processed"
    ext_ids = ["1", "2", "3", "4", "5", "6"]
    for pid in ext_ids:
        gt0 = make_gt(pid)
        wr(ext_dir / f"pat{pid}_0000.nii.gz", rng.rand(*shp))
        wr(ext_dir / f"pat{pid}_a.nii.gz", gt0)
        wr(ext_dir / f"pat{pid}_b.nii.gz", np.roll(gt0, 1, axis=1))
        gts[f"pat{pid}"] = gt0

    def fake_prob(gt, shift, grow):
        from scipy import ndimage as ndi
        m = np.roll(gt, shift, axis=1).astype(bool)
        d = ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)
        p1 = 1 / (1 + np.exp((d - grow) * 1.5)) * 0.98 + rng.rand(*shp) * 0.02
        return np.stack([1 - p1, p1]).astype(np.float16)

    env = dict(os.environ, MACF_BASE=str(base), MACF_WORK=str(work), PYTHONPATH=f"{shim}{os.pathsep}{HERE}",
               MACF_EPOCHS="5", MACF_EXT_PATS=",".join(ext_ids), MACF_SIMPLEX_STEP="0.5")

    def run(script, *a, must=True):
        p = subprocess.run([sys.executable, str(HERE / script), *a], env=env, capture_output=True, text=True, cwd=str(HERE))
        if must and p.returncode:
            print(p.stdout[-3000:], p.stderr[-3000:])
            raise SystemExit(f"SELFTEST GAGAL: {script} rc={p.returncode}")
        return p

    p = run("01_make_crossfit_splits.py")
    check("pelanggaran = 0" in p.stdout, "01: fold identik lintas dataset")
    spl = {n: json.loads((work / "splits" / f"{n}.json").read_text()) for n in
           ["Dataset001_MandibleHealthy", "Dataset002_MandibleSegRap", "Dataset003_MandibleCombined"]}
    v1 = {"pddca_" + k for k in spl["Dataset001_MandibleHealthy"][0]["val"]}
    v3 = {k for k in spl["Dataset003_MandibleCombined"][0]["val"] if k.startswith("pddca_")}
    check(v3 <= v1 and all(set(s["train"]).isdisjoint(s["val"]) for S in spl.values() for s in S),
          "val PDDCA fold-0: 003 subset 001; train/val saling lepas")

    # nnunetv2 palsu untuk uji 02 + do_split
    fake = tmp / "fakepkg" / "nnunetv2" / "training" / "nnUNetTrainer"
    (fake / "variants").mkdir(parents=True)
    for d in [fake.parent.parent, fake.parent, fake, fake / "variants"]:
        (d / "__init__.py").write_text("")
    (fake / "nnUNetTrainer.py").write_text("import inspect\nclass nnUNetTrainer:\n    def __init__(self, plans=None, configuration=None, fold=0, dataset_json=None, device=None):\n"
                                           "        self.my_init_kwargs={}\n"
                                           "        for k in inspect.signature(self.__init__).parameters.keys():\n"
                                           "            self.my_init_kwargs[k] = locals()[k]\n"
                                           "        self.fold=fold; self.num_epochs=1000\n"
                                           "        class PM: dataset_name='Dataset001_MandibleHealthy'\n"
                                           "        self.plans_manager=PM(); self.preprocessed_dataset_folder=None\n"
                                           "    def on_train_start(self): pass\n"
                                           "    def do_split(self): return ['x'],['y']\n")
    (fake / "variants" / "da5.py").write_text("from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\nclass nnUNetTrainerDA5(nnUNetTrainer):\n    pass\n")
    env2 = dict(env, PYTHONPATH=f"{tmp / 'fakepkg'}{os.pathsep}{env['PYTHONPATH']}")
    p = subprocess.run([sys.executable, str(HERE / "02_install_trainers.py")], env=env2, capture_output=True, text=True)
    check(p.returncode == 0 and "uji impor OK" in p.stdout, "02: trainer terpasang & dapat diimpor (nnunetv2 tiruan)")
    code = ("import sys; from nnunetv2.training.nnUNetTrainer.macf_trainers import nnUNetTrainerDA5MACF as T;"
            "t=T(fold=2); t.on_train_start(); tr,va=t.do_split(); print(t.num_epochs, len(tr), len(va))")
    p = subprocess.run([sys.executable, "-c", code], env=dict(env2, MACF_EPOCHS="7"), capture_output=True, text=True)
    sizes = [len(spl["Dataset001_MandibleHealthy"][2][k]) for k in ("train", "val")]
    check(p.stdout.split() == ["7", str(sizes[0]), str(sizes[1])], f"do_split memakai split MACF & epoch override: {p.stdout.strip()}")

    p = run("03_train_crossfit.py", "--dry-run")
    check("nnUNetv2_train" in p.stdout and "nnUNetTrainerDA5MACF" in p.stdout, "03: antrean/perintah latih (dry-run)")
    p = run("04_predict_oof.py", "--dry-run")
    check("nnUNetv2_predict" in p.stdout, "04: perintah prediksi (dry-run)")
    p = run("05_predict_external.py", "--dry-run")
    check("-f 0 1 2 3 4" in p.stdout, "05: ensemble 5 fold (dry-run)")

    # prediksi palsu: 3 anggota dengan bias berbeda
    members = ["pddca", "da5", "segrap"]
    biases = {"pddca": (1, 0.5), "da5": (0, 0.0), "segrap": (-1, -0.5)}
    uni = [("pddca_" + k) for k in pd_ids[:9]] + sg_ids
    for m in members:
        for cid in uni:
            wr_p = work / "oof" / m / f"{cid}.npz"
            wr_p.parent.mkdir(parents=True, exist_ok=True)
            with open(wr_p, "wb") as fh:
                np.savez(fh, probabilities=fake_prob(gts[cid.replace("pddca_", "")], *biases[m]))
        for pid in ext_ids:
            q = work / "ext_ens" / m / f"pat{pid}.npz"
            q.parent.mkdir(parents=True, exist_ok=True)
            with open(q, "wb") as fh:
                np.savez(fh, probabilities=fake_prob(gts[f"pat{pid}"], *biases[m]))
    run("06_build_tables.py", "--jobs", "1")
    check(len(list((work / "tables" / "oof").glob("*.npz"))) == len(uni), "06: tabel OOF lengkap")
    # tabel vs brute force pada satu kasus
    import macf_config as C  # noqa: E402
    z = np.load(work / "tables" / "oof" / f"{uni[0]}.npz")
    pr = [np.load(work / "oof" / m / f"{uni[0]}.npz")["probabilities"][1].astype(np.float32) > 0.5 for m in members]
    g1 = gts[uni[0].replace("pddca_", "")].astype(bool)
    un = pr[0] | pr[1] | pr[2]
    gr = L.Grid(3, step=0.5)
    c = gr.find_cell([1 / 3] * 3, 0.0)
    j0 = int(np.argmin(np.abs(gr.deltas)))
    check(z["P"][c, j0] == un.sum() and z["TP"][0, c, j0] == (un & g1).sum(), "06: tabel union (delta=0) == hitung langsung")
    p = run("07_calibrate_and_evaluate.py")
    res = work / "results" / "ext_ens"
    for f in ["selected_configs.json", "oof_summary.csv", "ext_summary.csv", "ext_fewshot.csv", "ext_stats_wilcoxon.csv",
              "REPORT.md", "dsc_vs_delta.png", "fewshot_curve.png", "ext_per_patient_all_metrics.csv"]:
        check((res / f).exists(), f"07: {f}")
    import pandas as pd
    ext = pd.read_csv(res / "ext_summary.csv").set_index("config")
    # konsistensi: DSC dari tabel (ext_per_patient_dsc) == DSC dari masker nyata (ext_summary), untuk config sel
    pp = pd.read_csv(res / "ext_per_patient_dsc.csv")
    d_tab = pp["M1_mean"].mean()
    d_msk = ext.loc["M1_mean", "dsc_mean"]
    check(abs(d_tab - d_msk) < 1e-6, f"07: DSC tabel == DSC masker nyata (M1_mean {d_tab:.5f} vs {d_msk:.5f})")
    d_u = ext.loc["M0_union", "dsc_mean"]
    check(abs(pp["M0_union"].mean() - d_u) < 1e-6, "07: DSC union tabel == masker nyata")

    # parser log 03b
    rd = work.parent / "nnUNet_results" / "Dataset001_MandibleHealthy" / "nnUNetTrainerMACF__nnUNetPlans__3d_fullres" / "fold_0"
    rd.mkdir(parents=True)
    (rd / "training_log_2026_10_7_1_1_1.txt").write_text(
        "2026-10-07 01:00:00: Epoch 3\n2026-10-07 01:00:01: Pseudo dice [np.float32(0.91), np.float32(0.93)]\n"
        "2026-10-07 01:00:01: Epoch time: 61.5 s\n")
    p = run("03b_report_training.py")
    check("0.9200" in p.stdout and "61.5" in p.stdout, "03b: parser log")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\nSELFTEST LULUS ({ok_count} pemeriksaan).")