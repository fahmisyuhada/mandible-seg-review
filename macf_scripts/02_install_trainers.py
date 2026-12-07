"""
02_install_trainers.py - memasang trainer MACF ke paket nnunetv2 (satu berkas baru; tidak mengubah berkas lama).

Trainer baru (nama BARU -> folder hasil BARU, hasil lama Anda aman):
    nnUNetTrainerMACF            (turunan nnUNetTrainer)
    nnUNetTrainerDA5MACF         (turunan nnUNetTrainerDA5)
    nnUNetTrainerDomainRandomizationMACF   (hanya bila trainer DR Anda ditemukan)
Perbedaan dari trainer asal: (1) jumlah epoch = MACF_EPOCHS (default config), (2) do_split membaca
<WORK>/splits/<NamaDataset>.json (fold identik lintas dataset). Selain itu persis sama.

    python 02_install_trainers.py              # pasang
    python 02_install_trainers.py --uninstall  # copot
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

import macf_config as C
import macf_lib as L

TEMPLATE = '''# DIHASILKAN oleh 02_install_trainers.py - jangan diedit manual.
import json
import os
from pathlib import Path

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

_EPOCHS = int(os.environ.get("MACF_EPOCHS", "@@EPOCHS@@"))
_SPLITS = Path(os.environ.get("MACF_SPLITS_DIR", r"@@SPLITS@@"))


class _MACFMixin:
    # JANGAN menimpa __init__: nnUNetTrainer.__init__ membaca nama argumen dari signature __init__ kelas turunan.
    def on_train_start(self):
        self.num_epochs = _EPOCHS      # diset sebelum optimizer/scheduler dibuat (di dalam on_train_start asal)
        super().on_train_start()

    def do_split(self):
        if self.fold == "all":
            return super().do_split()
        f = _SPLITS / f"{self.plans_manager.dataset_name}.json"
        if not f.exists():
            raise FileNotFoundError(f"MACF: {f} tidak ada - jalankan 01_make_crossfit_splits.py")
        s = json.loads(f.read_text())[int(self.fold)]
        tr, va = list(s["train"]), list(s["val"])
        pre = getattr(self, "preprocessed_dataset_folder", None)
        if pre is not None:
            miss = [k for k in tr + va if not (Path(pre) / f"{k}.pkl").exists()]
            if miss:
                raise RuntimeError(f"MACF: {len(miss)} kasus split tak ada di {pre}, mis. {miss[:3]}")
        try:
            self.print_to_log_file(f"MACF cross-fit split {f.name} fold {self.fold}: "
                                   f"train={len(tr)} val={len(va)} epochs={self.num_epochs}")
        except Exception:
            pass
        return tr, va


class nnUNetTrainerMACF(_MACFMixin, nnUNetTrainer):
    pass
@@EXTRA@@
'''
EXTRA_TMPL = '''

from @@MOD@@ import @@BASE@@


class @@NAME@@(_MACFMixin, @@BASE@@):
    pass
'''

ap = argparse.ArgumentParser()
ap.add_argument("--uninstall", action="store_true")
args = ap.parse_args()

spec = importlib.util.find_spec("nnunetv2")
if spec is None:
    sys.exit("nnunetv2 tidak ditemukan di environment ini (aktifkan env tf-gpu / env nnU-Net Anda).")
pkg = Path(spec.submodule_search_locations[0])
tdir = pkg / "training" / "nnUNetTrainer"
target = tdir / "macf_trainers.py"
if args.uninstall:
    target.unlink(missing_ok=True)
    print("dicopot:", target)
    sys.exit(0)


def find_class(base):
    for f in tdir.rglob("*.py"):
        if f.name == "macf_trainers.py":
            continue
        if re.search(rf"^class {base}\(", f.read_text(errors="ignore"), re.M):
            rel = f.relative_to(pkg.parent).with_suffix("")
            return ".".join(rel.parts)
    return None


extra = ""
found = {}
for name, base in [("nnUNetTrainerDA5MACF", "nnUNetTrainerDA5"),
                   ("nnUNetTrainerDomainRandomizationMACF", "nnUNetTrainerDomainRandomization")]:
    mod = find_class(base)
    found[name] = mod
    if mod:
        extra += (EXTRA_TMPL.replace("@@MOD@@", mod).replace("@@BASE@@", base).replace("@@NAME@@", name))
src = (TEMPLATE.replace("@@EPOCHS@@", str(C.EPOCHS)).replace("@@SPLITS@@", str(L.splits_dir()))
       .replace("@@EXTRA@@", extra))
compile(src, "macf_trainers.py", "exec")   # sintaks harus valid
target.write_text(src)
print("terpasang:", target)
for k, v in found.items():
    print(f"  {k}: " + (f"basis di {v}" if v else "TIDAK dipasang (kelas dasar tidak ditemukan)"))
if not found["nnUNetTrainerDA5MACF"] and "da5" in C.MEMBERS:
    print("PERINGATAN: anggota 'da5' dipakai tetapi nnUNetTrainerDA5 tidak ditemukan.")

# uji impor (butuh torch; hanya peringatan jika gagal)
try:
    import importlib
    m = importlib.import_module("nnunetv2.training.nnUNetTrainer.macf_trainers")
    print("uji impor OK; kelas:", [n for n in dir(m) if n.startswith("nnUNetTrainer") and n.endswith("MACF")])
except Exception as e:
    print("PERINGATAN uji impor gagal:", repr(e))