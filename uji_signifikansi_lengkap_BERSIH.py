"""
uji_signifikansi_lengkap_BERSIH.py
======================================
Uji signifikansi statistik lengkap antara modul fusi BERSIH (tanpa
leakage) vs. model single-source PDDCA, mencakup DSC, HD95, DAN ASD
-- sesuai permintaan review promotor (poin C.1):
  1. Wilcoxon signed-rank berpasangan pada HD95 dan ASD (bukan cuma DSC)
  2. 95% CI bootstrap untuk selisih tiap metrik
  3. Uji ekuivalensi (TOST) untuk DSC, karena klaim paper adalah
     "statistically comparable", bukan sekadar "tidak berbeda"

Cara pakai:
    pip install statsmodels --break-system-packages   # kalau belum ada
    python uji_signifikansi_lengkap_BERSIH.py
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

FUSION_CSV = "eval_wallner_fusion_V2_seed0.csv"   # ganti dari nama file lama
PDDCA_CSV = "eval_wallner_by_pddca.csv"           # ini sudah benar, tidak perlu diubah
N_BOOTSTRAP = 10000
SEED = 42

# Batas ekuivalensi untuk TOST pada DSC -- 3 poin persentase dipilih sebagai
# margin yang secara klinis dianggap "tidak bermakna beda" untuk DSC mandibula.
# SESUAIKAN nilai ini kalau Anda/promotor punya justifikasi margin klinis lain.
TOST_MARGIN_DSC = 0.03  # 3 poin persentase


def bootstrap_ci_selisih(x, y, n_boot=N_BOOTSTRAP, seed=SEED):
    """95% CI bootstrap untuk selisih rata-rata (x - y), berpasangan."""
    rng = np.random.default_rng(seed)
    diff = x - y
    n = len(diff)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boot_means[i] = diff[idx].mean()
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return diff.mean(), ci_low, ci_high


def tost_paired(x, y, margin):
    """
    Two One-Sided Tests (TOST) untuk ekuivalensi, data berpasangan.
    H0: |mean(x - y)| >= margin  (TIDAK ekuivalen)
    H1: |mean(x - y)| <  margin  (ekuivalen)
    Ekuivalen jika KEDUA uji satu-sisi signifikan (p < 0.05).
    """
    try:
        from statsmodels.stats.weightstats import ttost_paired
        p_tost, (t1, p1, df1), (t2, p2, df2) = ttost_paired(x, y, -margin, margin)
        return p_tost, p1, p2
    except ImportError:
        # Fallback manual kalau statsmodels tidak tersedia
        diff = x - y
        n = len(diff)
        mean_diff = diff.mean()
        se = diff.std(ddof=1) / np.sqrt(n)
        from scipy.stats import t as t_dist
        df = n - 1
        t1 = (mean_diff - (-margin)) / se
        t2 = (mean_diff - margin) / se
        p1 = 1 - t_dist.cdf(t1, df)   # H1: diff > -margin
        p2 = t_dist.cdf(t2, df)       # H1: diff < margin
        p_tost = max(p1, p2)
        return p_tost, p1, p2


def main():
    df_fusi = pd.read_csv(FUSION_CSV)
    df_pddca = pd.read_csv(PDDCA_CSV)

    print(f"Modul fusi BERSIH: n={len(df_fusi)} baris")
    print(f"PDDCA solo       : n={len(df_pddca)} baris")

    merged = df_fusi.merge(df_pddca, on=["pat_id", "rater"], suffixes=("_fusi", "_pddca"))
    print(f"Setelah merge (pasangan rater-kasus yang cocok): n={len(merged)}")

    if len(merged) != 20:
        print(f"PERINGATAN: jumlah pasangan ({len(merged)}) bukan 20 -- cek kecocokan pat_id/rater "
              f"antara kedua file (format penamaan mungkin beda).")

    print("\n" + "=" * 70)
    print("RINGKASAN DESKRIPTIF")
    print("=" * 70)
    for metrik in ["Dice", "HD95", "ASD"]:
        col_fusi = f"{metrik}_fusi"
        col_pddca = f"{metrik}_pddca"
        m_fusi, sd_fusi = merged[col_fusi].mean(), merged[col_fusi].std()
        m_pddca, sd_pddca = merged[col_pddca].mean(), merged[col_pddca].std()
        skala = 100 if metrik == "Dice" else 1
        unit = "%" if metrik == "Dice" else "mm"
        print(f"{metrik:6s}: Fusi = {m_fusi*skala:.2f}\u00b1{sd_fusi*skala:.2f}{unit}   "
              f"PDDCA solo = {m_pddca*skala:.2f}\u00b1{sd_pddca*skala:.2f}{unit}")

    print("\n" + "=" * 70)
    print("UJI SIGNIFIKANSI PER METRIK (Fusi vs. PDDCA solo, n=20 berpasangan)")
    print("=" * 70)

    for metrik in ["Dice", "HD95", "ASD"]:
        col_fusi = f"{metrik}_fusi"
        col_pddca = f"{metrik}_pddca"
        x = merged[col_fusi].values
        y = merged[col_pddca].values

        u_stat, p_mw = mannwhitneyu(x, y, alternative="two-sided")
        w_stat, p_wilcoxon = wilcoxon(x, y)

        mean_diff, ci_low, ci_high = bootstrap_ci_selisih(x, y)
        skala = 100 if metrik == "Dice" else 1
        unit = "%" if metrik == "Dice" else "mm"

        print(f"\n--- {metrik} ---")
        print(f"  Mann-Whitney U : U={u_stat:.1f}, p={p_mw:.4f}")
        print(f"  Wilcoxon (berpasangan) : W={w_stat:.1f}, p={p_wilcoxon:.4f}")
        print(f"  Selisih rata-rata (Fusi - PDDCA) : {mean_diff*skala:.3f}{unit}  "
              f"95% CI bootstrap = [{ci_low*skala:.3f}, {ci_high*skala:.3f}]{unit}")

        if metrik == "Dice":
            p_tost, p1, p2 = tost_paired(x, y, TOST_MARGIN_DSC)
            print(f"  Uji ekuivalensi TOST (margin \u00b1{TOST_MARGIN_DSC*100:.0f} poin persentase):")
            print(f"    p_TOST = {p_tost:.4f}  (p1={p1:.4f}, p2={p2:.4f})")
            if p_tost < 0.05:
                print(f"    -> EKUIVALEN secara statistik dalam margin \u00b1{TOST_MARGIN_DSC*100:.0f} poin (p<0.05)")
            else:
                print(f"    -> TIDAK terbukti ekuivalen dalam margin ini (p>=0.05) -- "
                      f"pertimbangkan margin lebih lebar atau laporkan sebagai 'tidak berbeda signifikan' saja")

    print("\n" + "=" * 70)
    print("SELESAI. Salin angka-angka p-value dan CI di atas ke Section")
    print("Statistical Significance, untuk DSC, HD95, DAN ASD.")
    print("=" * 70)


if __name__ == "__main__":
    main()