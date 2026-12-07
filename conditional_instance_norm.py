"""
conditional_instance_norm.py
===============================
Conditional Instance Normalization (CIN), diadaptasi dari konsep
Nichyporuk et al. (2022, MELBA) "Rethinking Generalization: The
Impact of Annotation Style on Medical Image Segmentation", untuk
kombinasi PDDCA + SegRap.

IDE: setiap dataset (PDDCA, SegRap) punya parameter affine (scale
gamma, shift beta) TERPISAH di setiap layer normalisasi, sementara
SEMUA conv weight tetap dibagi/shared di seluruh jaringan. Efeknya:
representasi fitur anatomis tetap belajar dari kedua sumber data
(manfaat volume data lebih besar), tapi "gaya keluaran akhir" tidak
otomatis diblender/dirata-ratakan seperti pooling naif -- persis
mekanisme yang diduga menjadi penyebab kegagalan Combined original
(83.75% < PDDCA solo 85.88%).

BEDA dari Nichyporuk et al.: mereka pakai FINE-TUNING dengan beberapa
SAMPLE BERLABEL dari target dataset untuk memilih/adaptasi gaya CIN.
Implementasi ini memilih gaya CIN untuk inference ke Wallner-Egger
BERDASARKAN DIAGNOSIS EROSI FISIK yang sudah dilakukan sebelumnya
(PDDCA terbukti paling dekat konvensi Wallner-Egger) -- TIDAK
memerlukan label apa pun dari target dataset. Ini penting karena
skenario Anda adalah zero-shot murni (Wallner-Egger tidak pernah
disentuh sama sekali sampai evaluasi akhir).

PENTING -- BELUM DIVERIFIKASI terhadap source code nnU-Net Anda:
lihat catatan di bagian bawah file, ada beberapa titik yang WAJIB
dicek via inspect.getsource() sebelum modul ini diintegrasikan ke
trainer, mengikuti kebiasaan debugging yang sudah terbukti perlu
sepanjang riset ini.
"""

import torch
import torch.nn as nn


class CINContext:
    """
    Objek context yang DIBAGI (instance yang SAMA) oleh SEMUA layer
    ConditionalInstanceNorm3d di seluruh jaringan. Trainer men-set
    `dataset_ids` SEBELUM setiap forward pass (train maupun val),
    lalu semua layer CIN membaca nilai yang sama itu saat dipanggil.

    dataset_ids: LongTensor shape (batch_size,), nilai di rentang
                 [0, num_domains). Konvensi yang dipakai di seluruh
                 kode ini: 0 = PDDCA, 1 = SegRap.
    """
    def __init__(self):
        self.dataset_ids = None  # di-set oleh trainer sebelum forward


class ConditionalInstanceNorm3d(nn.Module):
    """
    Pengganti drop-in untuk nn.InstanceNorm3d, TAPI dengan parameter
    affine (gamma/beta) terpisah per dataset asal.

    Constructor signature dibuat sedemikian rupa supaya kompatibel
    dipanggil sebagai norm_op(num_features, **norm_op_kwargs) oleh
    dynamic_network_architectures -- num_domains dan context di-bind
    lebih dulu via functools.partial (lihat catatan integrasi di
    bawah), sehingga saat dipanggil oleh architecture builder cukup
    menerima num_features + eps/affine seperti biasa.
    """
    def __init__(self, num_features, eps: float = 1e-5, affine: bool = True,
                 num_domains: int = 2, context: CINContext = None):
        super().__init__()
        if context is None:
            raise ValueError(
                "ConditionalInstanceNorm3d butuh `context` (instance CINContext) "
                "yang SAMA untuk semua layer CIN di jaringan -- lihat cara bind "
                "via functools.partial di komentar integrasi."
            )
        self.num_features = num_features
        self.eps = eps
        self.num_domains = num_domains
        self.context = context

        # Normalisasi murni (tanpa affine bawaan) -- affine kita urus manual per-domain
        self.norm = nn.InstanceNorm3d(num_features, eps=eps, affine=False)

        # Parameter affine terpisah per domain, diinisialisasi netral
        # (gamma=1, beta=0) supaya di awal training perilakunya identik
        # dengan InstanceNorm3d standar sebelum belajar perbedaan gaya.
        self.gamma = nn.Parameter(torch.ones(num_domains, num_features))
        self.beta = nn.Parameter(torch.zeros(num_domains, num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)  # (B, C, D, H, W)

        ids = self.context.dataset_ids
        if ids is None or ids.shape[0] != x.shape[0]:
            # Fallback SAAT INFERENCE FINAL ke Wallner-Egger: default ke
            # domain PDDCA (index 0), sesuai hasil diagnosis erosi fisik
            # yang menunjukkan PDDCA paling dekat konvensi Wallner-Egger.
            # Trainer TETAP HARUS men-set context.dataset_ids secara
            # eksplisit sebelum inference -- fallback ini murni jaring
            # pengaman, bukan pengganti langkah eksplisit itu.
            ids = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        # PENTING -- fix OOM: samakan dtype gamma/beta dengan `normalized`
        # SEBELUM operasi elementwise. Training berjalan di bawah autocast
        # (fp16), tapi nn.Parameter defaultnya fp32 -- tanpa .to(dtype=...)
        # di sini, PyTorch otomatis upcast seluruh tensor aktivasi ke fp32
        # di SETIAP layer CIN (bukan cuma parameter kecilnya), melipatgandakan
        # pemakaian memori di puluhan layer sepanjang jaringan dan
        # menyebabkan CUDA OOM meski desain plan sudah ditarget 9GB.
        gamma = self.gamma[ids].to(dtype=normalized.dtype).view(x.shape[0], self.num_features, 1, 1, 1)
        beta = self.beta[ids].to(dtype=normalized.dtype).view(x.shape[0], self.num_features, 1, 1, 1)

        # In-place (mul_/add_) alih-alih normalized * gamma + beta -- hindari
        # alokasi tensor sementara tambahan untuk tiap operasi elementwise.
        return normalized.mul_(gamma).add_(beta)


"""
==========================================================================
CATATAN INTEGRASI -- WAJIB DIVERIFIKASI SEBELUM DIPAKAI DI TRAINER
==========================================================================

Modul ini BELUM saya sambungkan ke nnUNetTrainer, karena ada 3 titik
krusial yang perlu dipastikan dulu dari source code nnU-Net Anda
(jangan ditebak -- ikuti kebiasaan verifikasi yang sudah terbukti
perlu sepanjang riset ini):

1. BAGAIMANA nnUNetTrainer MEMBANGUN ARSITEKTUR JARINGAN?
   Perlu tahu persis method mana yang membangun network dari plans.json
   (biasanya nnUNetTrainer.build_network_architecture, tapi implementasi
   detail bisa beda antar versi), supaya kita tahu DI MANA norm_op
   di-substitusi dengan functools.partial(ConditionalInstanceNorm3d,
   num_domains=2, context=<instance CINContext bersama>).

   Jalankan:
       python -c "
       import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as m
       import inspect
       print(inspect.getsource(m.nnUNetTrainer.build_network_architecture))
       "

2. APAKAH BATCH DARI DATALOADER MEMBAWA IDENTITAS CASE (case_id)?
   Kita perlu tahu case mana dari batch itu PDDCA vs SegRap, supaya bisa
   mengisi context.dataset_ids dengan benar SEBELUM forward pass. Perlu
   dicek apakah dict yang dikembalikan generate_train_batch() nnU-Net
   menyertakan identifier case (biasanya key 'keys' di batchgenerators,
   tapi WAJIB dikonfirmasi, bukan diasumsikan).

   Jalankan:
       python -c "
       import nnunetv2.training.dataloading.data_loader as m
       import inspect
       print(inspect.getsource(m.nnUNetDataLoader))
       " 2>&1 | head -100

3. DI MANA train_step() / validation_step() MEMANGGIL FORWARD PASS?
   Kita perlu tahu titik PERSIS sebelum self.network(data) dipanggil,
   supaya context.dataset_ids bisa di-set tepat sebelum baris itu (baik
   untuk training maupun validation), tanpa merusak logika lain (AMP
   autocast, deep supervision, dst).

   Jalankan:
       python -c "
       import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as m
       import inspect
       print(inspect.getsource(m.nnUNetTrainer.train_step))
       print(inspect.getsource(m.nnUNetTrainer.validation_step))
       "

Setelah Anda kirimkan hasil ketiga command di atas, saya susun
nnUNetTrainerCIN.py yang benar-benar sesuai API terinstall Anda --
bukan dugaan, sama seperti proses perbaikan RandomBoundaryErosionTransform
sebelumnya.
"""