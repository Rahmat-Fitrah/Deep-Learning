"""
Prediksi Urutan Teks (Melanjutkan Kalimat) dengan RNN / LSTM / GRU
==================================================================
Tugas : memprediksi KATA BERIKUTNYA dari sebuah potongan kalimat, lalu
        memakainya berulang-ulang untuk melanjutkan kalimat.
Model : SimpleRNN, LSTM, dan GRU dibandingkan dengan arsitektur yang sama.
Output: grafik loss & akurasi, tabel perbandingan, dan contoh kalimat lanjutan.

Jalankan: python prediksi_teks_rnn.py
Butuh   : tensorflow, numpy, matplotlib
"""
import os
import re
import json
import random

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. KORPUS (kalimat bahasa Indonesia, satu kalimat per baris)
# ----------------------------------------------------------------------
KORPUS = """
pendidikan adalah kunci untuk membangun masa depan bangsa yang lebih baik
belajar dengan tekun akan membawa kita menuju masa depan yang cerah
setiap anak berhak mendapatkan pendidikan yang layak dan berkualitas
guru memiliki peran yang sangat penting dalam membangun masa depan bangsa
siswa yang rajin belajar akan mendapatkan nilai yang baik di sekolah
perpustakaan adalah tempat yang nyaman untuk membaca buku dan belajar
membaca buku setiap hari dapat menambah wawasan dan pengetahuan kita
sekolah yang baik akan membantu siswa mencapai cita cita mereka
teknologi informasi berkembang sangat pesat pada zaman modern ini
komputer membantu manusia menyelesaikan pekerjaan dengan lebih cepat dan mudah
internet menghubungkan orang orang dari berbagai belahan dunia dengan cepat
kecerdasan buatan dapat membantu manusia menyelesaikan masalah yang rumit
penggunaan teknologi yang bijak akan membawa manfaat bagi seluruh masyarakat
pada zaman modern ini hampir semua orang menggunakan telepon pintar setiap hari
mahasiswa menggunakan komputer untuk mengerjakan tugas kuliah setiap hari
data yang besar dapat diolah untuk menghasilkan informasi yang sangat berguna
pagi hari matahari terbit dari timur dan menyinari seluruh desa
burung burung berkicau dengan merdu di pagi hari yang cerah
udara di pegunungan sangat sejuk dan segar pada pagi hari
hutan adalah rumah bagi banyak hewan dan tumbuhan yang sangat beragam
sungai yang jernih mengalir dengan tenang melewati desa yang asri
petani bekerja keras di sawah sejak pagi hari hingga sore hari
hujan turun dengan deras sehingga sungai di desa menjadi meluap
pantai yang indah selalu ramai dikunjungi wisatawan pada hari libur
menjaga kelestarian alam adalah tugas kita bersama untuk masa depan
membuang sampah pada tempatnya adalah kebiasaan yang baik bagi semua orang
pohon pohon di hutan membersihkan udara dan menjaga keseimbangan alam
kesehatan adalah hal yang sangat penting bagi seluruh manusia
makan makanan bergizi setiap hari akan menjaga tubuh tetap sehat
olahraga secara teratur dapat membuat tubuh menjadi sehat dan bugar
tidur yang cukup setiap malam sangat penting bagi kesehatan tubuh
minum air putih yang cukup setiap hari baik bagi kesehatan kita
sayuran dan buah buahan mengandung banyak vitamin yang baik bagi tubuh
menjaga kebersihan lingkungan akan membuat kita terhindar dari penyakit
ibu memasak makanan yang enak untuk keluarga setiap pagi hari
ayah bekerja keras setiap hari untuk menghidupi keluarga dengan baik
keluarga adalah tempat yang paling nyaman untuk pulang setelah bekerja
adik bermain bola di halaman rumah bersama teman temannya setiap sore
kakak membantu ibu membersihkan rumah pada hari libur yang cerah
kami makan malam bersama keluarga di rumah setiap hari dengan gembira
anak anak bermain dengan gembira di taman yang indah pada sore hari
pasar tradisional selalu ramai dikunjungi warga pada pagi hari
pedagang menjual sayuran dan buah buahan segar kepada para pembeli
ibu pergi ke pasar untuk membeli sayuran dan buah buahan segar
warga desa bergotong royong membersihkan lingkungan setiap hari minggu
gotong royong adalah budaya bangsa yang harus kita jaga bersama
indonesia adalah negara kepulauan yang memiliki banyak suku dan budaya
bangsa indonesia memiliki banyak budaya yang sangat indah dan beragam
keberagaman budaya adalah kekayaan bangsa yang harus kita jaga bersama
batik adalah warisan budaya bangsa indonesia yang sangat terkenal di dunia
wisatawan dari berbagai negara datang untuk menikmati keindahan alam indonesia
kota surakarta terkenal dengan batik dan budaya jawa yang sangat kental
makanan tradisional indonesia sangat beragam dan memiliki rasa yang enak
musik tradisional dimainkan pada acara adat di desa setiap tahun
tarian tradisional ditampilkan pada acara adat di desa dengan sangat indah
kerja sama yang baik akan membawa hasil yang baik bagi seluruh tim
kejujuran adalah sifat yang baik yang harus dimiliki oleh setiap orang
disiplin dan kerja keras akan membawa kita menuju kesuksesan yang nyata
menghargai waktu adalah kunci untuk mencapai kesuksesan dalam hidup
orang yang rajin bekerja akan mendapatkan hasil yang baik pada akhirnya
sikap sopan dan ramah akan membuat kita disukai oleh banyak orang
menghormati orang tua adalah kewajiban setiap anak yang baik
persahabatan yang tulus akan bertahan lama dan membawa kebahagiaan
teman yang baik selalu membantu kita saat kita sedang kesulitan
kebahagiaan datang dari hati yang bersyukur dan selalu berbuat baik
mahasiswa belajar bersama di perpustakaan untuk menghadapi ujian akhir
dosen menjelaskan materi kuliah dengan jelas kepada seluruh mahasiswa
ujian akhir semester akan dilaksanakan pada minggu depan di kampus
para peneliti melakukan penelitian untuk menemukan solusi bagi masalah masyarakat
hasil penelitian menunjukkan bahwa belajar secara teratur dapat meningkatkan nilai
dokter merawat pasien dengan sabar di rumah sakit setiap hari
perawat membantu dokter merawat pasien dengan baik di rumah sakit
pemerintah membangun jalan dan jembatan untuk memudahkan warga di seluruh negeri
transportasi umum membantu warga berpergian dengan cepat dan murah setiap hari
kereta api melaju dengan cepat melewati sawah dan desa di pagi hari
bus kota selalu penuh pada pagi hari saat orang berangkat bekerja
nelayan berangkat melaut pada pagi hari dan pulang pada sore hari
malam hari bulan dan bintang menerangi langit desa yang sunyi
langit senja berwarna jingga dan menyinari seluruh kota dengan indah
""".strip().split("\n")


# Korpus tulisan tangan di atas hanya 79 kalimat: terlalu kecil untuk RNN.
# Ditambahkan kalimat sintetis berbasis pola tata bahasa sederhana agar model
# punya cukup pola untuk dipelajari. Kalimat alami tetap dipakai sebagai
# data uji "lebih sulit" (lihat bagian evaluasi).
def buat_kalimat_sintetis():
    aktivitas = {
        "petani": ["bekerja di sawah", "menanam padi", "memanen sayuran"],
        "nelayan": ["melaut di laut", "menangkap ikan", "memperbaiki jaring"],
        "dokter": ["merawat pasien", "memeriksa pasien", "bekerja di rumah sakit"],
        "guru": ["mengajar di sekolah", "menjelaskan materi", "membimbing siswa"],
        "siswa": ["belajar di sekolah", "membaca buku", "mengerjakan tugas"],
        "mahasiswa": ["belajar di kampus", "mengerjakan tugas kuliah", "membaca buku di perpustakaan"],
        "pedagang": ["menjual sayuran di pasar", "melayani pembeli", "membuka toko"],
        "ibu": ["memasak makanan", "pergi ke pasar", "membersihkan rumah"],
        "ayah": ["bekerja keras", "pergi bekerja", "memperbaiki rumah"],
        "anak anak": ["bermain di taman", "bermain bola", "belajar membaca"],
    }
    waktu = ["setiap pagi", "setiap hari", "pada sore hari", "pada hari libur",
             "setiap malam", "dengan gembira", "dengan sabar"]
    hasil = []
    for subjek, daftar in aktivitas.items():
        for a in daftar:
            for w in waktu:
                hasil.append(f"{subjek} {a} {w}")
                hasil.append(f"{subjek} selalu {a} {w}")
    abstrak = ["pendidikan", "kerja keras", "disiplin", "kejujuran", "kerja sama"]
    tujuan = ["mencapai kesuksesan", "membangun masa depan yang cerah",
              "meraih cita cita", "menjadi orang yang baik", "membangun bangsa"]
    for a in abstrak:
        for t in tujuan:
            hasil.append(f"{a} adalah kunci untuk {t}")
    objek = ["lingkungan", "alam", "kebersihan", "kesehatan", "budaya bangsa"]
    for o in objek:
        hasil.append(f"menjaga {o} adalah tugas kita bersama")
        hasil.append(f"menjaga {o} adalah kewajiban setiap orang")
    return hasil


KORPUS_ALAMI = [k for k in KORPUS if k.strip()]
KORPUS_SINTETIS = buat_kalimat_sintetis()
KORPUS_SEMUA = KORPUS_ALAMI + KORPUS_SINTETIS
ADALAH_ALAMI = [True] * len(KORPUS_ALAMI) + [False] * len(KORPUS_SINTETIS)


def bersihkan(kalimat: str):
    kalimat = kalimat.lower()
    kalimat = re.sub(r"[^a-z\s]", " ", kalimat)
    return kalimat.split()


# ----------------------------------------------------------------------
# 2. PRAPROSES: tokenisasi, split per-KALIMAT, dan pembuatan sekuens
# ----------------------------------------------------------------------
kalimat_token = [bersihkan(k) for k in KORPUS_SEMUA]

# Split dilakukan per kalimat (bukan per sekuens) supaya data validasi
# benar-benar belum pernah dilihat model (tidak ada kebocoran data).
idx = np.random.permutation(len(kalimat_token))
n_val = int(0.2 * len(idx))
val_ids, train_ids = idx[:n_val], idx[n_val:]
train_kal = [kalimat_token[i] for i in train_ids]
val_kal = [kalimat_token[i] for i in val_ids]
val_alami = [ADALAH_ALAMI[i] for i in val_ids]

# Kosakata dibangun dari seluruh korpus (0 = padding, 1 = <unk>)
kata_unik = sorted({w for k in kalimat_token for w in k})
word2idx = {"<pad>": 0, "<unk>": 1}
for w in kata_unik:
    word2idx[w] = len(word2idx)
idx2word = {i: w for w, i in word2idx.items()}
VOCAB = len(word2idx)


def buat_sekuens(daftar_kalimat, flags=None):
    """Setiap kalimat dipecah menjadi pasangan (awalan kata -> kata berikutnya)."""
    X_raw, y, f = [], [], []
    for n, k in enumerate(daftar_kalimat):
        ids = [word2idx.get(w, 1) for w in k]
        for i in range(1, len(ids)):
            X_raw.append(ids[:i])
            y.append(ids[i])
            f.append(True if flags is None else flags[n])
    return X_raw, np.array(y), np.array(f)


Xtr_raw, ytr, _ = buat_sekuens(train_kal)
Xva_raw, yva, flag_va = buat_sekuens(val_kal, val_alami)
MAXLEN = max(len(s) for s in Xtr_raw + Xva_raw)


def pad(seqs, maxlen):
    out = np.zeros((len(seqs), maxlen), dtype="int32")
    for i, s in enumerate(seqs):
        out[i, -len(s):] = s  # padding di depan (pre-padding)
    return out


Xtr, Xva = pad(Xtr_raw, MAXLEN), pad(Xva_raw, MAXLEN)

print("=" * 60)
print(f"Jumlah kalimat      : {len(kalimat_token)} (alami {len(KORPUS_ALAMI)}, sintetis {len(KORPUS_SINTETIS)})")
print(f"Split kalimat       : train {len(train_kal)}, val {len(val_kal)} (val alami: {sum(val_alami)})")
print(f"Ukuran kosakata     : {VOCAB}")
print(f"Sekuens latih / val : {len(Xtr)} / {len(Xva)}")
print(f"Panjang maks input  : {MAXLEN}")
print("=" * 60)


# ----------------------------------------------------------------------
# 3. MODEL
# ----------------------------------------------------------------------
def bangun_model(jenis: str):
    sel = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[jenis]
    model = models.Sequential(
        [
            layers.Input(shape=(MAXLEN,)),
            layers.Embedding(VOCAB, 64),
            sel(128),
            layers.Dropout(0.3),
            layers.Dense(VOCAB, activation="softmax"),
        ],
        name=jenis,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")],
    )
    return model


# ----------------------------------------------------------------------
# 4. PELATIHAN
# ----------------------------------------------------------------------
EPOCHS = 80
hasil, history, model_terlatih = {}, {}, {}

for jenis in ["SimpleRNN", "LSTM", "GRU"]:
    print(f"\n>>> Melatih {jenis}")
    tf.random.set_seed(SEED)
    m = bangun_model(jenis)
    es = callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True, verbose=0
    )
    h = m.fit(
        Xtr, ytr,
        validation_data=(Xva, yva),
        epochs=EPOCHS, batch_size=32, callbacks=[es], verbose=0,
    )
    history[jenis] = h.history
    model_terlatih[jenis] = m
    ev = m.evaluate(Xva, yva, verbose=0)
    best = int(np.argmin(h.history["val_loss"]))
    hasil[jenis] = {
        "parameter": int(m.count_params()),
        "epoch_terbaik": best + 1,
        "train_loss": float(h.history["loss"][best]),
        "val_loss": float(h.history["val_loss"][best]),
        "train_acc": float(h.history["accuracy"][best]),
        "val_acc": float(h.history["val_accuracy"][best]),
        "val_top5": float(h.history["val_top5"][best]),
        "perplexity_val": float(np.exp(h.history["val_loss"][best])),
    }
    # Evaluasi terpisah pada kalimat ALAMI saja (bobot terbaik sudah dipulihkan)
    if flag_va.any():
        ev_n = m.evaluate(Xva[flag_va], yva[flag_va], verbose=0)
        hasil[jenis]["val_acc_alami"] = float(ev_n[1])
        hasil[jenis]["val_top5_alami"] = float(ev_n[2])
    else:
        hasil[jenis]["val_acc_alami"] = hasil[jenis]["val_top5_alami"] = float("nan")
    print(f"    epoch terbaik={best+1}  val_loss={hasil[jenis]['val_loss']:.3f}  "
          f"val_acc={hasil[jenis]['val_acc']:.3f}  val_top5={hasil[jenis]['val_top5']:.3f}  "
          f"acc_alami={hasil[jenis]['val_acc_alami']:.3f}")

# ----------------------------------------------------------------------
# 5. VISUALISASI
# ----------------------------------------------------------------------
warna = {"SimpleRNN": "#d95f02", "LSTM": "#1b9e77", "GRU": "#7570b3"}

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
for jenis, h in history.items():
    c = warna[jenis]
    ep = range(1, len(h["loss"]) + 1)
    ax[0, 0].plot(ep, h["loss"], color=c, label=jenis)
    ax[0, 1].plot(ep, h["val_loss"], color=c, label=jenis)
    ax[1, 0].plot(ep, h["accuracy"], color=c, label=jenis)
    ax[1, 1].plot(ep, h["val_accuracy"], color=c, label=jenis)
    b = int(np.argmin(h["val_loss"])) + 1
    ax[0, 1].axvline(b, color=c, ls=":", alpha=0.6)
    ax[1, 1].axvline(b, color=c, ls=":", alpha=0.6)

judul = [["Loss Pelatihan", "Loss Validasi"], ["Akurasi Pelatihan", "Akurasi Validasi"]]
for i in range(2):
    for j in range(2):
        ax[i, j].set_title(judul[i][j], fontweight="bold")
        ax[i, j].set_xlabel("Epoch")
        ax[i, j].set_ylabel("Loss" if i == 0 else "Akurasi")
        ax[i, j].grid(alpha=0.3)
        ax[i, j].legend()
fig.suptitle("Perbandingan SimpleRNN, LSTM, dan GRU pada Prediksi Kata Berikutnya\n"
             "(garis putus-putus = epoch dengan val_loss terbaik)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "kurva_pelatihan.png"), dpi=140)
plt.close(fig)

# Diagram batang perbandingan akhir
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
nama = list(hasil)
for a, (kunci, jdl) in zip(ax, [("val_loss", "Val Loss (lebih kecil = lebih baik)"),
                                ("val_acc", "Val Akurasi Top-1"),
                                ("val_top5", "Val Akurasi Top-5")]):
    nilai = [hasil[n][kunci] for n in nama]
    bars = a.bar(nama, nilai, color=[warna[n] for n in nama])
    a.set_title(jdl, fontweight="bold")
    for b_, v in zip(bars, nilai):
        a.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom")
    a.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "perbandingan_model.png"), dpi=140)
plt.close(fig)

# ----------------------------------------------------------------------
# 6. GENERASI TEKS: melanjutkan kalimat
# ----------------------------------------------------------------------
def lanjutkan(model, awal: str, n_kata=8, suhu=0.0):
    """suhu = 0 -> greedy (argmax); suhu > 0 -> sampling dengan temperature."""
    kata = bersihkan(awal)
    for _ in range(n_kata):
        ids = [word2idx.get(w, 1) for w in kata][-MAXLEN:]
        x = pad([ids], MAXLEN)
        p = model.predict(x, verbose=0)[0]
        p[0] = p[1] = 0  # jangan pernah memprediksi <pad>/<unk>
        if suhu <= 0:
            nxt = int(np.argmax(p))
        else:
            p = np.log(p + 1e-9) / suhu
            p = np.exp(p) / np.exp(p).sum()
            nxt = int(np.random.choice(len(p), p=p))
        kata.append(idx2word[nxt])
    return " ".join(kata)


def top_k_kata(model, awal: str, k=5):
    ids = [word2idx.get(w, 1) for w in bersihkan(awal)][-MAXLEN:]
    p = model.predict(pad([ids], MAXLEN), verbose=0)[0]
    p[0] = p[1] = 0
    urut = np.argsort(p)[::-1][:k]
    return [(idx2word[i], float(p[i])) for i in urut]


terbaik = min(hasil, key=lambda n: hasil[n]["val_loss"])
print("\n" + "=" * 60)
print(f"Model terbaik (val_loss terendah): {terbaik}")
print("=" * 60)

seeds = [
    "pendidikan adalah kunci untuk",
    "makan makanan bergizi setiap",
    "teknologi informasi berkembang",
    "menjaga kelestarian alam adalah",
    "pagi hari matahari",
    "keluarga adalah tempat",
]
print("\n--- Melanjutkan kalimat (greedy) ---")
generasi = {}
for s in seeds:
    generasi[s] = {n: lanjutkan(model_terlatih[n], s, 8) for n in hasil}
    print(f"\nAwal : {s}")
    for n in hasil:
        print(f"  {n:<9}: {generasi[s][n]}")

print("\n--- Top-5 kata berikutnya (model terbaik) ---")
top5_contoh = {}
for s in ["pendidikan adalah kunci untuk", "makan makanan bergizi setiap", "belajar dengan"]:
    t = top_k_kata(model_terlatih[terbaik], s)
    top5_contoh[s] = t
    print(f"{s!r:40} -> " + ", ".join(f"{w} ({p:.2f})" for w, p in t))

# Simpan ringkasan agar mudah dilaporkan
with open(os.path.join(OUT_DIR, "hasil_ringkasan.json"), "w", encoding="utf-8") as f:
    json.dump(
        {"info_data": {"vocab": VOCAB, "train_seq": len(Xtr), "val_seq": len(Xva), "maxlen": MAXLEN},
         "metrik": hasil, "model_terbaik": terbaik, "generasi": generasi, "top5": top5_contoh},
        f, ensure_ascii=False, indent=2,
    )

print("\nTabel ringkasan:")
print(f"{'Model':<10}{'Param':>9}{'Ep*':>5}{'TrLoss':>9}{'VaLoss':>9}{'TrAcc':>8}{'VaAcc':>8}{'Top5':>8}{'PPL':>9}{'AccAlami':>10}")
for n, r in hasil.items():
    print(f"{n:<10}{r['parameter']:>9}{r['epoch_terbaik']:>5}{r['train_loss']:>9.3f}{r['val_loss']:>9.3f}"
          f"{r['train_acc']:>8.3f}{r['val_acc']:>8.3f}{r['val_top5']:>8.3f}{r['perplexity_val']:>9.1f}{r['val_acc_alami']:>10.3f}")
print("\nGrafik tersimpan: kurva_pelatihan.png, perbandingan_model.png")
