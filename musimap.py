!pip install -q kagglehub

import os
import math
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support as prf
from sklearn.dummy import DummyClassifier

print("=" * 70)
print("Pemetaan Preferensi Musik dengan Gaussian Naive Bayes")
print("=" * 70)

# ambil dataset spotify dari kaggle
folder = kagglehub.dataset_download("maharshipandya/-spotify-tracks-dataset")
df_asli = pd.read_csv(os.path.join(folder, "dataset.csv"))

genre_dipakai = ['acoustic', 'classical', 'edm', 'hip-hop', 'rock']
fitur = ['danceability', 'energy', 'loudness', 'speechiness',
         'acousticness', 'instrumentalness', 'valence', 'tempo']

df = df_asli[df_asli['track_genre'].isin(genre_dipakai)].copy()
df = df.drop_duplicates(subset=['track_id'])
df = df.dropna(subset=fitur + ['track_name', 'artists'])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

preview = df[['track_genre', 'track_name', 'artists', 'danceability', 'energy', 'tempo']]
preview = preview.rename(columns={'track_genre': 'Genre', 'track_name': 'Judul Lagu', 'artists': 'Artis'})
display(preview.head(100))

print(f"\nJumlah data: {len(df)}")
print(f"Fitur yang dipakai: {fitur}")

# ---- preprocessing ----
print("\nJumlah lagu per genre:")
print(df['track_genre'].value_counts())

X = df[fitur]
y = df['track_genre']

# 80% latih, 20% uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nData latih: {len(X_train)} lagu")
print(f"Data uji  : {len(X_test)} lagu")

# ---- training ----
model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\nModel selesai dilatih.")

# ---- evaluasi ----
akurasi = accuracy_score(y_test, y_pred)
print(f"Akurasi: {akurasi * 100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=model.classes_))

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
label = [c.upper() for c in model.classes_]
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label, yticklabels=label)
plt.title('Confusion Matrix Gaussian Naive Bayes')
plt.xlabel('Prediksi')
plt.ylabel('Genre sebenarnya')
plt.tight_layout()
plt.show()


def profil_selera(f):
    """Ubah nilai fitur audio jadi deskripsi singkat."""
    hasil = {}

    if f['energy'] >= 0.65:
        hasil['Energi'] = "Tinggi / bersemangat"
    elif f['energy'] >= 0.40:
        hasil['Energi'] = "Sedang"
    else:
        hasil['Energi'] = "Rendah / tenang"

    if f['valence'] >= 0.60:
        hasil['Mood'] = "Ceria dan positif"
    elif f['valence'] >= 0.35:
        hasil['Mood'] = "Netral"
    else:
        hasil['Mood'] = "Melankolis / intens"

    if f['acousticness'] >= 0.50:
        hasil['Instrumen'] = "Dominan akustik"
    else:
        hasil['Instrumen'] = "Dominan elektrik / produksi modern"

    if f['danceability'] >= 0.65:
        hasil['Ritme'] = "Sangat groovy"
    elif f['danceability'] >= 0.45:
        hasil['Ritme'] = "Moderat"
    else:
        hasil['Ritme'] = "Bebas, fokus ke melodi"

    bpm = f['tempo']
    if bpm >= 120:
        hasil['Tempo'] = f"Cepat ({bpm:.1f} BPM)"
    elif bpm >= 90:
        hasil['Tempo'] = f"Sedang ({bpm:.1f} BPM)"
    else:
        hasil['Tempo'] = f"Lambat ({bpm:.1f} BPM)"

    if f['instrumentalness'] >= 0.30:
        hasil['Vokal'] = "Cenderung instrumental"
    elif f['speechiness'] >= 0.15:
        hasil['Vokal'] = "Vokal / lirik dominan"
    else:
        hasil['Vokal'] = "Vokal dan instrumen seimbang"

    return hasil


ket_genre = {
    'acoustic': "Hangat, organik, dan menenangkan, didominasi instrumen akustik.",
    'classical': "Instrumental, dinamis, dan kompleks. Cocok buat fokus atau relaksasi.",
    'edm': "Elektronik dengan beat kuat dan tempo cepat.",
    'hip-hop': "Ritme kuat dengan vokal rap dan bass yang menonjol.",
    'rock': "Penuh energi dengan instrumen band yang ekspresif."
}

# ---- input dari pengguna ----
print("\nContoh lagu yang bisa dicoba:")
print("-" * 70)
contoh = df.groupby('track_genre').head(3)[['track_genre', 'track_name', 'artists']].reset_index(drop=True)
for i, r in contoh.iterrows():
    print(f"{i + 1:2d}. {r['track_name']} - {r['artists']} [{r['track_genre'].upper()}]")

print("-" * 70)
print("Bisa isi satu judul, atau beberapa judul dipisah koma (contoh: Lagu A, Lagu B)")
masukan = input("\nJudul lagu yang sering kamu dengar: ").strip()

daftar_judul = [j.strip() for j in masukan.split(",") if j.strip()]
lagu_user = []

for judul in daftar_judul:
    cocok = df[df['track_name'].str.contains(judul, case=False, na=False, regex=False)]
    if cocok.empty:
        # coba cari di data mentah (genre lain)
        cocok = df_asli[df_asli['track_name'].str.contains(judul, case=False, na=False, regex=False)]
        cocok = cocok.dropna(subset=fitur)
    if cocok.empty:
        print(f"Lagu '{judul}' tidak ada di dataset.")
    else:
        lagu_user.append(cocok.iloc[0])

if not lagu_user:
    print("\nTidak ada lagu yang valid. Coba pakai judul dari daftar di atas.")
else:
    df_user = pd.DataFrame(lagu_user)

    # kalau lebih dari satu lagu, pakai rata-rata fiturnya
    x_rata = df_user[fitur].astype(float).mean(axis=0).values
    x_df = pd.DataFrame([x_rata], columns=fitur)
    f_dict = dict(zip(fitur, x_rata))

    # ---- 1. identifikasi lagu ----
    print("\n" + "=" * 70)
    print("1. Identifikasi lagu")
    print("=" * 70)
    for no, (_, baris) in enumerate(df_user.iterrows(), start=1):
        satu = pd.DataFrame([baris[fitur].astype(float).values], columns=fitur)
        tebakan = model.predict(satu)[0]
        print(f"{no}. {baris['track_name']} - {baris['artists']}")
        print(f"   Genre di data : {str(baris['track_genre']).upper()}")
        print(f"   Prediksi model: {tebakan.upper()}")

    judul_fitur = "Nilai fitur (rata-rata dari semua lagu input):" if len(lagu_user) > 1 else "Nilai fitur:"
    print(f"\n{judul_fitur}")
    for nama, nilai in zip(fitur, x_rata):
        print(f"  {nama:<18}: {nilai:.4f}")

    # ---- 2. hitung manual ----
    print("\n" + "=" * 70)
    print("2. Perhitungan manual Gaussian Naive Bayes")
    print("=" * 70)
    print("Prior      : P(C) = jumlah data kelas C / total data latih")
    print("Likelihood : P(x|C) = 1/sqrt(2*pi*var) * exp(-(x-mean)^2 / (2*var))")
    print("Posterior  : ln P(C|X) = ln P(C) + sum(ln P(x_i|C))")

    kelas = model.classes_
    prior = model.class_prior_
    rata = model.theta_
    varian = model.var_

    skor_log = {}

    for k, nama_kelas in enumerate(kelas):
        ln_prior = math.log(prior[k])
        total_ln = 0.0

        print(f"\n--- Kelas: {nama_kelas.upper()} ---")
        print(f"P({nama_kelas}) = {prior[k]:.4f}, ln P = {ln_prior:.4f}")
        print(f"{'Fitur':<18} | {'x':>8} | {'mean':>8} | {'var':>10} | {'P(x|C)':>10} | {'ln P(x|C)':>10}")
        print("-" * 78)

        for j, nama_fitur in enumerate(fitur):
            x = x_rata[j]
            mu = rata[k, j]
            v = varian[k, j]

            lik = (1.0 / math.sqrt(2.0 * math.pi * v)) * math.exp(-((x - mu) ** 2) / (2.0 * v))
            ln_lik = math.log(max(lik, 1e-300))
            total_ln += ln_lik

            print(f"{nama_fitur:<18} | {x:>8.3f} | {mu:>8.3f} | {v:>10.4f} | {lik:>10.5f} | {ln_lik:>10.4f}")

        skor_log[nama_kelas] = ln_prior + total_ln
        print(f"Log-posterior {nama_kelas.upper()} = {ln_prior:.4f} + ({total_ln:.4f}) = {skor_log[nama_kelas]:.4f}")

    terbesar = max(skor_log.values())
    eksp = {c: math.exp(v - terbesar) for c, v in skor_log.items()}
    jumlah = sum(eksp.values())
    persen = {c: v / jumlah * 100 for c, v in eksp.items()}

    persen_sk = model.predict_proba(x_df)[0] * 100
    urutan = sorted(persen.items(), key=lambda p: p[1], reverse=True)

    print("\n" + "-" * 70)
    print("Probabilitas posterior, manual vs scikit-learn:")
    for i, c in enumerate(kelas):
        batang = "#" * int(persen[c] / 5)
        print(f"  {c.upper():<10} manual: {persen[c]:6.2f}% | sklearn: {persen_sk[i]:6.2f}%  {batang}")

    # ---- 3. profil selera ----
    profil = profil_selera(f_dict)
    genre_utama, p_utama = urutan[0]
    genre_kedua, p_kedua = urutan[1]

    print("\n" + "=" * 70)
    print("3. Profil selera musik")
    print("=" * 70)
    for aspek, isi in profil.items():
        print(f"  {aspek:<10}: {isi}")
    print(f"\nSelera kamu paling dekat ke {genre_utama.upper()} ({p_utama:.2f}%).")
    print(ket_genre.get(genre_utama, ''))

    # ---- 4. rekomendasi ----
    print("\n" + "=" * 70)
    print("4. Rekomendasi")
    print("=" * 70)
    print(f"Genre utama    : {genre_utama.upper()} ({p_utama:.2f}%)")
    print(f"Genre alternatif: {genre_kedua.upper()} ({p_kedua:.2f}%)")

    sudah_ada = set(df_user['track_name'])
    rekomendasi = df[(df['track_genre'] == genre_utama) & (~df['track_name'].isin(sudah_ada))]
    rekomendasi = rekomendasi.sort_values(by='popularity', ascending=False).head(5)

    print(f"\nLagu {genre_utama.upper()} yang bisa dicoba:")
    for no, (_, r) in enumerate(rekomendasi.iterrows(), start=1):
        print(f"  {no}. {r['track_name']} - {r['artists']} (popularitas {r['popularity']})")


# ================= TAMBAHAN UNTUK LAPORAN BAB V =================
print("\n" + "=" * 70)
print("DATA UNTUK LAPORAN (copy mulai dari sini)")
print("=" * 70)


def skor(yt, yp):
    p, r, f, _ = prf(yt, yp, average='macro', zero_division=0)
    return [accuracy_score(yt, yp), p, r, f]


print("Data:", len(df), "| latih:", len(X_train), "| uji:", len(X_test))
dummy = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
print("Baseline [acc, P, R, F1]:", np.round(skor(y_test, dummy.predict(X_test)), 4))
print("Model    [acc, P, R, F1]:", np.round(skor(y_test, y_pred), 4))
print(classification_report(y_test, y_pred, digits=4))
print(model.classes_)
print(confusion_matrix(y_test, y_pred))

hasil = []
for s in range(10):
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
    hasil.append(skor(d, GaussianNB().fit(a, c).predict(b)))
print("10 seed mean:", np.round(np.mean(hasil, axis=0), 4))
print("10 seed std :", np.round(np.std(hasil, axis=0), 4))

kunci = df['track_name'] + " | " + df['artists']
sama = kunci.loc[X_test.index].isin(set(kunci.loc[X_train.index]))
print("Lagu uji yang judul+artisnya ada di data latih:", sama.sum())

for g in ['acoustic', 'edm']:
    idx = y_train[y_train == g].index[:4]
    print(g)
    print(df.loc[idx, ['track_name', 'energy', 'acousticness']].to_string(index=False))

salah = df.loc[X_test.index].assign(prediksi=y_pred)
salah = salah[salah['track_genre'] != salah['prediksi']]
print(salah[['track_name', 'artists', 'track_genre', 'prediksi']].head(10).to_string(index=False))

print(pd.DataFrame(model.theta_, index=model.classes_, columns=fitur).round(3).to_string())
print(pd.DataFrame(np.sqrt(model.var_), index=model.classes_, columns=fitur).round(3).to_string())
