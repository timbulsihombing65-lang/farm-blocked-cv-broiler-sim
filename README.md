# farm-blocked-cv-broiler-sim

Simulasi koefisien variasi (CV) bobot badan broiler dalam **Rancangan Acak Kelompok (RAK)**, dengan **farm sebagai blok**. Repo ini dipakai untuk merancang percobaan lapang: berapa farm dan kandang yang diperlukan agar pengaruh suatu perlakuan terhadap keseragaman bobot dapat terdeteksi secara statistik.

## Latar

Keseragaman bobot badan menentukan efisiensi pemotongan dan harga jual broiler. Di lapangan, CV antar-farm sering berbeda jauh karena manajemen, kualitas DOC, dan kondisi kandang. Jika farm tidak diperlakukan sebagai blok, keragaman itu masuk ke galat dan menutupi pengaruh perlakuan. Simulasi ini memisahkan dua sumber keragaman tersebut.

## Model

Untuk kandang *k* pada farm *j* dengan perlakuan *i*:

- Rataan BB: μ<sub>ijk</sub> = μ + τ<sub>i</sub> + β<sub>j</sub> + ε<sub>ijk</sub>
- CV: CV<sub>ijk</sub> = CV₀ + δ<sub>i</sub> + γ<sub>j</sub> + e<sub>ijk</sub>
- Bobot ayam individu: BB ~ Normal(μ<sub>ijk</sub>, μ<sub>ijk</sub> × CV<sub>ijk</sub>/100)

dengan τ dan δ sebagai efek perlakuan, β dan γ sebagai efek farm (blok), serta ε dan e sebagai keragaman antar-kandang.

Analisis per kandang memakai ANOVA RAK:

```
respons ~ perlakuan + farm
```

untuk tiga respons: CV (%), rataan BB (g), dan keseragaman (% ayam dalam ±10% rataan).

## Cara menjalankan

```bash
pip install -r requirements.txt

# satu dataset + ANOVA
python broiler_cv_sim.py

# dengan analisis daya uji (power) untuk 3–12 farm
python broiler_cv_sim.py --power --reps 300
```

Parameter yang bisa diubah:

| Opsi | Default | Arti |
|---|---|---|
| `--farms` | 6 | jumlah farm (blok) |
| `--houses` | 2 | kandang per perlakuan per farm |
| `--birds` | 100 | ayam ditimbang per kandang |
| `--bw` | 2000 | rataan BB kontrol (g) |
| `--bw-effect` | 40 | selisih BB perlakuan vs kontrol (g) |
| `--cv` | 9.0 | CV dasar kontrol (%) |
| `--cv-effect` | -1.0 | selisih CV perlakuan vs kontrol (poin %) |
| `--seed` | 2026 | benih acak agar hasil dapat diulang |
| `--reps` | 200 | ulangan simulasi per titik daya uji |

Keragaman antar-farm dan antar-kandang diatur di kelas `SimConfig` dalam `broiler_cv_sim.py`.

## Keluaran (folder `output/`)

- `data_ayam.csv` — bobot setiap ayam
- `ringkasan_kandang.csv` — rataan, SD, CV, dan keseragaman per kandang
- `cv_per_farm.png` — sebaran CV per farm dan perlakuan
- `daya_uji.csv` dan `daya_uji.png` — daya uji menurut jumlah farm (jika `--power`)

## Catatan

Nilai default (BB 2.000 g umur 35 hari, CV 9%, penurunan CV 1 poin) adalah asumsi ilustratif. Ganti dengan data lapang sendiri sebelum hasil daya uji dipakai untuk menentukan ukuran percobaan.

## Penulis

Timbul Sihombing — Program Doktor Ilmu Peternakan, Universitas Jenderal Soedirman
