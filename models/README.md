# Letakkan berkas model di sini

| Berkas | Dari notebook 10 | Keterangan |
|---|---|---|
| `yolo_sel_best.pt` | bagian F | Model YOLO deteksi sel |
| `model_svm_10.pkl` | bagian C dan F | Model SVM fase |
| `config.json` | bagian F | Statistik normalisasi Reinhard dan versi scikit-learn |
| `ringkasan_validasi.csv` | bagian B dan F | Ditampilkan di tab Performa model |
| `cm_validasi.png` | bagian B | Confusion matrix untuk tab Performa model |

Aplikasi tidak bisa berjalan tanpa `yolo_sel_best.pt`, `model_svm_10.pkl`, dan `config.json`.
