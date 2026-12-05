# SelParasit · Aplikasi Streamlit (notebook 10)

Aplikasi ini menerima gambar apusan darah penuh, mendeteksi sel dengan YOLO, lalu mengklasifikasikan fase setiap sel dengan SVM.

## Struktur
- `app.py`: antarmuka (ungu-pink, gaya website kesehatan).
- `pipeline10.py`: alur inferensi yang sama dengan notebook 10.
- `models/`: model dan berkas pendukung (lihat `models/README.md`).
- `requirements.txt`, `.streamlit/config.toml`.

## Jalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy online (Streamlit Community Cloud)
1. Buat repositori GitHub dan unggah semua isi folder ini, termasuk `models/`.
   Jika `yolo_sel_best.pt` terlalu besar untuk GitHub, pakai Git LFS.
2. Buka share.streamlit.io, pilih repositori, dan `app.py` sebagai berkas utama.
3. Samakan `scikit-learn` di `requirements.txt` dengan `sklearn` yang tercetak di bagian F notebook 10.
   Berkas `.pkl` hanya bisa dibaca dengan versi yang sama.

## Catatan
- Hasil untuk penelitian, bukan diagnosis medis.
- Gametosit dan skizon sangat sedikit datanya, jadi prediksinya belum stabil.
- Tampilan dan alur belum diuji di browser karena Streamlit dan YOLO tidak tersedia di lingkungan saat dibuat.
