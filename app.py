import os
import cv2
import numpy as np
import pandas as pd
import joblib
import streamlit as st

from pipeline10 import analisis, muat_konfigurasi, KELAS, NAMA, WARNA

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
st.set_page_config(page_title="SelParasit · Analisis Malaria", page_icon="🧬", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp { background: #fbf8ff; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1rem; max-width: 1200px; }

.nav { display:flex; align-items:center; justify-content:space-between; padding: 8px 4px 16px 4px; }
.brand { font-weight:700; font-size:1.15rem; color:#3c096c; }
.brand span { color:#f72585; }
.nav-links { color:#7b5e8f; font-size:.9rem; font-weight:500; }
.nav-links b { color:#5a189a; margin-left:18px; }

.hero {
  background: linear-gradient(135deg, #3c096c 0%, #7b2cbf 45%, #f72585 100%);
  color:#fff; border-radius: 28px; padding: 46px 44px; position:relative; overflow:hidden;
  box-shadow: 0 22px 50px rgba(114, 9, 183, .28); margin-bottom: 26px;
}
.hero::after { content:""; position:absolute; right:-80px; top:-80px; width:300px; height:300px;
               border-radius:50%; background: rgba(255,255,255,.10); }
.hero .kicker { display:inline-block; background:rgba(255,255,255,.18); padding:6px 14px; border-radius:999px;
                font-size:.78rem; font-weight:600; letter-spacing:.04em; margin-bottom:16px; }
.hero h1 { color:#fff; font-size:2.5rem; font-weight:700; line-height:1.15; margin:0 0 14px 0; letter-spacing:-.6px; }
.hero p  { color:#fbe7f3; font-size:1.05rem; line-height:1.6; margin:0; max-width:720px; }
.pill { display:inline-block; padding:6px 14px; border-radius:999px; background:rgba(255,255,255,.2);
        color:#fff; font-size:.8rem; font-weight:500; margin:18px 8px 0 0; }

.stat {
  background:#fff; border-radius:20px; padding:18px 20px; border:1px solid #efe4fa;
  box-shadow: 0 10px 26px rgba(114,9,183,.07); height:100%;
}
.stat .v { color:#3c096c; font-size:1.8rem; font-weight:700; line-height:1.1; }
.stat .l { color:#7b5e8f; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; margin-top:6px; }
.stat .s { color:#9d4edd; font-size:.82rem; margin-top:4px; }

.step {
  background:#fff; border-radius:20px; padding:20px; border:1px solid #efe4fa; height:100%;
  box-shadow: 0 8px 22px rgba(114,9,183,.06);
}
.step .no { width:34px; height:34px; border-radius:12px; display:flex; align-items:center; justify-content:center;
            background:linear-gradient(135deg,#7b2cbf,#f72585); color:#fff; font-weight:700; margin-bottom:12px; }
.step h4 { color:#3c096c; margin:0 0 6px 0; font-size:1rem; font-weight:700; }
.step p  { color:#6b5a7b; margin:0; font-size:.9rem; line-height:1.55; }

.card {
  background:#ffffff; border-radius:20px; padding:20px 22px; border:1px solid #efe4fa;
  box-shadow: 0 8px 24px rgba(114,9,183,.07); height:100%;
}
.card h4 { color:#3c096c; margin:0 0 8px 0; font-size:1.02rem; font-weight:700; }
.card p, .card li { color:#5f4f70; font-size:.92rem; line-height:1.6; }
.kpi-label { color:#7b5e8f; font-size:.76rem; text-transform:uppercase; letter-spacing:.08em; font-weight:600; }
.kpi-value { color:#3c096c; font-size:2rem; font-weight:700; line-height:1.15; margin-top:4px; }
.kpi-sub   { color:#9d4edd; font-size:.84rem; margin-top:2px; }

.phase { border-radius:18px; padding:16px 18px; color:#fff; height:100%; }
.phase h4 { color:#fff; margin:0 0 6px 0; font-size:1rem; font-weight:700; }
.phase p  { color:#fff; margin:0; font-size:.88rem; line-height:1.55; }

.badge { display:inline-flex; align-items:center; gap:8px; padding:6px 14px; border-radius:12px;
         color:#fff; font-weight:600; font-size:.88rem; margin:4px 8px 4px 0; }
.dot { width:10px; height:10px; border-radius:50%; display:inline-block; background:#fff; }

.notice {
  background: linear-gradient(90deg, #fff0f7, #f5ecff); border-left:5px solid #f72585; border-radius:14px;
  padding:14px 18px; color:#5a189a; font-size:.92rem; line-height:1.6; margin-top:14px;
}
.section-title { color:#3c096c; font-weight:700; font-size:1.3rem; margin:26px 0 12px 0; }
.muted { color:#7b5e8f; font-size:.9rem; }

div[data-testid="stFileUploader"] section { border:2px dashed #c77dff; border-radius:18px; background:#fdf7ff; }
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:#f3e8ff; border-radius:12px; padding:8px 18px; color:#5a189a; font-weight:600; }
.stTabs [aria-selected="true"] { background:linear-gradient(90deg,#7b2cbf,#f72585) !important; color:#fff !important; }
.stButton button, .stDownloadButton button {
  background:linear-gradient(90deg,#7b2cbf,#f72585); color:#fff; border:none; border-radius:12px; font-weight:600; padding:8px 18px;
}
.footer { text-align:center; color:#9a8aa9; font-size:.82rem; margin-top:40px; padding:20px 0; border-top:1px solid #efe4fa; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def tampil(html):
    # satu baris agar markdown tidak menganggap indentasi sebagai blok kode
    st.markdown(" ".join(html.split()), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    from ultralytics import YOLO
    yolo_path = os.path.join(MODELS, "yolo_sel_best.pt")
    svm_path = os.path.join(MODELS, "model_svm_10.pkl")
    cfg_path = os.path.join(MODELS, "config.json")
    for p in (yolo_path, svm_path, cfg_path):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    t_mean, t_std, cfg = muat_konfigurasi(MODELS)
    return YOLO(yolo_path), joblib.load(svm_path), t_mean, t_std


# ---------- Navigasi dan hero ----------
tampil("""
<div class="nav">
  <div class="brand">🧬 Sel<span>Parasit</span></div>
  <div class="nav-links">Analisis <b>·</b> Performa <b>·</b> Panduan</div>
</div>
""")

tampil("""
<div class="hero">
  <div class="kicker">ALAT BANTU PENELITIAN · MALARIA</div>
  <h1>Tentukan fase parasit malaria dari satu gambar apusan darah</h1>
  <p>Unggah foto atau ambil gambar langsung dari kamera. Sistem mencari setiap sel darah merah,
  lalu menilai apakah sel itu normal atau terinfeksi, dan pada fase apa parasitnya berada.
  Hasilnya bisa diunduh sebagai CSV.</p>
  <span class="pill">YOLO11n-seg · deteksi sel</span>
  <span class="pill">SVM · 83 fitur · klasifikasi fase</span>
  <span class="pill">Normalisasi warna Reinhard</span>
</div>
""")

# ---------- Ringkasan angka utama ----------
s1, s2, s3, s4 = st.columns(4)
for col, (v, l, sub) in zip([s1, s2, s3, s4], [
    ("4.454", "Sel dalam data", "dari 104 gambar MP-IDB"),
    ("0,907", "Macro-F1 validasi", "rata-rata F1 semua kelas"),
    ("96 %", "Sel terdeteksi", "recall pada ambang 0,10"),
    ("87 %", "Trofozoit benar", "terdeteksi dan diklasifikasi benar"),
]):
    col.markdown(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    conf = st.slider("Ambang keyakinan deteksi", 0.05, 0.90, 0.10, 0.05,
                     help="Makin rendah ambangnya, makin banyak sel yang terdeteksi. Default 0,10 memberi recall trofozoit lebih tinggi.")
    st.caption("Ambang 0,10 dipilih karena paling banyak menangkap trofozoit. Jumlah sel total per gambar belum tervalidasi.")
    st.markdown("---")
    st.markdown("**Keterangan warna**")
    for kode in KELAS:
        r, g, b = WARNA[kode]
        st.markdown(f'<span class="badge" style="background:rgb({r},{g},{b})"><span class="dot"></span>{NAMA[kode]}</span>',
                    unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Alat penelitian. Hasilnya bukan diagnosis dan tidak menggantikan pemeriksaan oleh tenaga medis.")

tab_analisis, tab_performa, tab_panduan = st.tabs(["🔬 Analisis", "📊 Performa model", "📖 Panduan & tentang"])

# ---------- Tab Analisis ----------
with tab_analisis:
    tampil('<div class="section-title">Cara pakai</div>')
    l1, l2, l3, l4 = st.columns(4)
    for col, (no, judul, teks) in zip([l1, l2, l3, l4], [
        ("1", "Masukkan gambar", "Unggah berkas JPG atau PNG, atau ambil foto langsung dari kamera."),
        ("2", "Deteksi sel", "YOLO mencari semua sel darah merah pada gambar penuh."),
        ("3", "Tentukan fase", "Setiap sel dinilai SVM: normal, trofozoit, skizon, atau gametosit."),
        ("4", "Baca hasil", "Lihat ringkasan, gambar berkotak, dan tabel per sel."),
    ]):
        col.markdown(f'<div class="step"><div class="no">{no}</div><h4>{judul}</h4><p>{teks}</p></div>',
                     unsafe_allow_html=True)

    tampil('<div class="section-title">Masukkan gambar</div>')
    tab_unggah, tab_kamera = st.tabs(["📁 Unggah gambar", "📷 Ambil foto"])
    with tab_unggah:
        berkas = st.file_uploader("Pilih gambar apusan darah (JPG atau PNG)", type=["jpg", "jpeg", "png"],
                                  label_visibility="collapsed")
    with tab_kamera:
        foto = st.camera_input("Arahkan kamera ke gambar apusan darah atau layar mikroskop",
                               label_visibility="collapsed")
        st.caption("Tips: pastikan gambar tajam, cahaya merata, dan seluruh area apusan terlihat. "
                   "Jika memotret layar, hindari pantulan cahaya.")

    sumber = foto if foto is not None else berkas

    if sumber is None:
        tampil("""
        <div class="card" style="margin-top:14px">
          <h4>Belum ada gambar</h4>
          <p>Pilih salah satu tab di atas. Gambar penuh bisa langsung dipakai, tidak perlu dipotong lebih dulu.
          Jika memakai kamera, izinkan browser mengakses kamera saat diminta.</p>
        </div>
        """)
    else:
        data = np.frombuffer(sumber.getvalue(), np.uint8)
        gambar = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if gambar is None:
            st.error("Gambar tidak bisa dibaca. Coba unggah ulang dalam format JPG atau PNG, atau ambil foto lagi.")
        else:
            try:
                yolo, svm, t_mean, t_std = muat_model()
            except FileNotFoundError as e:
                st.error(f"Model belum lengkap. Berkas yang hilang: {e}")
                st.stop()
            with st.spinner("Mendeteksi dan menentukan fase setiap sel..."):
                sel, beranotasi, terdeteksi = analisis(gambar, yolo, svm, t_mean, t_std, conf=conf)

            hitung = {k: 0 for k in KELAS}
            for s in sel:
                hitung[s["kode"]] += 1
            total = len(sel)
            terinfeksi = total - hitung["normal"]
            persen = (terinfeksi / total * 100) if total else 0.0

            tampil('<div class="section-title">Ringkasan</div>')
            kpi = st.columns(5)
            kpi_data = [
                ("Sel dianalisis", total, "sel yang lolos deteksi"),
                ("Sel terinfeksi", terinfeksi, f"{persen:.1f}% dari sel"),
                ("Trofozoit", hitung["trofozoit"], "parasit fase muda"),
                ("Skizon", hitung["skizon"], "parasit membelah"),
                ("Gametosit", hitung["gametosit"], "bentuk seksual"),
            ]
            for col, (label, nilai, sub) in zip(kpi, kpi_data):
                col.markdown(
                    f'<div class="card"><div class="kpi-label">{label}</div>'
                    f'<div class="kpi-value">{nilai}</div><div class="kpi-sub">{sub}</div></div>',
                    unsafe_allow_html=True,
                )

            tampil('<div class="section-title">Hasil pada gambar</div>')
            kiri, kanan = st.columns([3, 2], gap="large")
            with kiri:
                st.image(beranotasi, use_container_width=True,
                         caption="Setiap kotak adalah satu sel. Warna kotak menunjukkan fase yang ditentukan.")
            with kanan:
                tampil('<div class="card"><div class="kpi-label">Komposisi sel</div></div>')
                if total:
                    df_hitung = pd.DataFrame({"Fase": [NAMA[k] for k in KELAS],
                                              "Jumlah": [hitung[k] for k in KELAS]}).set_index("Fase")
                    st.bar_chart(df_hitung, color="#9d4edd")
                    st.caption("Jumlah sel per fase pada gambar ini.")
                else:
                    tampil('<p class="muted">Tidak ada sel yang lolos deteksi pada ambang ini. Coba turunkan ambang di sidebar.</p>')

            if sel:
                tampil('<div class="section-title">Arti setiap fase</div>')
                fase_info = {
                    "normal": ("Normal", "Sel darah merah tanpa parasit. Ini kelas paling banyak di data latih."),
                    "trofozoit": ("Trofozoit", "Parasit fase muda, termasuk bentuk cincin (ring), yang digabung ke trofozoit."),
                    "skizon": ("Skizon", "Parasit yang membelah menjadi banyak inti. Datanya sedikit, jadi hasilnya perlu dicek ulang."),
                    "gametosit": ("Gametosit", "Bentuk seksual parasit. Datanya paling sedikit, jadi hasilnya paling kurang stabil."),
                }
                kolom_fase = st.columns(4)
                for col, kode in zip(kolom_fase, KELAS):
                    r, g, b = WARNA[kode]
                    judul, teks = fase_info[kode]
                    col.markdown(
                        f'<div class="phase" style="background:rgb({r},{g},{b})"><h4>{judul}</h4>'
                        f'<p>{teks}</p></div>', unsafe_allow_html=True)

                tampil('<div class="section-title">Detail per sel</div>')
                df = pd.DataFrame(sel)
                df = df[["fase", "x", "y", "keyakinan"]].rename(
                    columns={"fase": "Fase", "x": "X", "y": "Y", "keyakinan": "Skor keputusan"})
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption("X dan Y adalah posisi pusat sel dalam piksel. Skor keputusan adalah nilai tertinggi fungsi keputusan SVM. "
                           "Makin tinggi, makin jauh sel dari batas keputusan. Ini bukan probabilitas.")
                st.download_button("⬇️ Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_sel.csv", mime="text/csv")

            tampil(
                '<div class="notice"><b>Perhatian.</b> Hasil ini adalah bantuan untuk penelitian. '
                'Skizon dan gametosit sangat jarang di data latih, sehingga prediksinya kurang stabil. '
                'Untuk keputusan klinis, pemeriksaan oleh tenaga medis tetap diperlukan.</div>'
            )

# ---------- Tab Performa ----------
with tab_performa:
    tampil('<div class="section-title">Seberapa baik modelnya?</div>')
    m1, m2, m3, m4 = st.columns(4)
    for col, (judul, teks) in zip([m1, m2, m3, m4], [
        ("Akurasi", "Dari semua sel yang dinilai, berapa persen tebakannya benar. Bisa tampak tinggi hanya karena kelas normal mendominasi."),
        ("Presisi", "Dari sel yang diberi label suatu fase, berapa persen yang memang fase itu."),
        ("Recall", "Dari sel yang seharusnya berfase tertentu, berapa persen yang berhasil ditemukan."),
        ("F1 dan macro-F1", "F1 menyeimbangkan presisi dan recall. Macro-F1 adalah rata-rata F1 semua kelas dengan bobot sama."),
    ]):
        col.markdown(f'<div class="card"><h4>{judul}</h4><p>{teks}</p></div>', unsafe_allow_html=True)

    tampil('<div class="section-title">Hasil validasi klasifikasi fase</div>')
    ringkas_path = os.path.join(MODELS, "ringkasan_validasi.csv")
    cm_path = os.path.join(MODELS, "cm_validasi.png")
    if os.path.exists(ringkas_path):
        ring = pd.read_csv(ringkas_path)
        st.dataframe(ring, use_container_width=True, hide_index=True)
    else:
        st.info("ringkasan_validasi.csv belum ada di folder models.")
    if os.path.exists(cm_path):
        st.image(cm_path, caption="Confusion matrix. Baris adalah fase sebenarnya, kolom adalah fase hasil tebakan.", width=560)
    tampil(
        '<div class="notice">Angka ini diukur dengan validasi silang per gambar, sehingga gambar yang dipakai untuk menguji '
        'tidak pernah dipakai untuk melatih. Untuk gametosit dan skizon, jumlah selnya sangat sedikit sehingga angkanya belum stabil.</div>'
    )

    tampil('<div class="section-title">Deteksi sel pada gambar penuh (uji fold 4)</div>')
    st.markdown(
        """
| Ambang deteksi | Recall deteksi | Trofozoit benar | Normal benar | Akurasi |
|---|---|---|---|---|
| 0,10 (default) | 0,958 | 0,873 | 0,927 | 0,950 |
| 0,25 | 0,871 | 0,659 | 0,913 | 0,961 |
        """
    )
    st.caption("Diukur pada 939 sel beranotasi di gambar uji fold 4. Gametosit dan skizon terlalu sedikit untuk dinilai di sini.")

# ---------- Tab Panduan ----------
with tab_panduan:
    tampil('<div class="section-title">Bagaimana sistem ini bekerja</div>')
    langkah = [
        ("Deteksi sel", "YOLO11n-seg mencari dan menandai setiap sel darah merah pada gambar penuh. Hasilnya berupa kontur sel."),
        ("Normalisasi warna", "Warna setiap gambar disamakan dengan metode Reinhard, supaya perbedaan pewarnaan antar laboratorium tidak mengganggu."),
        ("Ekstraksi fitur", "Setiap sel dipotong dan diubah menjadi 83 fitur: warna, tekstur, dan bentuk."),
        ("Penentuan fase", "SVM dengan kernel RBF menentukan fase: normal, trofozoit, skizon, atau gametosit."),
    ]
    c1, c2 = st.columns(2)
    for i, (judul, teks) in enumerate(langkah):
        (c1 if i % 2 == 0 else c2).markdown(
            f'<div class="card" style="margin-bottom:14px"><h4>{i + 1}. {judul}</h4><p>{teks}</p></div>',
            unsafe_allow_html=True)

    tampil('<div class="section-title">Data dan batasan</div>')
    d1, d2 = st.columns(2)
    d1.markdown(
        """
<div class="card"><h4>Data</h4>
<ul>
<li>Dataset publik MP-IDB, <i>P. falciparum</i>, 104 gambar apusan darah.</li>
<li>4.454 sel: 3.260 normal, 1.169 trofozoit, 18 skizon, dan 7 gametosit.</li>
<li>Pembagian data dilakukan per gambar, supaya hasil uji tidak terlalu optimistis.</li>
</ul></div>
        """, unsafe_allow_html=True)
    d2.markdown(
        """
<div class="card"><h4>Batasan</h4>
<ul>
<li>Hanya dilatih pada satu dataset publik. Belum diuji di laboratorium lain.</li>
<li>Gametosit dan skizon sangat sedikit datanya.</li>
<li>Jumlah total sel per gambar belum tervalidasi terhadap penghitungan manual.</li>
<li>Ini alat penelitian, bukan alat diagnosis.</li>
</ul></div>
        """, unsafe_allow_html=True)

    tampil('<div class="section-title">Istilah</div>')
    with st.expander("Apa arti Recall, Presisi, dan F1?"):
        st.markdown(
            "- **Recall:** dari semua sel yang seharusnya ditemukan, berapa yang berhasil ditemukan.\n"
            "- **Presisi:** dari semua yang ditandai, berapa yang benar.\n"
            "- **F1:** rata-rata harmonis recall dan presisi. Nilainya tinggi hanya jika keduanya tinggi.\n"
            "- **Macro-F1:** rata-rata F1 semua kelas dengan bobot sama, sehingga kelas yang jarang ikut dihitung."
        )
    with st.expander("Apa arti ambang keyakinan?"):
        st.markdown(
            "Ambang adalah batas minimum keyakinan YOLO agar sebuah sel dianggap terdeteksi. "
            "Ambang rendah menangkap lebih banyak sel, tetapi juga bisa memasukkan sel yang sebenarnya tidak perlu. "
            "Ambang tinggi lebih ketat, tetapi sering melewatkan trofozoit."
        )
    with st.expander("Mengapa hasilnya kosong atau tidak masuk akal?"):
        st.markdown(
            "- Pastikan gambar berformat JPG atau PNG dan cukup terang serta tajam.\n"
            "- Gambar yang sangat kecil atau buram menyulitkan deteksi sel.\n"
            "- Jika tidak ada sel terdeteksi, coba turunkan ambang di sidebar.\n"
            "- Jika sel terdeteksi tetapi fasenya terasa janggal, anggap sebagai petunjuk awal dan periksa ulang secara manual."
        )

    tampil(
        '<div class="card" style="margin-top:20px"><h4>Tentang proyek</h4>'
        '<p>Proyek ini dikembangkan sebagai penelitian mahasiswa untuk menguji metode deteksi dan klasifikasi fase '
        'parasit malaria berbasis YOLO dan SVM. Model dan kode dapat ditelusuri di repositori proyek.</p></div>'
    )

tampil('<div class="footer">SelParasit · alat bantu penelitian · bukan pengganti diagnosis medis</div>')
