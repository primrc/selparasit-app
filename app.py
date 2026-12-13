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
.stApp { background: linear-gradient(180deg, #faf5ff 0%, #fff5fa 100%); }
header[data-testid="stHeader"] { background: transparent; }

.hero {
  background: linear-gradient(135deg, #5a189a 0%, #9d4edd 45%, #f72585 100%);
  color: #fff; border-radius: 24px; padding: 34px 38px; position: relative; overflow: hidden;
  box-shadow: 0 18px 40px rgba(114, 9, 183, .25); margin-bottom: 22px;
}
.hero::after {
  content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; background: rgba(255,255,255,.12);
}
.hero h1 { color: #fff; font-size: 2.1rem; font-weight: 700; margin: 0 0 8px 0; letter-spacing: -.4px; }
.hero p  { color: #fbe7f3; font-size: 1.02rem; margin: 0; max-width: 680px; }
.pill { display: inline-block; padding: 6px 14px; border-radius: 999px; background: rgba(255,255,255,.2);
        color: #fff; font-size: .8rem; font-weight: 500; margin: 14px 8px 0 0; }

.card {
  background: #ffffff; border-radius: 20px; padding: 20px 22px; border: 1px solid #f0e3f7;
  box-shadow: 0 8px 24px rgba(114, 9, 183, .08); height: 100%;
}
.kpi-label { color: #7b5e8f; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
.kpi-value { color: #3c096c; font-size: 2rem; font-weight: 700; line-height: 1.15; margin-top: 4px; }
.kpi-sub   { color: #9d4edd; font-size: .85rem; margin-top: 2px; }

.badge { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 12px;
         color: #fff; font-weight: 600; font-size: .88rem; margin: 4px 8px 4px 0; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; background: #fff; }

.notice {
  background: linear-gradient(90deg, #fff0f7, #f5ecff); border-left: 5px solid #f72585; border-radius: 14px;
  padding: 14px 18px; color: #5a189a; font-size: .92rem; margin-top: 14px;
}
.section-title { color: #3c096c; font-weight: 700; font-size: 1.2rem; margin: 18px 0 10px 0; }
.muted { color: #7b5e8f; font-size: .9rem; }

div[data-testid="stFileUploader"] section {
  border: 2px dashed #c77dff; border-radius: 18px; background: #fdf7ff;
}
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
  background: #f3e8ff; border-radius: 12px; padding: 8px 18px; color: #5a189a; font-weight: 600;
}
.stTabs [aria-selected="true"] { background: linear-gradient(90deg, #7b2cbf, #f72585) !important; color: #fff !important; }
.stButton button, .stDownloadButton button {
  background: linear-gradient(90deg, #7b2cbf, #f72585); color: #fff; border: none; border-radius: 12px;
  font-weight: 600; padding: 8px 18px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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


st.markdown(
    """
    <div class="hero">
      <h1>🧬 SelParasit · Analisis Malaria</h1>
      <p>Unggah gambar apusan darah tipis. Sistem mendeteksi setiap sel dengan YOLO, lalu mengklasifikasikan
      fase Plasmodium falciparum dengan SVM. Hasil ditampilkan per sel dan per kelas.</p>
      <span class="pill">YOLO11n-seg</span><span class="pill">SVM · 83 fitur</span>
      <span class="pill">Normalisasi Reinhard</span><span class="pill">Penyeimbangan kelas</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    conf = st.slider("Ambang keyakinan deteksi", 0.05, 0.90, 0.10, 0.05,
                     help="Default 0,10: recall trofozoit lebih tinggi. Jumlah sel total belum tervalidasi.")
    st.markdown("---")
    st.markdown("**Legenda**")
    for kode in KELAS:
        r, g, b = WARNA[kode]
        st.markdown(f'<span class="badge" style="background:rgb({r},{g},{b})"><span class="dot"></span>{NAMA[kode]}</span>',
                    unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Alat penelitian. Bukan pengganti diagnosis oleh tenaga medis.")

tab_analisis, tab_performa, tab_tentang = st.tabs(["🔬 Analisis", "📊 Performa model", "ℹ️ Tentang"])

with tab_analisis:
    berkas = st.file_uploader("Unggah gambar apusan darah (JPG atau PNG)", type=["jpg", "jpeg", "png"])
    if berkas is None:
        st.markdown(
            '<div class="card"><div class="kpi-label">Mulai</div>'
            '<p class="muted" style="margin:6px 0 0 0">Pilih satu gambar apusan darah tipis. Gambar penuh bisa langsung diunggah, '
            'tidak perlu dipotong terlebih dahulu.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        data = np.frombuffer(berkas.getvalue(), np.uint8)
        gambar = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if gambar is None:
            st.error("Berkas tidak bisa dibaca sebagai gambar.")
        else:
            try:
                yolo, svm, t_mean, t_std = muat_model()
            except FileNotFoundError as e:
                st.error(f"Model belum lengkap. Berkas yang hilang: {e}")
                st.stop()
            with st.spinner("Mendeteksi dan mengklasifikasikan sel..."):
                sel, beranotasi, terdeteksi = analisis(gambar, yolo, svm, t_mean, t_std, conf=conf)

            hitung = {k: 0 for k in KELAS}
            for s in sel:
                hitung[s["kode"]] += 1
            total = len(sel)
            terinfeksi = total - hitung["normal"]
            persen = (terinfeksi / total * 100) if total else 0.0

            st.markdown('<div class="section-title">Ringkasan</div>', unsafe_allow_html=True)
            kpi = st.columns(5)
            kpi_data = [
                ("Sel dianalisis", total, "sel dengan kualitas cukup"),
                ("Sel terinfeksi", terinfeksi, f"{persen:.1f}% dari sel"),
                ("Trofozoit", hitung["trofozoit"], "fase matang awal"),
                ("Skizon", hitung["skizon"], "fase pembelahan"),
                ("Gametosit", hitung["gametosit"], "fase seksual"),
            ]
            for col, (label, nilai, sub) in zip(kpi, kpi_data):
                col.markdown(
                    f'<div class="card"><div class="kpi-label">{label}</div>'
                    f'<div class="kpi-value">{nilai}</div><div class="kpi-sub">{sub}</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="section-title">Hasil pada gambar</div>', unsafe_allow_html=True)
            kiri, kanan = st.columns([3, 2], gap="large")
            with kiri:
                st.image(beranotasi, use_container_width=True)
            with kanan:
                st.markdown('<div class="card"><div class="kpi-label">Komposisi sel</div>', unsafe_allow_html=True)
                if total:
                    df_hitung = pd.DataFrame({"Fase": [NAMA[k] for k in KELAS],
                                              "Jumlah": [hitung[k] for k in KELAS]}).set_index("Fase")
                    st.bar_chart(df_hitung, color="#9d4edd")
                else:
                    st.markdown('<p class="muted">Tidak ada sel yang lolos filter pada ambang ini.</p>',
                                unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            if sel:
                st.markdown('<div class="section-title">Detail per sel</div>', unsafe_allow_html=True)
                df = pd.DataFrame(sel)
                df = df[["fase", "x", "y", "keyakinan"]].rename(
                    columns={"fase": "Fase", "x": "X", "y": "Y", "keyakinan": "Skor keputusan"})
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.download_button("⬇️ Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_sel.csv", mime="text/csv")

            st.markdown(
                '<div class="notice"><b>Perhatian.</b> Skizon dan gametosit jarang di data latih, sehingga prediksinya '
                'kurang stabil. Lihat tab Performa model sebelum menafsirkan hasil untuk fase tersebut.</div>',
                unsafe_allow_html=True,
            )

with tab_performa:
    st.markdown('<div class="section-title">Kinerja model (validasi silang 5 fold per gambar)</div>', unsafe_allow_html=True)
    ringkas_path = os.path.join(MODELS, "ringkasan_validasi.csv")
    cm_path = os.path.join(MODELS, "cm_validasi.png")
    if os.path.exists(ringkas_path):
        ring = pd.read_csv(ringkas_path)
        st.dataframe(ring, use_container_width=True, hide_index=True)
    else:
        st.info("ringkasan_validasi.csv belum ada di folder models.")
    if os.path.exists(cm_path):
        st.image(cm_path, caption="Confusion matrix (validasi silang)", width=520)
    st.markdown(
        '<div class="notice">Angka ini diukur pada gambar yang tidak dipakai untuk melatih fold tersebut. '
        'Untuk gametosit dan skizon, jumlah sel sangat sedikit sehingga angkanya belum stabil.</div>',
        unsafe_allow_html=True,
    )

with tab_tentang:
    st.markdown(
        """
        <div class="card">
        <div class="kpi-label">Cara kerja</div>
        <ol style="color:#3c096c; line-height:1.8">
          <li><b>Deteksi sel.</b> YOLO11n-seg mencari dan menyegmentasi setiap sel darah merah pada gambar penuh.</li>
          <li><b>Normalisasi warna.</b> Warna setiap gambar disamakan dengan metode Reinhard supaya perbedaan pewarnaan tidak mengganggu.</li>
          <li><b>Fitur.</b> Setiap sel diubah menjadi 83 fitur warna, tekstur, dan bentuk.</li>
          <li><b>Klasifikasi.</b> SVM dengan kernel RBF memprediksi fase: normal, trofozoit, skizon, atau gametosit.</li>
        </ol>
        <div class="kpi-label" style="margin-top:12px">Batasan</div>
        <ul style="color:#5a189a; line-height:1.7">
          <li>Dilatih pada satu dataset publik (MP-IDB). Belum diuji di laboratorium lain.</li>
          <li>Gametosit dan skizon sangat sedikit datanya.</li>
          <li>Ini alat penelitian, bukan alat diagnosis.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
