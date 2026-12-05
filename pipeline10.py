"""Alur inferensi notebook 10: gambar penuh -> YOLO (sel) -> potong -> Reinhard -> fitur 83 -> SVM.
Fungsi fitur, jendela potongan, dan normalisasi disamakan dengan notebook 10."""
import json, os
import numpy as np
import cv2
import joblib
from scipy import stats as sstats
from skimage import measure, morphology, segmentation, feature
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import threshold_multiotsu
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 128
KELAS = ["normal", "trofozoit", "skizon", "gametosit"]
NAMA = {"normal": "Normal", "trofozoit": "Trofozoit", "skizon": "Skizon", "gametosit": "Gametosit"}
WARNA = {"normal": (42, 157, 143), "trofozoit": (231, 111, 81), "skizon": (247, 37, 133), "gametosit": (114, 9, 183)}
MARGIN = 10

YY, XX = np.mgrid[:SIZE, :SIZE]
CENTER = (YY - SIZE / 2) ** 2 + (XX - SIZE / 2) ** 2 <= (0.42 * SIZE) ** 2


def _skew(v):
    return float(sstats.skew(v)) if v.std() > 0 else 0.0     # kemencengan tidak terdefinisi pada nilai konstan


def _stats(v):
    return [v.mean(), v.std(), *np.percentile(v, [5, 50, 95]), _skew(v)]


def f_warna(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
    feats = []
    for ch in (lab[:, 0], lab[:, 1], lab[:, 2], hsv[:, 1], hsv[:, 2]):
        feats += _stats(ch)
    ang = hsv[:, 0] / 180.0 * 2 * np.pi
    c, s = np.cos(ang).mean(), np.sin(ang).mean()
    return np.array(feats + [c, s, np.hypot(c, s)])


def f_tekstur(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    q = (g // 8).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 2, 4], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    gl = [graycoprops(glcm, p).mean(axis=1) for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")]
    l1 = local_binary_pattern(g, 8, 1, "uniform");  h1 = np.histogram(l1, bins=10, range=(0, 10), density=True)[0]
    l2 = local_binary_pattern(g, 16, 2, "uniform"); h2 = np.histogram(l2, bins=18, range=(0, 18), density=True)[0]
    return np.concatenate([np.concatenate(gl), h1, h2])


def f_bentuk(im):
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float64)
    try:
        t0, t1 = threshold_multiotsu(L, classes=3)
    except ValueError:
        return np.zeros(7)
    dark = (L < t0) & CENTER
    cell = (L < t1) & CENTER
    props = [p for p in measure.regionprops(measure.label(dark)) if p.area >= 5]
    if not props:
        return np.array([0, 0, 0, 0, 0, 0, cell.mean()])
    big = max(props, key=lambda p: p.area)
    contrast = (L[cell & ~dark].mean() - L[dark].mean()) if (cell & ~dark).any() else 0.0
    return np.array([dark.sum() / CENTER.sum(), len(props), big.area / CENTER.sum(),
                     big.eccentricity, big.solidity, contrast, cell.mean()])


def fitur_gabungan(im128):
    return np.nan_to_num(np.concatenate([f_warna(im128), f_tekstur(im128), f_bentuk(im128)]))


def lab_stats(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    return lab.mean(0), lab.std(0)


def reinhard(crop_bgr, src_mean, src_std, t_mean, t_std):
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = (lab - src_mean) / (src_std + 1e-6) * t_std + t_mean
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def segment_rbc(img):
    s = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1], (7, 7), 0)
    _, fg = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = morphology.remove_small_objects(ndi.binary_fill_holes(morphology.opening(fg > 0, morphology.disk(3))), 500)
    single = [p for p in measure.regionprops(measure.label(fg)) if p.solidity > 0.95 and p.area > 2000]
    r_ref = float(np.median([np.sqrt(p.area / np.pi) for p in single])) if single else 70.0
    dist = ndi.distance_transform_edt(fg)
    pk = feature.peak_local_max(dist, min_distance=int(r_ref * 0.8), labels=measure.label(fg), exclude_border=False)
    mk = np.zeros(dist.shape, int); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    return segmentation.watershed(-dist, mk, mask=fg), r_ref


def muat_konfigurasi(folder):
    cfg = json.load(open(os.path.join(folder, "config.json")))
    return np.array(cfg["reinhard_t_mean"]), np.array(cfg["reinhard_t_std"]), cfg


def analisis(gambar_bgr, yolo, svm, t_mean, t_std, conf=0.25, iou=0.7):
    """Mengembalikan (daftar sel, gambar beranotasi RGB, jumlah sel terdeteksi YOLO)."""
    H, W = gambar_bgr.shape[:2]
    res = yolo.predict(source=gambar_bgr, imgsz=640, conf=conf, iou=iou, verbose=False)[0]
    anotasi = gambar_bgr.copy()
    if res.masks is None:
        return [], cv2.cvtColor(anotasi, cv2.COLOR_BGR2RGB), 0

    polys = [np.array(p, dtype=np.int32) for p in res.masks.xy]
    _, r_ref = segment_rbc(gambar_bgr)
    S = int(round(1.2 * 2 * r_ref))
    sm, ss = lab_stats(gambar_bgr)
    pad = cv2.copyMakeBorder(gambar_bgr, S, S, S, S, cv2.BORDER_REFLECT)

    fitur, info = [], []
    for p in polys:
        if len(p) < 3:
            continue
        x, y, w, h = cv2.boundingRect(p)
        if x <= MARGIN or y <= MARGIN or x + w >= W - MARGIN or y + h >= H - MARGIN:
            continue                                   # sel terpotong tepi, sama seperti notebook 02
        M = cv2.moments(p)
        if M["m00"] == 0:
            continue
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        crop = pad[cy + S - S // 2: cy + S + S // 2, cx + S - S // 2: cx + S + S // 2]
        crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        fitur.append(fitur_gabungan(reinhard(crop, sm, ss, t_mean, t_std)))
        info.append((p, cx, cy))

    sel = []
    if fitur:
        X = np.vstack(fitur)
        pred = svm.predict(X)
        skor = svm.decision_function(X)
        overlay = anotasi.copy()
        for (p, cx, cy), kode, s in zip(info, pred, np.atleast_2d(skor)):
            warna = WARNA.get(kode, (255, 255, 255))[::-1]
            cv2.fillPoly(overlay, [p], warna)
            cv2.polylines(anotasi, [p], True, warna, 3)
            sel.append({"kode": str(kode), "fase": NAMA.get(kode, kode), "x": cx, "y": cy,
                        "keyakinan": round(float(np.max(s)), 3)})
        anotasi = cv2.addWeighted(overlay, 0.25, anotasi, 0.75, 0)
    return sel, cv2.cvtColor(anotasi, cv2.COLOR_BGR2RGB), len(polys)
