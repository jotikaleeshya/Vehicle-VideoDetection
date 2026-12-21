"""Dashboard: penghitung kendaraan per jenis dari video (YOLO + ByteTrack + garis virtual).

Halaman utama membaca hasil yang SUDAH dihitung (cepat, tidak butuh model).
Tab terakhir memungkinkan mengunggah klip pendek (lambat, hanya di CPU).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import data as D  # noqa: E402
from lib.assets import get_asset, upload_enabled  # noqa: E402

st.set_page_config(page_title="TrafficTally", page_icon=str(D.STATIC / "logo_128.png"), layout="wide")
st.logo(str(D.STATIC / "logo.png"), size="large")


def pct(v) -> str:
    return "-" if pd.isna(v) else f"{v:.0f}%"


h1, h2 = st.columns([1, 9], vertical_alignment="center")
h1.image(str(D.STATIC / "logo.png"), width=88)
h2.title("TrafficTally")
st.caption("Counting vehicles by type from traffic video. YOLO26s → ByteTrack → virtual counting lines, "
           "evaluated on video alone, no IoT hardware. Deep Learning course, BINUS.")

tab_over, tab_demo, tab_cmp, tab_model, tab_up = st.tabs(
    ["Ringkasan", "Demo hasil", "Baseline vs v2", "Model", "Coba video sendiri"])

# ---------------------------------------------------------------- Ringkasan
with tab_over:
    ok_b, tot = D.pass_counts("baseline")
    ok_v, _ = D.pass_counts("v2")
    t10b, t10v = D.class_table("V10", "baseline"), D.class_table("V10", "v2")
    c1, c2, c3 = st.columns(3)
    if not t10v.empty:
        tr = t10v[t10v["kelas"] == "truck"].iloc[0]
        trb = t10b[t10b["kelas"] == "truck"].iloc[0]
        c1.metric("Truk terhitung di V10 (model v2)", f"{int(tr['sistem'])} dari {int(tr['manual'])}",
                  f"baseline {int(trb['sistem'])} dari {int(trb['manual'])}", delta_color="off")
    c2.metric("Cek kelas lolos (V03 + V10)", f"{ok_v} dari {tot}", f"baseline {ok_b} dari {tot}", delta_color="off")
    c3.metric("Kelas kendaraan", "4", "motor, mobil, bus, truk", delta_color="off")

    left, right = st.columns(2)
    with left:
        st.subheader("Masalah dan pertanyaan")
        st.markdown(
            "- Hitung manual tidak skalabel, dan data umum seperti UA-DETRAC tidak punya kelas motor.\n"
            "- **Apakah video saja cukup untuk menghitung kendaraan per jenis dan per arah?**")
        st.subheader("Jawaban singkat")
        st.markdown(
            "- Ya, dengan detektor + tracker + garis virtual.\n"
            "- Hasil terbaik: truk terhitung tepat di V10 setelah label diperbaiki (model v2).\n"
            "- Error terbesar yang tersisa datang dari **sudut kamera** (kendaraan terpotong di tepi frame), bukan model.")
    with right:
        st.subheader("Alur sistem")
        st.markdown(
            "1. **Detect:** YOLO26s, 1280 px, conf 0.2, NMS IoU 0.5 (class-agnostic)\n"
            "2. **Track:** ByteTrack, satu ID per kendaraan\n"
            "3. **Count:** titik tengah-bawah kotak menyeberang garis, deadband 3 px, minimal 3 deteksi\n"
            "4. **Kelas akhir:** voting berbobot confidence sepanjang track\n"
            "5. **Evaluasi:** dibandingkan dengan hitung manual (lolos jika dalam 15%, atau 3 kendaraan bila manual < 20)")
    st.info("Hasil model v2 pada video test adalah ronde kedua pada video yang sama setelah diagnosis ronde pertama, "
            "jadi bukan uji independen.")

# ---------------------------------------------------------------- Demo hasil
with tab_demo:
    vids = D.available_videos()
    c1, c2 = st.columns([1, 1])
    video = c1.selectbox("Video", vids, format_func=lambda v: f"{v}: {D.VIDEO_INFO[v]}")
    models = D.available_models(video)
    model = c2.radio("Model", models, format_func=D.MODEL_LABEL.get, horizontal=True) if len(models) > 1 else models[0]
    meta = D.load_meta(video, model)

    vcol, tcol = st.columns([3, 2], gap="large")
    with vcol:
        clip = get_asset(f"demo_{video}_{model}.mp4")
        if clip:
            st.video(clip)
        else:
            st.warning(f"Video demo `demo_{video}_{model}.mp4` belum diunggah. "
                       "Lihat DEPLOY.md bagian 'Video demo'. Tabel dan grafik di sebelah tetap tampil.")
        if meta:
            win = f"{meta.get('start_sec', 0):.0f}–{meta.get('end_sec') or 'akhir'} detik"
            st.caption(f"Tabel memakai jendela evaluasi {win}. Video menampilkan sebagian awal jendela itu. "
                       f"Pengaturan: conf {meta.get('conf')}, IoU {meta.get('iou')}, imgsz {meta.get('imgsz')}, "
                       f"deadband {meta.get('deadband')} px, min_hits {meta.get('min_hits')}.")
    with tcol:
        t = D.class_table(video, model)
        show = pd.DataFrame({
            "Kelas": t["kelas"], "Manual": t["manual"].astype(int), "Sistem": t["sistem"].astype(int),
            "Selisih": t["selisih"].astype(int), "Error": t["persen"].map(pct),
            "Hasil": t["lolos"].map({True: "✅ lolos", False: "❌ tidak"})})
        st.dataframe(show, hide_index=True, width="stretch")
        st.bar_chart(t.set_index("kelas")[["manual", "sistem"]], color=["#7C8CA6", "#FFB020"])
        if video == "V03":
            st.caption("Bus manual = 0, jadi tidak bisa dinilai persen. Lihat tab 'Baseline vs v2' untuk alasan "
                       "mobil kurang di V03.")

    with st.expander("Per garis dan arah"):
        df = D.load_comparison(video, model)
        det = df[df["garis"] != "SEMUA"]
        garis = st.multiselect("Garis", sorted(det["garis"].unique()), default=sorted(det["garis"].unique()))
        view = det[det["garis"].isin(garis)][["garis", "arah", "kelas", "manual", "sistem", "selisih", "persen", "hasil"]]
        st.dataframe(view, hide_index=True, width="stretch")

    ev = D.load_events(video, model)
    if not ev.empty:
        with st.expander("Hitungan kumulatif sepanjang video"):
            ev = ev.sort_values("detik")
            t0 = meta.get("start_sec", 0) if meta else 0
            ev["menit"] = (ev["detik"] - t0) / 60
            piv = (ev.assign(n=1).pivot_table(index="menit", columns="kelas", values="n", aggfunc="sum")
                   .fillna(0).cumsum())
            st.line_chart(piv)

# ---------------------------------------------------------------- Baseline vs v2
with tab_cmp:
    st.subheader("Video test: hitungan sistem vs hitung manual")
    ct = D.compare_table()
    if ct.empty:
        st.warning("Data perbandingan tidak ditemukan di data/hasil_evaluasi.")
    else:
        view = ct.copy()
        view["lolos baseline"] = view["lolos baseline"].map({True: "✅", False: "❌"})
        view["lolos v2"] = view["lolos v2"].map({True: "✅", False: "❌"})
        st.dataframe(view, hide_index=True, width="stretch")
        st.caption("Lolos = dalam 15%, atau dalam 3 kendaraan bila manual < 20. Bus bernilai 0 di kedua hitungan manual, "
                   "jadi tidak bisa dinilai. Model v2 lebih dekat di 4 dari 8 sel, sama di 2, baseline di 2.")
    st.subheader("Satu titik buta untuk kedua model")
    vsel = st.selectbox("Video", ["V03", "V10"], key="cmp_video")
    pl = D.per_line_totals(vsel)
    if not pl.empty:
        st.bar_chart(pl, color=["#7C8CA6", "#36C6F0", "#FFB020"][: pl.shape[1]])
        if vsel == "V03":
            st.markdown("Di V03, garis **arah_kanan** menghitung 85 dari 158 kendaraan untuk **kedua** model. "
                        "Angka identik dari dua model berbeda menunjuk ke geometri kamera: sebagian kendaraan "
                        "terpotong tepi frame sebelum sempat melewati garis.")

# ---------------------------------------------------------------- Model
with tab_model:
    st.subheader("Metrik deteksi di data validasi: baseline vs v2")
    val = D.load_val_metrics()
    if not val.empty:
        st.dataframe(val, hide_index=True, width="stretch")
        pr = val.set_index("kelas")[["v1_precision", "v2_precision"]]
        st.bar_chart(pr.rename(columns={"v1_precision": "Baseline", "v2_precision": "Model v2"}),
                     color=["#7C8CA6", "#FFB020"])
        st.caption("Keduanya dinilai dengan label validasi v2, jadi adil. mAP50 keseluruhan hampir sama "
                   "(0.739 vs 0.731). Presisi truk naik, presisi mobil turun. Bus hanya 25 kotak di validasi.")
    c1, c2 = st.columns(2)
    cm = D.STATIC / "confusion_matrix.png"
    cu = D.STATIC / "training_curves.png"
    if cm.exists():
        c1.image(str(cm), caption="Confusion matrix ternormalisasi (kolom = kelas asli)")
    if cu.exists():
        c2.image(str(cu), caption="Kurva training model v2")
    tr = D.load_train_curve()
    if not tr.empty:
        st.subheader("mAP50 validasi per epoch (model v2)")
        st.line_chart(tr.set_index("epoch")[["metrics/mAP50(B)"]])
        st.caption("Metrik validasi naik-turun antar epoch lebih besar daripada selisih antara kedua model.")

# ---------------------------------------------------------------- Upload
def _sample_lines(kind: str) -> list[dict]:
    """Isi awal tabel garis. Garis contoh dikonversi dari piksel (data/lines/*.json) ke persen."""
    import json
    vid = {"Garis contoh V10 (3 kaki)": "V10", "Garis contoh V03": "V03"}.get(kind)
    f = D.ROOT / "data" / "lines" / f"{vid}.json" if vid else None
    if f is not None and f.exists():
        j = json.loads(f.read_text(encoding="utf-8"))
        W, H = j["width"], j["height"]
        return [{"name": l["name"], "x1": round(l["p1"][0] / W * 100), "y1": round(l["p1"][1] / H * 100),
                 "x2": round(l["p2"][0] / W * 100), "y2": round(l["p2"][1] / H * 100)} for l in j["lines"]]
    return [{"name": "garis_1", "x1": 5, "y1": 55, "x2": 95, "y2": 55}]



with tab_up:
    if not upload_enabled():
        st.info("Mode unggah dimatikan di server ini. Gunakan tab 'Demo hasil'.")
    else:
        st.markdown("Unggah klip **pendek** dari kamera diam. Prosesnya berjalan di CPU dan lambat "
                    "(sekitar satu frame per detik pada 1280 px), jadi klip dibatasi.")
        model_opts = {k: f for k, f in {"Model v2": "best_v2.pt", "Baseline": "best.pt"}.items() if get_asset(f)}
        if not model_opts:
            st.warning("File model belum tersedia (`best_v2.pt`). Lihat DEPLOY.md bagian 'Model'.")
        else:
            up = st.file_uploader("Video (mp4, mov, avi)", type=["mp4", "mov", "avi", "mkv"])
            c1, c2, c3, c4 = st.columns(4)
            mname = c1.selectbox("Model", list(model_opts))
            seconds = c2.slider("Durasi diproses (detik)", 3, 15, 8)
            imgsz = c3.selectbox("Ukuran input", [1280, 960, 640], help="1280 sesuai pelatihan. Lebih kecil = lebih cepat, kurang akurat.")
            stride = c4.selectbox("Proses tiap N frame", [1, 2, 3], help="2 atau 3 lebih cepat tapi bisa melewatkan kendaraan.")
            st.markdown("**Garis hitung.** Tiap baris = satu garis. Koordinat dalam persen lebar/tinggi frame "
                        "(x: 0 kiri sampai 100 kanan, y: 0 atas sampai 100 bawah). Tambah baris dengan klik di baris kosong "
                        "paling bawah tabel. Panah di pratinjau menunjuk sisi **arah_1**. Tukar titik awal dan akhir kalau mau membalik arah.")
            sample = st.selectbox("Mulai dari", ["Satu garis horizontal", "Garis contoh V10 (3 kaki)", "Garis contoh V03"])
            if st.session_state.get("_line_sample") != sample:
                st.session_state["_line_sample"] = sample
                st.session_state["_line_rows"] = _sample_lines(sample)
                st.session_state.pop("line_editor", None)
            rows = st.data_editor(
                pd.DataFrame(st.session_state["_line_rows"]), num_rows="dynamic", key="line_editor", width="stretch",
                column_config={"name": st.column_config.TextColumn("Nama garis"),
                               **{k: st.column_config.NumberColumn(lbl, min_value=0.0, max_value=100.0, step=1.0)
                                  for k, lbl in (("x1", "x awal %"), ("y1", "y awal %"), ("x2", "x akhir %"), ("y2", "y akhir %"))}})
            if up is not None:
                import tempfile
                tmp = Path(tempfile.mkdtemp()) / up.name
                tmp.write_bytes(up.getbuffer())
                import cv2
                from lib import upload_run as U
                cap = cv2.VideoCapture(str(tmp))
                ok, first = cap.read()
                cap.release()
                lines, errs = ([], ["Video tidak bisa dibaca"]) if not ok else U.lines_from_table(
                    rows.to_dict("records"), first.shape[1], first.shape[0])
                for e in errs:
                    st.warning(e)
                if ok:
                    f = first.copy()
                    U.draw_lines(f, lines)
                    st.image(f[:, :, ::-1], caption="Pratinjau garis (panah = sisi arah_1)", width=720)
                if st.button("Proses", type="primary", disabled=not lines or bool(errs)):

                    @st.cache_resource(show_spinner="Memuat model…")
                    def _model(path):
                        return U.load_model(path)

                    bar = st.progress(0.0, text="Memproses…")
                    try:
                        res = U.run(_model(get_asset(model_opts[mname])), str(tmp), lines, seconds, imgsz, stride,
                                    progress=lambda p: bar.progress(p, text=f"Memproses… {p * 100:.0f}%"))
                        bar.empty()
                        st.video(res["video"])
                        st.dataframe(pd.DataFrame(res["table"]), hide_index=True, width="stretch")
                        st.caption(f"{res['frames']} frame diproses dari klip pendek, jadi angkanya bukan evaluasi. "
                                   "Evaluasi resmi ada di tab Demo hasil.")
                    except Exception as e:  # noqa: BLE001
                        bar.empty()
                        st.error(f"Gagal memproses: {e}")
