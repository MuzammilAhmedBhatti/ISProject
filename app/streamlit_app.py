"""StegoSentinel GUI.

Run:  streamlit run app/streamlit_app.py

Tabs
----
* Hide    - pick a cover + a file/message + passphrase + method -> download stego PNG
* Reveal  - upload a stego image + passphrase -> download the recovered file
* Scan    - upload one or more images -> verdict, scores, explanation, payload map
"""

import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stegosentinel.imageio import load_carrier  # noqa: E402
from stegosentinel.stegokit import (CapacityError, ExtractionError, capacity_bytes,  # noqa: E402
                                    hide_in_carrier, reveal_from_carrier)
from stegosentinel.stegoscan.scanner import StegoScanner  # noqa: E402

st.set_page_config(page_title="StegoSentinel", layout="wide")
st.title("StegoSentinel")
st.caption("StegoKit: AES-256-GCM encrypted LSB steganography  |  StegoScan: statistical + ML steganalysis")

METHOD_HELP = {
    "lsbm": "LSB matching (+-1) at key-seeded random positions - most stealthy",
    "random": "LSB replacement at key-seeded random positions",
    "seq": "Sequential LSB replacement from the top-left - least stealthy",
}


@st.cache_resource
def get_scanner(use_cnn: bool):
    return StegoScanner(use_cnn=use_cnn)


def _carrier(upload):
    """Decode an uploaded image in memory (no temp files)."""
    return load_carrier(io.BytesIO(upload.getvalue()))


tab_hide, tab_reveal, tab_scan = st.tabs(["Hide", "Reveal", "Scan"])

with tab_hide:
    c1, c2 = st.columns(2)
    with c1:
        cover_up = st.file_uploader("Cover image", type=["png", "bmp", "tif", "tiff", "jpg", "jpeg", "pgm"],
                                    key="cover")
        method = st.radio("Embedding method", list(METHOD_HELP), format_func=lambda m: f"{m} - {METHOD_HELP[m]}")
        mode = st.radio("Payload", ["Text message", "File"], horizontal=True)
        payload, name = None, ""
        if mode == "Text message":
            txt = st.text_area("Message")
            if txt:
                payload, name = txt.encode(), "message.txt"
        else:
            f = st.file_uploader("File to hide", key="payload")
            if f:
                payload, name = f.getvalue(), f.name
        pw = st.text_input("Passphrase", type="password", key="pw_hide")
        # Always visible: Streamlit only commits a text field on Enter/blur, so a button that
        # appears only after the passphrase is committed looks missing to the user.
        if st.button("Hide", type="primary", key="btn_hide"):
            st.session_state.pop("hide_result", None)
            missing = [n for n, v in (("a cover image", cover_up), ("a message or file", payload),
                                      ("a passphrase", pw)) if not v]
            if missing:
                st.warning("Please provide " + ", ".join(missing) + ".")
            else:
                carrier = _carrier(cover_up)
                try:
                    stego, n_bits = hide_in_carrier(carrier, payload, pw, method, name)
                except CapacityError as e:
                    st.error(str(e))
                else:
                    buf = io.BytesIO()
                    stego.to_image().save(buf, "PNG")
                    diff = np.abs(stego.pixels.astype(int) - carrier.pixels.astype(int))
                    st.session_state["hide_result"] = {
                        "png": buf.getvalue(), "name": Path(cover_up.name).stem + "_stego.png",
                        "msg": f"Embedded {n_bits:,} bits ({n_bits / carrier.n_samples:.3f} bits/sample) "
                               f"with '{method}'. {(diff > 0).mean():.1%} of samples changed, "
                               f"max change {diff.max()}.",
                        "diff": (diff.reshape(diff.shape[:2] + (-1,)).max(-1) * 255).astype(np.uint8)}
    with c2:
        if cover_up:
            carrier = _carrier(cover_up)
            st.image(carrier.to_image(), caption=f"{carrier.pixels.shape} - capacity "
                                                 f"~{capacity_bytes(carrier, name):,} bytes")
        res = st.session_state.get("hide_result")
        if res:   # kept in session_state so it survives the rerun a download click causes
            st.success(res["msg"])
            st.image(res["png"], caption="Stego image (looks identical)")
            st.image(res["diff"], caption="Changed samples (white) - amplified x255")
            st.download_button("Download stego PNG", res["png"], file_name=res["name"], mime="image/png")

with tab_reveal:
    up = st.file_uploader("Stego image", type=["png", "bmp", "tif", "tiff", "pgm"], key="stego")
    pw2 = st.text_input("Passphrase", type="password", key="pw_reveal")
    if st.button("Reveal", type="primary", key="btn_reveal"):
        st.session_state.pop("reveal_result", None)
        if not (up and pw2):
            st.warning("Please provide a stego image and the passphrase.")
        else:
            try:
                st.session_state["reveal_result"] = reveal_from_carrier(_carrier(up), pw2)
            except ExtractionError as e:
                st.error(f"Extraction failed - {e}")
    res = st.session_state.get("reveal_result")
    if res:
        st.success(f"Integrity verified (AES-GCM). Method: {res.method}. "
                   f"Recovered '{res.filename}' ({len(res.data):,} bytes).")
        try:
            st.code(res.data.decode("utf-8")[:5000])
        except UnicodeDecodeError:
            st.caption("Binary file - use the download button.")
        st.download_button("Download recovered file", res.data,
                           file_name=Path(res.filename).name or "payload.bin")

with tab_scan:
    use_cnn = st.checkbox("Also run CNN detector (slower, needs PyTorch)")
    ups = st.file_uploader("Images to scan", accept_multiple_files=True, key="scan",
                           type=["png", "bmp", "tif", "tiff", "pgm", "jpg", "jpeg"])
    scanner = get_scanner(use_cnn)
    if scanner.detector is None:
        st.warning("No trained ML model found (models/lgbm_detector.joblib) - classical tests only.")
    tmpdir = Path(st.session_state.setdefault("scan_tmp", tempfile.mkdtemp(prefix="stegoscan_")))
    for up in ups or []:
        path = tmpdir / Path(up.name).name
        path.write_bytes(up.getvalue())
        try:
            r = scanner.scan_image(path)
        except Exception as e:  # corrupt upload: report, keep going
            st.error(f"{up.name}: could not be scanned ({type(e).__name__}: {e})")
            continue
        color = {"STEGO": "red", "SUSPICIOUS": "orange", "CLEAN": "green"}[r.verdict]
        st.subheader(f":{color}[{r.verdict}]  {up.name}  - score {r.score:.3f}")
        if not r.in_domain:
            st.info("Colour image: the ML model was trained on grayscale photos and is unreliable "
                    "here, so this verdict comes from RS analysis only (detects LSB replacement, "
                    "not LSB matching).")
        c1, c2, c3 = st.columns([1, 1, 1.3])
        c1.image(Image.open(path), caption=f"{r.width}x{r.height}x{r.channels}")
        # 64x64 blocks: smaller blocks make RS too noisy. Scale 0..1 = fraction of LSBs used.
        heat = scanner.suspicion_map(path, block=64)
        # Heat colours (navy -> red -> yellow): white blocks would vanish into the page.
        v = np.clip(heat, 0, 1)
        stops = np.array([0.0, 0.5, 1.0])
        rgb = np.stack([np.interp(v, stops, [20, 200, 250]), np.interp(v, stops, [33, 50, 220]),
                        np.interp(v, stops, [61, 60, 80])], -1).astype(np.uint8)
        heat_img = Image.fromarray(rgb)
        scale = max(1, 256 // max(heat.shape))
        heat_img = heat_img.resize((heat.shape[1] * scale, heat.shape[0] * scale), Image.NEAREST)
        c2.image(heat_img, caption="RS rate per 64x64 block (navy = clean, yellow = every LSB replaced). "
                                   "Shows LSB replacement only, not LSB matching.")
        with c3:
            st.metric("ML p(stego)" + ("" if r.in_domain else " (not used)"),
                      "-" if r.ml_probability is None else f"{r.ml_probability:.3f}")
            st.write(f"Chi-square p: **{r.chi_square_p:.3f}** | sequential length est.: "
                     f"**{r.seq_length_estimate:.0%}** | RS rate: **{r.rs_rate:.3f}**")
            if r.estimated_rate is not None:
                st.write(f"Estimated embedding rate: **{r.estimated_rate:.3f} bits/sample**"
                         + (f" (~{r.estimated_payload_bytes:,} bytes)" if r.estimated_payload_bytes else ""))
            if r.cnn_probability is not None:
                st.write(f"CNN p(stego): **{r.cnn_probability:.3f}**")
            for why in r.reasons:
                st.write(f"- {why}")
            if r.explanation and r.in_domain:
                st.caption("Top evidence (TreeSHAP contribution towards 'stego')")
                st.table([{"evidence": e["description"], "contribution": e["contribution"]}
                          for e in r.explanation])
        st.divider()
