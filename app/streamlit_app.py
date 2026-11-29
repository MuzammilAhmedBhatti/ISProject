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


def _carrier_from_upload(upload):
    with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as f:
        f.write(upload.getvalue())
    return load_carrier(f.name), f.name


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
    with c2:
        if cover_up:
            carrier, _ = _carrier_from_upload(cover_up)
            cap = capacity_bytes(carrier, name)
            st.image(carrier.to_image(), caption=f"{carrier.pixels.shape} - capacity ~{cap:,} bytes")
            if payload is not None and pw and st.button("Hide", type="primary"):
                try:
                    stego, n_bits = hide_in_carrier(carrier, payload, pw, method, name)
                except CapacityError as e:
                    st.error(str(e))
                else:
                    buf = io.BytesIO()
                    stego.to_image().save(buf, "PNG")
                    diff = np.abs(stego.pixels.astype(int) - carrier.pixels.astype(int))
                    st.success(f"Embedded {n_bits:,} bits ({n_bits / carrier.n_samples:.3f} bits/sample). "
                               f"{(diff > 0).mean():.1%} of samples changed, max change {diff.max()}.")
                    st.image(stego.to_image(), caption="Stego image (looks identical)")
                    st.image((diff.reshape(diff.shape[:2] + (-1,)).max(-1) * 255).astype(np.uint8),
                             caption="Changed samples (white) - amplified x255")
                    st.download_button("Download stego PNG", buf.getvalue(),
                                       file_name=Path(cover_up.name).stem + "_stego.png", mime="image/png")

with tab_reveal:
    up = st.file_uploader("Stego image", type=["png", "bmp", "tif", "tiff", "pgm"], key="stego")
    pw2 = st.text_input("Passphrase", type="password", key="pw_reveal")
    if up and pw2 and st.button("Reveal", type="primary"):
        carrier, _ = _carrier_from_upload(up)
        try:
            res = reveal_from_carrier(carrier, pw2)
        except ExtractionError as e:
            st.error(f"Extraction failed - {e}")
        else:
            st.success(f"Integrity verified (AES-GCM). Method: {res.method}. "
                       f"Recovered '{res.filename}' ({len(res.data):,} bytes).")
            try:
                st.code(res.data.decode("utf-8")[:5000])
            except UnicodeDecodeError:
                pass
            st.download_button("Download recovered file", res.data, file_name=Path(res.filename).name or "payload.bin")

with tab_scan:
    use_cnn = st.checkbox("Also run CNN detector (slower, needs PyTorch)")
    ups = st.file_uploader("Images to scan", accept_multiple_files=True, key="scan",
                           type=["png", "bmp", "tif", "tiff", "pgm", "jpg", "jpeg"])
    scanner = get_scanner(use_cnn)
    if scanner.detector is None:
        st.warning("No trained ML model found (models/lgbm_detector.joblib) - classical tests only.")
    for up in ups or []:
        _, path = _carrier_from_upload(up)
        r = scanner.scan_image(path)
        color = {"STEGO": "red", "SUSPICIOUS": "orange", "CLEAN": "green"}[r.verdict]
        st.subheader(f":{color}[{r.verdict}]  {up.name}  - score {r.score:.3f}")
        c1, c2, c3 = st.columns([1, 1, 1.3])
        c1.image(Image.open(path), caption=f"{r.width}x{r.height}x{r.channels}")
        heat = scanner.suspicion_map(path, block=32)
        c2.image((np.clip(heat / 0.5, 0, 1) * 255).astype(np.uint8), clamp=True,
                 caption="Block RS map (bright = LSB replacement)", use_container_width=True)
        with c3:
            st.metric("ML p(stego)", "-" if r.ml_probability is None else f"{r.ml_probability:.3f}")
            st.write(f"Chi-square p: **{r.chi_square_p:.3f}** | sequential length est.: "
                     f"**{r.seq_length_estimate:.0%}** | RS rate: **{r.rs_rate:.3f}**")
            if r.estimated_rate is not None:
                st.write(f"Estimated embedding rate: **{r.estimated_rate:.3f} bits/sample**"
                         + (f" (~{r.estimated_payload_bytes:,} bytes)" if r.estimated_payload_bytes else ""))
            if r.cnn_probability is not None:
                st.write(f"CNN p(stego): **{r.cnn_probability:.3f}**")
            for why in r.reasons:
                st.write(f"- {why}")
            if r.explanation:
                st.caption("Top evidence (TreeSHAP contribution towards 'stego')")
                st.table([{"evidence": e["description"], "contribution": e["contribution"]}
                          for e in r.explanation])
        st.divider()
