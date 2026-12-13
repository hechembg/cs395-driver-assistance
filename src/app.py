"""Optional Streamlit front-end for the demo.

    streamlit run src/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                      # noqa: E402
import streamlit as st                  # noqa: E402
from PIL import Image                   # noqa: E402

from src.common import CFG, CLASSES     # noqa: E402
from src.decision_rules import decide, scene_action  # noqa: E402
from src.demo import COLORS, load_final, predict_crops, to_crop  # noqa: E402

st.set_page_config(page_title="ADAS crop classifier", layout="wide")
st.title("Driver-assistance demo: object → threat → action")
st.caption("Teaching prototype for CS395. NOT a real driving system.")

bundle = st.cache_resource(load_final)()
st.sidebar.write(f"**Model:** {bundle['label']}")
thr = st.sidebar.slider("Low-confidence threshold", 0.0, 1.0, float(CFG["decision"]["confidence_threshold"]), 0.05)
ovr = st.sidebar.slider("HIGH-threat override", 0.0, 1.0, float(CFG["decision"]["high_threat_override"]), 0.05)

up = st.file_uploader("Image (a crop, or a full road image + boxes)", type=["png", "jpg", "jpeg", "ppm"])
boxes = st.text_input("Optional boxes 'x1,y1,x2,y2; x1,y1,x2,y2' (leave empty if the image is a crop)")
if up:
    img = Image.open(up).convert("RGB")
    bxs = [tuple(int(v) for v in b.split(",")) for b in boxes.split(";") if b.strip()] or [None]
    crops = np.stack([to_crop(img, b) for b in bxs])
    probs = predict_crops(bundle, crops)
    decs = [decide(p, thr, ovr) for p in probs]
    cols = st.columns(min(4, len(decs)))
    for i, (c, d, p) in enumerate(zip(crops, decs, probs)):
        with cols[i % len(cols)]:
            st.image(c, width=160)
            st.markdown(f"**{d.predicted}** ({d.confidence:.2f})  \n"
                        f"<span style='color:{COLORS[d.threat]}'>**{d.threat}** – {d.action}</span>  \n"
                        f"_{d.reason}_", unsafe_allow_html=True)
            st.bar_chart({CLASSES[k]: float(p[k]) for k in np.argsort(p)[::-1][:5]})
    s = scene_action(decs)
    st.subheader(f"Scene action: {s.action}  [{s.threat}]")
