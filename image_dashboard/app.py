"""Upload a picture and compare what ViT and ResNet-50 see in it.

streamlit run image_dashboard/app.py
"""

import time

import pandas as pd
import streamlit as st
from PIL import Image

MODELS = {"ViT": "google/vit-base-patch16-224", "ResNet-50": "microsoft/resnet-50"}

st.set_page_config(page_title="Image classifier", layout="wide")


@st.cache_resource(show_spinner="Loading the model ...")
def load(name):
    # Imported here because it takes many seconds, and the page should open at once
    from transformers import pipeline
    return pipeline("image-classification", model=MODELS[name])


def classify(name, image, count):
    start = time.perf_counter()
    result = load(name)(image, top_k=count)
    # ImageNet labels look like "tabby, tabby cat": the first name is enough
    table = pd.DataFrame({"label": [r["label"].split(",")[0] for r in result], "score": [r["score"] for r in result]})
    return table, time.perf_counter() - start


st.title("Image classifier")
history = st.session_state.setdefault("history", {})
with st.sidebar:
    names = st.multiselect("Models", list(MODELS), default=list(MODELS))
    count = st.slider("Number of guesses", 1, 10, 5)
    if st.button("Clear history"):
        history.clear()

tab_image, tab_history, tab_numbers = st.tabs(["Classify", "History", "Numbers"])

with tab_image:
    upload = st.file_uploader("Picture", type=["png", "jpg", "jpeg", "webp"])
    if upload and names:
        image = Image.open(upload).convert("RGB")
        for column, name in zip(st.columns(len(names) + 1), [None] + names):
            with column:
                if name is None:
                    st.image(image)
                    continue
                table, seconds = classify(name, image, count)
                st.subheader(name)
                st.metric(table["label"][0], "{0:.1%}".format(table["score"][0]))
                st.bar_chart(table, x="label", y="score", horizontal=True)
                # Streamlit runs this script again after every click, so store each result only once
                history[(upload.file_id, name)] = {"file": upload.name, "model": name, "label": table["label"][0],
                                                   "score": table["score"][0], "seconds": round(seconds, 2)}

frame = pd.DataFrame(history.values())
with tab_history:
    if frame.empty:
        st.info("Nothing here yet.")
    else:
        st.dataframe(frame, hide_index=True)
        st.download_button("Download as CSV", frame.to_csv(index=False), "history.csv", "text/csv")

with tab_numbers:
    if frame.empty:
        st.info("Nothing here yet.")
    else:
        st.dataframe(frame.groupby("model")[["score", "seconds"]].mean().round(3))
        if frame["model"].nunique() == 2:
            pairs = frame.groupby("file")["label"].agg(["nunique", "size"])
            pairs = pairs[pairs["size"] == 2]
            if len(pairs):
                st.metric("Both models agree", "{0:.0%}".format((pairs["nunique"] == 1).mean()))
