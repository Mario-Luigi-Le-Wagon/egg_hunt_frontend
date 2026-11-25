import streamlit as st

st.set_page_config(
    page_title="Egg Hunt",
    layout="wide"
)
st.title("Egg Hunt")
st.subheader("Parasitic Egg Classification")
st.write("Upload a microscopic image to identify potential parasite egg species.")
uploaded_file = st.file_uploader(
    "Upload a microscopic image",
    type=["jpg","jpeg","png"]
)
if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded image", width=900)
