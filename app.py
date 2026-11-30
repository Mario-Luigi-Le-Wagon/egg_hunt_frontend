import streamlit as st
import requests
import base64

st.set_page_config(
    page_title="Egg Hunt",
    layout="wide"
)

url = 'http://127.0.0.1:8080'
st.title("Egg Hunt")
st.subheader("Parasitic Egg Classification")
st.write("Upload a microscopic image to identify potential parasite egg species.")
uploaded_file = st.file_uploader(
    "Upload a microscopic image",
    type=["jpg","jpeg","png"]
)
if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        ### Display the image user uploaded
        st.image(uploaded_file, caption="Uploaded image", width=200)

    with col2:
        with st.spinner("Wait for it..."):
            ### Get bytes from the file buffer
            img_bytes = uploaded_file.getvalue()

            ### Make request to  API (stream=True to stream response as bytes)
            res = requests.post(url + "/predict", files={'img': img_bytes})

            if res.status_code == 200:
                ### Display the image returned by the API
                result = res.json()

                st.subheader("Top 3 Predictions")

                for i, result in enumerate(result, start=1):
                    st.subheader(f"Egg {i}")
                    image_bytes = base64.b64decode(result["image"])
                    st.image(image_bytes, caption="Processed Egg", width=200)

                for p in result["predictions"]:
                    species = p["species"]
                    confidence = p["confidence"]


                    st.write(f"**{species}**  {confidence:.4%}")
                    st.progress(confidence)
                st.divider()


            else:
                st.markdown("**Oops**, something went wrong 😓 Please try again.")
                print(res.status_code, res.content)
