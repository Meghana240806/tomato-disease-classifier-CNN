import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Set up the web page
st.set_page_config(page_title="Tomato Disease Classifier", page_icon="🍅")
st.title("🍅 Tomato Leaf Disease Classifier")
st.write("Upload a picture of a tomato leaf, and the CNN will predict its health!")

# Load the model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('tomato_disease_model.keras')

try:
    model = load_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error("Model not found! Make sure 'tomato_disease_model.keras' is in the same folder.")

# Define the class names
class_names = [
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# Create a file uploader
uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Leaf', use_container_width=True)
    st.write("Analyzing...")

    # Preprocess the image
    img = image.resize((256, 256))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    # Make the prediction
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = np.max(predictions[0]) * 100

    # Show the results
    st.markdown("---")
    st.subheader("Prediction Results:")
    st.write(f"**Disease:** {predicted_class.replace('Tomato___', '').replace('_', ' ')}")
    st.write(f"**Confidence:** {confidence:.2f}%")
