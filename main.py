from fastapi import FastAPI, UploadFile, File, Form
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import GlobalMaxPool2D
from tensorflow.keras.preprocessing import image
import tensorflow
from annoy import AnnoyIndex
import pickle
import shutil
import pandas as pd
import os
from fastapi.staticfiles import StaticFiles

app = FastAPI()
app.mount("/images", StaticFiles(directory="images"), name="images")

# 1. Global Load: ML Models & Vectors
model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False
model = tensorflow.keras.Sequential([model, GlobalMaxPool2D()])

t = AnnoyIndex(2048, 'euclidean')
t.load('fashion.ann')
filenames = pickle.load(open('filenames.pkl', 'rb'))

# 2. Global Load: CSV Metadata
styles_df = pd.read_csv('styles.csv', on_bad_lines='skip')
styles_df['id'] = styles_df['id'].astype(str)  # Ensure IDs are strings for matching


def get_item_metadata(filename):
    """Extracts ID from filename (e.g., 'images/15970.jpg' -> '15970') and fetches data."""
    item_id = os.path.basename(filename).split('.')[0]
    item_data = styles_df[styles_df['id'] == item_id]

    if not item_data.empty:
        return item_data.iloc[0].to_dict()
    return None


@app.post("/predict")
async def predict(
        file: UploadFile = File(...),
        gender: str = Form("Any"),
        category: str = Form("Any"),
        subCategory: str = Form("Any")
):
    # Save temp file
    temp_filename = f"temp_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract Features
    img = image.load_img(temp_filename, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    features = model.predict(x).flatten()
    features = features / np.linalg.norm(features)

    # Recommend (Oversample)
    indices = t.get_nns_by_vector(features.tolist(), 5000)

    filtered_results = []

    # Filter the results based on CSV logic
    for idx in indices:
        filename = filenames[idx]
        metadata = get_item_metadata(filename)

        if metadata:
            # Apply Gender Filter
            if gender != "Any" and metadata.get('gender') != gender:
                continue
            # Apply Master Category Filter
            if category != "Any" and metadata.get('masterCategory') != category:
                continue
            # Apply Sub Category Filter
            if subCategory != "Any" and metadata.get('subCategory') != subCategory:
                continue

            # Append valid items
            filtered_results.append({
                "path": filename,
                "name": metadata.get('productDisplayName', 'Unknown Product'),
                "color": metadata.get('baseColour', 'Unknown Color'),
                "subCategory": metadata.get('subCategory', 'Unknown')
            })

        # Stop once we have 5 perfect matches
        if len(filtered_results) == 5:
            break

    # --- THE FIX: These are now properly un-indented, outside the FOR loop ---

    # Fallback
    fallback_triggered = False
    if not filtered_results:
        fallback_triggered = True  # We tripped the alarm!
        for idx in indices[:5]:
            metadata = get_item_metadata(filenames[idx]) or {}
            filtered_results.append({
                "path": filenames[idx],
                "name": metadata.get('productDisplayName', 'Unknown Product'),
                "color": metadata.get('baseColour', 'Unknown Color'),
                "subCategory": metadata.get('subCategory', 'Unknown')
            })

    # Clean up temp file safely
    if os.path.exists(temp_filename):
        os.remove(temp_filename)

    # Send the flag back to Streamlit
    return {"results": filtered_results, "fallback": fallback_triggered}