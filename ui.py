import streamlit as st
import requests
from PIL import Image

st.title('Smart Fashion Recommender System')

# 1. Sidebar Filters
st.sidebar.header("Search Filters")
gender_filter = st.sidebar.selectbox("Gender", ["Any", "Men", "Women", "Boys", "Girls", "Unisex"])
category_filter = st.sidebar.selectbox("Master Category", ["Any", "Apparel", "Accessories", "Footwear"])

# --- THE NEW DYNAMIC MAPPING LOGIC ---
# Define which subcategories belong to which master categories
category_mapping = {
    "Any": ["Any", "Topwear", "Bottomwear", "Watches", "Shoes", "Bags", "Innerwear", "Flip Flops", "Sandal", "Belts", "Socks"],
    "Apparel": ["Any", "Topwear", "Bottomwear", "Innerwear"],
    "Accessories": ["Any", "Watches", "Bags", "Belts", "Socks", "Shoe Accessories"],
    "Footwear": ["Any", "Shoes", "Flip Flops", "Sandal"]
}

# The options list dynamically changes based on the 'category_filter' variable above it!
subcategory_filter = st.sidebar.selectbox("Sub Category", category_mapping[category_filter])
# -------------------------------------

uploaded_file = st.file_uploader("Choose a file")

if uploaded_file is not None:
    st.image(uploaded_file)

    if st.button("Recommend"):
        # Package file and form data
        files = {"file": uploaded_file.getvalue()}

        data = {
            "gender": gender_filter,
            "category": category_filter,
            "subCategory": subcategory_filter
        }

        # Send request to FastAPI backend
        response = requests.post("http://backend:8000/predict", files=files, data=data)

        if response.status_code == 200:
            data = response.json()
            results = data.get("results", [])
            fallback = data.get("fallback", False)

            st.header("Recommended Items")

            # Show a warning if the filters were ignored!
            if fallback:
                st.warning("⚠️ No items matched your exact filters. Showing closest visual matches instead.")

            cols = st.columns(5)
            for i, item in enumerate(results):
                if i < 5:
                    with cols[i]:
                        st.image(f"http://localhost:8000/{item['path']}", width=150)
                        st.caption(item["name"])
                        # Displaying the subCategory and color
                        st.write(f"**Type:** {item['subCategory']}")
                        st.write(f"**Color:** {item['color']}")
        else:
            st.error(f"Backend error occurred: {response.status_code}")