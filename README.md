# Multimodal E-Commerce Fashion Recommender

A decoupled, containerized machine learning recommendation engine that combines deep learning visual similarity search with structured metadata filtering.

## 🏗 System Architecture

This project is built using a microservice architecture to separate the frontend client from the heavy machine learning backend:

*   **Backend (FastAPI):** A high-performance REST API serving deep learning inferences and managing the vector database.
*   **Frontend (Streamlit):** A reactive web application that handles dynamic state management and user uploads.
*   **Vector Search (Spotify Annoy):** Replaced traditional brute-force KNN with Approximate Nearest Neighbors (ANN) to enable $O(\log n)$ search times across massive high-dimensional spaces.
*   **Feature Extraction (ResNet50):** Uses a pre-trained Convolutional Neural Network (CNN) to extract 2048-dimensional embeddings from fashion items.
*   **Containerization (Docker):** Fully containerized using `docker-compose` for seamless, environment-agnostic deployment.

## ✨ Key Features

*   **Visual Similarity Search:** Upload any clothing item, and the ResNet50 model will extract its visual DNA to find visually identical items.
*   **Heuristic Post-Filtering (Multimodal):** Merges unstructured image data with structured tabular data (Pandas/CSV). Oversamples the vector space and applies strict metadata filters (Gender, Category, Sub-Category) to eliminate category-mismatch errors.
*   **Dynamic UI State:** Streamlit frontend dynamically updates sub-category dropdowns based on master-category selections.
*   **Graceful Fallbacks:** The API is designed to return the closest visual matches with a warning flag if strict user filters yield zero results.

## 🚀 How to Run Locally

### Prerequisites
*   [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
*   The **Fashion Product Images Dataset** from Kaggle (download `images/` and `styles.csv` and place them in the project root).
*   Run the offline script `app.py` once to generate the `.pkl` and `.ann` embedding files.

### Booting the Microservices
Start the entire system with a single command using Docker Compose:

```bash
docker compose up --build