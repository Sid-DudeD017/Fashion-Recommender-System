from annoy import AnnoyIndex
import pickle
import numpy as np

# Load your embeddings
feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
f = feature_list.shape[1] # Length of the vector (2048 for ResNet50)

# Create Annoy index with Euclidean distance
t = AnnoyIndex(f, 'euclidean')

# Add all items to the index
for i, vector in enumerate(feature_list):
    t.add_item(i, vector)

# Build the forest (10 trees is usually a good balance of speed/accuracy)
t.build(10)

# Save the index
t.save('fashion.ann')
print("Index built and saved!")