import faiss
import numpy as np

class MultiModalVectorDB:
    def __init__(self, image_vector_dimension=512, text_vector_dimension=384):
        # Separate indices for image and text embeddings
        self.image_index = faiss.IndexFlatL2(image_vector_dimension)
        self.text_index = faiss.IndexFlatL2(text_vector_dimension)
        
        self.image_paths = []  # To map image embeddings to paths
        self.text_metadata = []  # To map text embeddings to metadata (e.g., document info)

    def add_image(self, image_path, embedding):
        """
        Add an image embedding and its corresponding path to the image index.
        """
        self.image_index.add(embedding)
        self.image_paths.append(image_path)

    def add_text(self, texts, embeddings):
        """Add text embeddings and corresponding texts to the index"""
        embeddings_array = np.array(embeddings).astype('float32')
        if embeddings_array.ndim == 2:
            self.text_index.add(embeddings_array)
            self.text_metadata.extend(texts)  # Append new texts to metadata
        else:
            raise ValueError("Embeddings must be 2D array")

    def search_images(self, query_embedding, k=5):
        """
        Search for similar images based on a query embedding.
        """
        distances, indices = self.image_index.search(np.array(query_embedding), k)
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                'image_path': self.image_paths[idx],
                'distance': distances[0][i]
            })
        return results

    def search_texts(self, query_embedding, k=3):
        query_array = np.array(query_embedding).astype('float32')
        if query_array.ndim == 1:
            query_array = query_array.reshape(1, -1)
        
        distances, indices = self.text_index.search(query_array, k)
        return [{'line': self.text_metadata[idx], 
                'distance': float(distances[0][i])} 
                for i, idx in enumerate(indices[0])]
