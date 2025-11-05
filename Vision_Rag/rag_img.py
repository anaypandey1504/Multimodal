from vector_storage import ImageVectorDB
from vision_embedding import ImageRAG
import os

# Initialize components
image_rag = ImageRAG()
vector_db = ImageVectorDB(vector_dimension=512)

img_folder = "extracted_images"
for image_name in os.listdir(img_folder):
    # Create full path by joining folder path and image name
    full_image_path = os.path.join(img_folder, image_name)
    print(full_image_path)
    # Verify file exists (optional debugging)
    if not os.path.exists(full_image_path):
        print(f"Warning: {full_image_path} does not exist")
        continue
        
    embedding = image_rag.get_image_embedding(full_image_path)
    vector_db.add_image(image_name, embedding)  # Store just filename in db

# Query with either image or text
def search_similar_images(query, is_image=True, k=5):
    if is_image:
        query_embedding = image_rag.get_image_embedding(query)
    else:
        query_embedding = image_rag.get_text_embedding(query)
    
    return vector_db.search(query_embedding, k=k)
print("done")
# Example usage
# Image query
results = search_similar_images("extracted_images/image97_3.jpeg", is_image=True)
print(results)
# Text query
results = search_similar_images("surface", is_image=False)
print(results)
# Add this debug print before searching
print(f"Number of indexed images: {len(vector_db.image_paths)}")