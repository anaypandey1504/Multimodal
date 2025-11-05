import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

class ImageRAG:
    def __init__(self):
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
    def get_image_embedding(self, image_path):
        image = Image.open(image_path)
        inputs = self.processor(images=image, return_tensors="pt")
        image_features = self.model.get_image_features(**inputs)
        # Normalize the embeddings
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        return image_features.detach().numpy()

    def get_text_embedding(self, text):
        inputs = self.processor(text=text, return_tensors="pt", padding=True)
        text_features = self.model.get_text_features(**inputs)
        # Normalize the embeddings
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        return text_features.detach().numpy()