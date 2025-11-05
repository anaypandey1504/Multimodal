from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import os
import shutil
import textract
import tempfile
import fitz
from sentence_transformers import SentenceTransformer
import hashlib
import base64


# Import the provided classes
from vision_embedding import ImageRAG
from vector_storage import MultiModalVectorDB

# Environment variables
ENDPOINT_URL = os.getenv("ENDPOINT_URL", "https://ai-tejasraj00013030ai146861044571.openai.azure.com/")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME", "gpt-4o-mini")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "6WUsxiwDJObHd2GtBQQqSNLCWdSAQcpvzrz3FCyVJJuSZG1r3ZUeJQQJ99BAACHYHv6XJ3w3AAAAACOG7AO8")

from openai import AzureOpenAI 
# Initialize Azure OpenAI client
client = AzureOpenAI(
    azure_endpoint=ENDPOINT_URL,
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2024-05-01-preview",
)

app = FastAPI()

# Initialize components
image_rag = ImageRAG()
vector_db = MultiModalVectorDB()

TEMP_DIR = "temp"

class TextRequest(BaseModel):
    text: str

def get_image_hash(image_bytes):
    """Calculate hash of image bytes to identify duplicates"""
    return hashlib.md5(image_bytes).hexdigest()

@app.post("/chat_with_image_to_image")
async def chat_with_image_to_image(file: UploadFile = File(...), top_k: int = Form(1)):
    """
    Endpoint to search for similar images based on an uploaded image.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as temp_file:
            temp_file.write(await file.read())
            temp_file_path = temp_file.name

    # Get image embedding and search
    query_embedding = image_rag.get_image_embedding(temp_file_path)
    results = vector_db.search_images(query_embedding, k=top_k)
    print(results)
    enriched_results = []
    for result in results:
        image_path = result['image_path']  # Ensure correct path
        with open(image_path, "rb") as img_file:
            # Encode image to Base64
            base64_image = base64.b64encode(img_file.read()).decode('utf-8')
            enriched_results.append({
                "image": base64_image,
                "distance": float(result['distance'])
            })

    return JSONResponse(content={"results": enriched_results})

@app.post("/chat_with_text_to_image")
async def chat_with_text_to_image(request: TextRequest):
    """
    Endpoint to search for similar images based on a text query.
    """
    query_embedding = image_rag.get_text_embedding(request.text)
    results = vector_db.search_images(query_embedding, k=1)
    print(results)
    enriched_results = []
    for result in results:
        image_path = result['image_path']  # Ensure correct path
        with open(image_path, "rb") as img_file:
            # Encode image to Base64
            base64_image = base64.b64encode(img_file.read()).decode('utf-8')
            enriched_results.append({
                "image": base64_image,
                "distance": float(result['distance'])
            })

    return JSONResponse(content={"results": enriched_results})

@app.post("/chat_with_text_to_text")
async def chat_with_text_to_text(request: TextRequest):
    """
    Endpoint to handle text-to-text interactions. Returns text-based insights.
    """
    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embedding = model.encode([request.text])[0]
        print(embedding)
        relevant_chunks = vector_db.search_texts(embedding,k=3)
        print(relevant_chunks)
        relevant_text = "\n".join([chunk['line'] for chunk in relevant_chunks])

        chat_prompt = f"""
            Context: {relevant_text}
            Question: {request.text}
            Answer:
            """
        print(chat_prompt)
        messages=[{"role": "user", "content": chat_prompt}]
        # Step 5: Generate response using Azure OpenAI GPT
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=300,
            temperature=0.3,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0,
            stop=None,
            stream=False
        )

        # Extract and return the generated answer
        answer = completion.choices[0].message.content
        print(completion.to_json())
        return JSONResponse(content= {
            "query": request.text,
            "answer": answer,
            "relevant_chunks": relevant_chunks
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {e}")

@app.post("/add_knowledge")
async def add_knowledge(file: UploadFile):
    """
    Endpoint to add knowledge by embedding and indexing in vector db.
    """

    try:
        # Step 1: Extract text from the file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as temp_file:
            temp_file.write(await file.read())
            temp_file_path = temp_file.name

        text = textract.process(temp_file_path).decode('utf-8')

        # Step 2: Create chunks from the extracted text
        chunk_size = 500
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        # Step 3: Generate embeddings for the chunks
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings_all = [model.encode(chunk, show_progress_bar=False).tolist() for chunk in chunks]
        vector_db.add_text(chunks, embeddings_all)

        # open the file
        pdf_file = fitz.open(temp_file_path)

        # Dictionary to store image hashes
        seen_images = {}

        # iterate over PDF pages
        for page_index in range(len(pdf_file)):
            # get the page itself
            page = pdf_file.load_page(page_index)
            image_list = page.get_images(full=True)

            # printing number of images found in this page
            if image_list:
                print(f"[+] Found a total of {len(image_list)} images on page {page_index}")
            else:
                print("[!] No images found on page", page_index)

            for image_index, img in enumerate(image_list, start=1):
                # get the XREF of the image
                xref = img[0]

                # extract the image bytes
                base_image = pdf_file.extract_image(xref)
                image_bytes = base_image["image"]

                # Calculate image hash
                image_hash = get_image_hash(image_bytes)

                base_dir = "upload"

                # Only save if we haven't seen this image before
                if image_hash not in seen_images:
                    # get the image extension
                    image_ext = base_image["ext"]

                    # save the image
                    image_name = f"image{page_index+1}_{image_index}.{image_ext}"
                    with open(f"{base_dir}/{image_name}", "wb") as image_file:
                        image_file.write(image_bytes)
                        print(f"[+] Image saved as {image_name}")

                    # Add image embedding to the database
                    embedding = image_rag.get_image_embedding(base_dir+"/"+image_name)
                    vector_db.add_image(base_dir+"/"+image_name, embedding)

                    # Store the filename with this hash
                    seen_images[image_hash] = image_name
                else:
                    print(f"[!] Duplicate image found on page {page_index} (same as {seen_images[image_hash]})")

        pdf_file.close()
        # Clean up the temporary file
        os.remove(temp_file_path)

        return JSONResponse(content={"message": "Knowledge of both image and text added successfully"})

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file and adding data: {e}")


# Load initial images into the vector database
IMG_FOLDER = "extracted_images"
if os.path.exists(IMG_FOLDER):
    for image_name in os.listdir(IMG_FOLDER):
        image_path = os.path.join(IMG_FOLDER, image_name)
        if os.path.isfile(image_path):
            embedding = image_rag.get_image_embedding(image_path)
            vector_db.add_image(image_path, embedding)

print("Server is ready and vector database is initialized.")
