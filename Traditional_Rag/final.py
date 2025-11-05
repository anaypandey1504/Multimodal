from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from typing import List, Optional, Dict
import textract
import os
from pydantic import BaseModel
import tempfile
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
import fitz
import hashlib
from datetime import datetime
import requests
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from azure.search.documents.models import (VectorizedQuery)

app = FastAPI()

# OpenAI embedding model name
OPENAI_MODEL = "text-embedding-ada-002"
service_endpoint = "https://searchrag01.search.windows.net"
index_name = "documents"
key = "VvYloYorpq5sxhWD7oNTVsmci4o8pPJ7pQD7JtjefdAzSeBc2HzR"
credential = AzureKeyCredential(key)
search_client = SearchClient(endpoint=service_endpoint, index_name=index_name, credential=credential)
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

# Sentence Transformer Model
model = SentenceTransformer("all-MiniLM-L6-v2")

def read_file_content(file: UploadFile):
    try:
        content = textract.process(file.file, extension=file.filename.split('.')[-1])
        return content.decode('utf-8')
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading file: {e}")

def get_image_hash(image_bytes):
    """Calculate hash of image bytes to identify duplicates"""
    return hashlib.md5(image_bytes).hexdigest()

# Define schema for the query
class QueryRequest(BaseModel):
    query: str

class EmbeddingData(BaseModel):
    index_name: str
    embeddings: List[List[float]]

class ChunkRequest(BaseModel):
    chunks: List[str]

# @app.post("/upload-file/")
# async def upload_file(file: UploadFile):
#     left for sharepoint logic         
#     return {"filename": file.filename}

@app.post("/extract-text/")
async def extract_text(file: UploadFile):
    try:
        # Save the uploaded file to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as temp_file:
            temp_file.write(await file.read())
            temp_file_path = temp_file.name

        # Use textract to extract text from the temporary file
        text = textract.process(temp_file_path).decode('utf-8')

        # Clean up the temporary file
        os.remove(temp_file_path)

        return {"text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting text: {e}")

@app.post("/extract-images/")
async def extract_images(file: UploadFile):
    try:
        # Save the uploaded file to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as temp_file:
            temp_file.write(await file.read())
            temp_file_path = temp_file.name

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

                base_dir = "temp"

                # Only save if we haven't seen this image before
                if image_hash not in seen_images:
                    # get the image extension
                    image_ext = base_image["ext"]

                    # save the image
                    image_name = f"image{page_index+1}_{image_index}.{image_ext}"
                    with open(f"{base_dir}/{image_name}", "wb") as image_file:
                        image_file.write(image_bytes)
                        print(f"[+] Image saved as {image_name}")

                    # Store the filename with this hash
                    seen_images[image_hash] = image_name
                else:
                    print(f"[!] Duplicate image found on page {page_index} (same as {seen_images[image_hash]})")

        pdf_file.close()
        # Clean up the temporary file
        os.remove(temp_file_path)

        return {"Images": os.listdir("temp")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting text: {e}")

@app.post("/make-chunks/")
async def make_chunks(text: str):
    chunk_size = 500
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    return {"chunks": chunks}


@app.post("/chunk-enricher/")
async def chunk_enricher(request: ChunkRequest):
    try:
        def clean_text(text: str) -> str:
            """Clean and normalize text."""
            text = ' '.join(text.split())
            return text.strip()

        def generate_summary(text: str) -> str:
            """Generate a summary using Azure OpenAI."""
            response = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": "Generate a brief summary of the following text."},
                    {"role": "user", "content": text}
                ],
                max_tokens=100,
                temperature=0.3
            )
            return response.choices[0].message.content

        def extract_keywords(text: str) -> List[str]:
            """Extract keywords using Azure OpenAI."""
            response = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": "Extract 5 key terms from the following text, respond with only the comma-separated terms."},
                    {"role": "user", "content": text}
                ],
                max_tokens=50,
                temperature=0.3
            )
            return [term.strip() for term in response.choices[0].message.content.split(',')]

        def enrich_chunk(chunk) -> Dict:
            """Enrich a chunk with metadata and summaries."""
            enriched_chunk = {}
            enriched_chunk['content'] = clean_text(chunk)
            enriched_chunk['summary'] = generate_summary(enriched_chunk['content'])
            enriched_chunk['keywords'] = extract_keywords(enriched_chunk['content'])
            enriched_chunk['processed_at'] = datetime.now().isoformat()
            return enriched_chunk

        # Process each chunk
        enriched_chunks = [enrich_chunk(chunk) for chunk in request.chunks]

        return {"enriched_chunks": enriched_chunks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error enriching chunks: {e}")


@app.post("/make-embedding/")
async def make_embedding(chunks:List[str], local: Optional[bool]= True, ada_02: Optional[bool] = False):
    if local and ada_02:
        raise HTTPException(status_code=400, detail="Invalid embedding type. Choose 'local' or 'online'.")

    if local:
        # Local embedding method
        try:
            model = SentenceTransformer("all-MiniLM-L6-v2")
            embeddings = [model.encode(chunk, show_progress_bar=True).tolist() for chunk in chunks]

            return embeddings[0]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error creating local embeddings: {e}")

    elif ada_02:
        # Online embedding method
        embedding_model_url = "https://ai-tejasraj00013030ai146861044571.openai.azure.com/openai/deployments/text-embedding-ada-002/embeddings?api-version=2023-05-15"
        embedding_api_key = "6WUsxiwDJObHd2GtBQQqSNLCWdSAQcpvzrz3FCyVJJuSZG1r3ZUeJQQJ99BAACHYHv6XJ3w3AAAAACOG7AO8"

        headers = {
            "Content-Type": "application/json",
            "api-key": embedding_api_key
        }

        embeddings = []
        try:
            for chunk in chunks:
                data = {"input": chunk}
                response = requests.post(embedding_model_url, headers=headers, data=json.dumps(data))
                if response.status_code == 200:
                    embedding = response.json()
                    embeddings.append(embedding['data'][0]['embedding'])
                else:
                    raise HTTPException(status_code=response.status_code, detail=f"Online embedding API error: {response.text}")
            return {"embeddings": embeddings}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error creating online embeddings: {e}")


@app.post("/add_data_to_knowledge_base/")
async def add_data_to_knowledge_base(file: UploadFile):
    try:
        # Step 1: Extract text from the file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as temp_file:
            temp_file.write(await file.read())
            temp_file_path = temp_file.name

        text = textract.process(temp_file_path).decode('utf-8')
        os.remove(temp_file_path)  # Clean up temporary file

        # Step 2: Create chunks from the extracted text
        chunk_size = 500
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        print(f"Chunk created: {chunks[0]}")

        # Step 3: Generate embeddings for the chunks
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings_all = [model.encode(chunk, show_progress_bar=False).tolist() for chunk in chunks]
        print(f"Embedding created: {embeddings_all[0]}")

        # Step 4: Retrieve the highest existing id from Azure Search
        results = search_client.search(search_text="*", order_by=["id desc"], select=["id"], top=1)
        print(f"Last index fetched : {results}")
        max_id = 0
        for result in results:
            max_id = max(max_id, int(result['id']))

        print(f"Last ID: {max_id}")

        # Step 5: Prepare new data with updated IDs
        input_data = []
        counter = max_id + 1

        for idx, chunk in enumerate(chunks):
            document = {
                'id': str(counter),
                'line': chunk,
                'embedding': embeddings_all[idx],
                'filename': file.filename
            }
            input_data.append(document)
            counter += 1

        # Step 6: Upload the data to Azure Search
        result = search_client.upload_documents(documents=input_data)
        
        # Return success message
        return {
            "message": f"Successfully added {len(input_data)} new documents to the knowledge base.",
            "uploaded_documents": len(input_data),
            "result": result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file and adding data: {e}")


@app.post("/use-gpt/")
async def use_gpt(user_query: str):
    try:
        messages=[{"role": "user", "content": user_query}]
    
        # Generate the completion  
        completion = client.chat.completions.create(  
            model="gpt-4o-mini",  
            messages=messages,  
            max_tokens=800,  
            temperature=0.3,  
            top_p=0.95,  
            frequency_penalty=0,  
            presence_penalty=0,  
            stop=None,  
            stream=False
        )

        # print(completion.to_json())  
        answer = completion.choices[0].message.content   
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving answer: {e}")


@app.post("/get_answer/")
async def get_answer(query: QueryRequest):
    try:
        # Step 1: Generate embedding for the user query
        query_vector = model.encode([query.query])[0]

        # Step 2: Perform vector search in Azure Cognitive Search
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=3,
            fields="embedding"
        )

        results = search_client.search(
            search_text=query.query,
            vector_queries=[vector_query],
            select=["line", "filename"],
            top=3
        )

        # Step 3: Extract relevant chunks and filenames from the search results
        relevant_chunks = []
        for result in results:
            relevant_chunks.append({
                "score": result['@search.score'],
                "line": result['line'],
                "filename": result['filename']
            })
        relevant_text=""
        # Prepare the relevant text for GPT
        relevant_text = "\n".join([chunk['line'] for chunk in relevant_chunks])

        # Step 4: Prepare the chat prompt
        # chat_prompt = [
        #     {
        #         "role": "system",
        #         "content": "You are an AI assistant that helps with customer service RAG."
        #     },
        #     {
        #         "role": "user",
        #         "content": f"User query: {query.query}\nRelevant chunk: {relevant_text}"
        #     }
        # ]
        chat_prompt = f"""
        Context: {relevant_text}
        Question: {query.query}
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
        return {
            "query": query.query,
            "answer": answer,
            "relevant_chunks": relevant_chunks
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {e}")
