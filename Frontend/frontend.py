import streamlit as st
import requests
import json
from typing import List, Dict
import time

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []

def upload_file(file):
    """Upload a file to the knowledge base."""
    url = "http://localhost:8000/add_data_to_knowledge_base/"
    files = {"file": file}
    try:
        response = requests.post(url, files=files)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error uploading file: {str(e)}")
        return None

def get_conversation_history(messages: List[Dict], n: int = 3) -> str:
    """Get the last n conversation exchanges as a formatted string."""
    history = []
    for i in range(max(0, len(messages) - (n * 2)), len(messages), 2):
        if i + 1 < len(messages):  # Make sure we have both user and assistant messages
            history.append(f"User: {messages[i]['content']}")
            history.append(f"Assistant: {messages[i + 1]['content']}")
    return "\n".join(history)

def get_rag_response(query: str, conversation_history: str = "") -> Dict:
    """Get RAG-enhanced response for the query."""
    url = "http://localhost:8000/get_answer/"
    full_query = f"{conversation_history}\nCurrent Query: {query}" if conversation_history else query
    payload = {"query": full_query}
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error getting response: {str(e)}")
        return None

def get_rag_response_vision(query: str, conversation_history: str = "") -> Dict:
    """Get RAG-enhanced response for the query."""
    url = "http://localhost:8001/chat_with_text_to_text/"
    full_query = f"{conversation_history}\nCurrent Query: {query}" if conversation_history else query
    payload = {"text": full_query}
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error getting response: {str(e)}")
        return None

# Set up the Streamlit page
st.set_page_config(page_title="Customer Support Chat", layout="wide")

# Sidebar navigation
st.sidebar.title("Navigation")

# Top-level selection for the section
section = st.sidebar.radio(
    "Select Section:",
    ["Traditional RAG", "Vision RAG"]
)

# Content of RAG Traditional
if section == "Traditional RAG":
    st.sidebar.markdown("### RAG Traditional Options")
    rag_traditional_option = st.sidebar.radio(
        "Choose an action:",
        ["Chat", "Add Knowledge"],
        key="rag_traditional"
    )

    if rag_traditional_option == "Chat":
        st.title("Customer Support Assistant")
    
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if "sources" in message:
                    with st.expander("View Sources"):
                        for idx, source in enumerate(message["sources"], 1):
                            st.markdown(f"**Source {idx}** (from {source['filename']}):")
                            st.markdown(f"{source['line']}")

        # Chat input
        if prompt := st.chat_input("How can I help you today?"):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.write(prompt)

            # Get conversation history
            conversation_history = get_conversation_history(st.session_state.messages[:-1])  # Exclude current message

            # Get and display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = get_rag_response(prompt, conversation_history)
                    if response:
                        st.write(response["answer"])
                        # Add assistant message to chat history with sources
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response["answer"],
                            "sources": response["relevant_chunks"]
                        })
                        # Show sources in expandable section
                        with st.expander("View Sources"):
                            for idx, source in enumerate(response["relevant_chunks"], 1):
                                st.markdown(f"**Source {idx}** (from {source['filename']}):")
                                st.markdown(f"{source['line']}")

        # Add a clear chat button
        if st.sidebar.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    elif rag_traditional_option == "Add Knowledge":
        st.title("Knowledge Base Management")
    
        # File upload section
        st.header("Upload Documents")
        uploaded_file = st.file_uploader("Select document to upload", 
                                    type=['txt', 'pdf', 'docx'])
        
        col1, col2 = st.columns([1, 2])
        with col1:
            if uploaded_file:
                if st.button("Add to Knowledge Base"):
                    with st.spinner("Processing document..."):
                        result = upload_file(uploaded_file)
                        if result:
                            st.success(f"Successfully added {result['uploaded_documents']} chunks to knowledge base")

# Content of Vision RAG
elif section == "Vision RAG":
    st.sidebar.markdown("### Vision RAG Options")
    vision_rag_option = st.sidebar.radio(
        "Choose an action:",
        ["Image Chat", "Text-to-Image Chat", "Text-to-Text", "Add Knowledge"],
        key="vision_rag"
    )
    if vision_rag_option == "Image Chat":
            st.title("Image-to-Image Chat")
            uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

            if uploaded_file is not None:
                # Display the uploaded image
                st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

                # Send the image to FastAPI for processing
                response = requests.post(
                    "http://127.0.0.1:8001/chat_with_image_to_image",  # FastAPI server URL
                    files={"file": uploaded_file},
                    data={"top_k": 1}  # Adjust the value of top_k as needed
                )

                if response.status_code == 200:
                    results = response.json()["results"]

                    # Display the results (images with distances)
                    for idx, result in enumerate(results):
                        # Display the image in Streamlit
                        st.image(f"data:image/jpeg;base64,{result['image']}", caption=f"Image {idx+1}")

                        # Show the distance information
                        st.write(f"Distance: {result['distance']}")
                else:
                    st.error("Failed to retrieve results. Please try again later.")

    elif vision_rag_option == "Text-to-Image Chat":
        st.title("Text-to-Image Chat")
        # Text input for the user to enter a query
        query_text = st.text_input("Enter your text for image search:")

        if query_text:
            # Call the FastAPI endpoint to get image results
            response = requests.post(
                "http://127.0.0.1:8001/chat_with_text_to_image",
                json={"text": query_text, "top_k": 1}  # You can change the value of top_k as needed
            )

            if response.status_code == 200:
                results = response.json()["results"]

                # Display the images with distance information
                for idx, result in enumerate(results):
                    # Display the image in Streamlit
                    st.image(f"data:image/jpeg;base64,{result['image']}", caption=f"Image {idx+1}")

                    # Show the distance information
                    st.write(f"Distance: {result['distance']}")
            else:
                st.error("Failed to retrieve results. Please try again later.")

    elif vision_rag_option == "Text-to-Text":
        st.title("Customer Support Assistant")
    
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if "relevant_chunks" in message:
                    with st.expander("View Sources"):
                        for idx, source in enumerate(message["relevant_chunks"], 1):
                            st.markdown(f"**Source {idx}** (from {source['line']}):")
                            # st.markdown(f"```{source['line'][:200]}...```")

        # Chat input
        if prompt := st.chat_input("How can I help you today?"):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.write(prompt)

            # Get conversation history
            conversation_history = get_conversation_history(st.session_state.messages[:-1])  # Exclude current message

            # Get and display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = get_rag_response_vision(prompt, conversation_history)
                    if response:
                        st.write(response["answer"])
                        # Add assistant message to chat history with sources
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response["answer"],
                            "sources": response["relevant_chunks"]
                        })
                        # Show sources in expandable section
                        with st.expander("View Sources"):
                            for idx, source in enumerate(response["relevant_chunks"], 1):
                                st.markdown(f"**Source {idx}** (from {source['line']}):")
                                # st.markdown(f"```{source['line'][:200]}...```")

        # Add a clear chat button
        if st.sidebar.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    elif vision_rag_option == "Add Knowledge":
        st.title("Add Knowledge")

        uploaded_file = st.file_uploader("Upload a file to add knowledge (PDF or text)", type=["pdf", "txt", "docx"])

        if uploaded_file is not None:
            # Display the uploaded file's name
            st.write(f"Uploaded file: {uploaded_file.name}")

            # Send the file to FastAPI for processing
            response = requests.post(
                "http://127.0.0.1:8001/add_knowledge",  # FastAPI server URL
                files={"file": uploaded_file}
            )

            if response.status_code == 200:
                st.success("Knowledge added successfully!")
            else:
                st.error(f"Failed to add knowledge. Error: {response.json().get('detail', 'Unknown error')}")
