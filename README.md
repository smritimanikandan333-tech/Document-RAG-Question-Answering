# Document RAG Question Answering System

## Project Overview
This project implements a Retrieval-Augmented Generation (RAG) system that answers questions using information from a provided document.

Instead of relying only on the AI model's general knowledge, the system retrieves relevant document passages and uses them as context to generate answers.

## Features
- Reads information from a text document.
- Splits the document into smaller chunks.
- Generates embeddings using Sentence Transformers.
- Retrieves relevant passages using FAISS.
- Generates answers using Google's Gemini API.
- Displays retrieved passages and source references.
- Responds with "The answer is not available in the provided documents" when the information is missing.

## Technologies Used
- Python
- Sentence Transformers
- FAISS
- Google Gemini API
- NumPy
- Google Colab

## Project Workflow
1. Load the document.
2. Split the document into overlapping chunks.
3. Convert chunks into numerical embeddings.
4. Store embeddings in a FAISS index.
5. Convert the user's question into an embedding.
6. Retrieve the most relevant document passages.
7. Send the retrieved context to Gemini.
8. Generate an answer using only the provided context.
9. Display the answer and its source.

## Project Files
- `Document_RAG_Question_Answering.ipynb` – Notebook implementation.
- `main.py` – Python script implementation.
- `python_notes.txt` – Sample knowledge document.
- `requirements.txt` – Required Python packages.
- `.gitignore` – Files excluded from Git tracking.

## Example Questions
- Who created Python?
- What is NumPy used for?
- What is Pandas used for?
- What is the capital of Japan?

For questions not answered by the document, the system is designed to return an unavailable-information response.

## Setup
Install the required packages:

```bash
pip install -r requirements.txt
```

Download the `all-MiniLM-L6-v2` Sentence Transformer model and place it in the project folder as `model`.

Set your Gemini API key using the environment variable `GEMINI_API_KEY`. Never publish your API key.

Run the application:

```bash
python main.py
```

## Learning Outcome
This project demonstrates the fundamentals of Retrieval-Augmented Generation, semantic search, text embeddings, vector databases, and connecting an AI model to external documents.

## Author
Smriti Manikandan
