from dotenv import load_dotenv
import os
import chromadb
import hashlib

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings



load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found.")

# 3. Create embedding model
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=api_key
)

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="library"
)

def generate_book_id(pdf_file):
    normalized_path = str(pdf_file.resolve()).lower()

    return hashlib.sha256(
        normalized_path.encode("utf-8")
    ).hexdigest()

def generate_file_hash(pdf_file):
    sha256 = hashlib.sha256()

    with open(pdf_file, "rb") as file:
        while chunk := file.read(8192):
            sha256.update(chunk)

    return sha256.hexdigest()


# 1. Load PDF

pdf_files = list(Path("docs").glob("*.pdf"))

for pdf_file in pdf_files:

    book_id = generate_book_id(pdf_file)
    file_hash = generate_file_hash(pdf_file)

    print(f"\nProcessing: {pdf_file.name}")

    existing = collection.get(
    where={"book_id": book_id},
    limit=1,
    include=["metadatas"]
    )

    if existing["ids"]:
        stored_hash = existing["metadatas"][0].get("file_hash")

        if stored_hash == file_hash:
            print("Unchanged. Skipping.")
            continue

        else:
            print("Book changed. Deleting old chunks...")

            collection.delete(
                where={"book_id": book_id}
            )

    else:
        print("New book detected.")

    print("Book needs indexing...")

    loader = PyPDFLoader(str(pdf_file))
    
    pages = loader.load()

    print(f"Pages: {len(pages)}")


    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(pages)

    print(f"Chunks: {len(chunks)}")


    # 4. Convert chunks into embeddings
    texts = [chunk.page_content for chunk in chunks]

    if not texts:
        print("No text extracted.")
        continue

    vectors = embeddings_model.embed_documents(texts)

    print(f"Vectors created: {len(vectors)}")


    # 6. Prepare IDs and metadata
    ids = [
    f"{book_id}::{i}"
    for i in range(len(chunks))
    ]

    metadatas = [
        {
            "book_id": book_id,
            "file_hash": file_hash,
            "book_name": pdf_file.name,
            "page": chunk.metadata.get("page", -1),
            "page_label": chunk.metadata.get("page_label", ""),
            "source": chunk.metadata.get("source", "")
        }
        for chunk in chunks
    ]


    # 7. Store in ChromaDB
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas
    )

    print(
        f"Stored {len(chunks)} chunks"
    )





