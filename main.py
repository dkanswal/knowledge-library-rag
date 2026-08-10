from dotenv import load_dotenv
import os
import chromadb

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found.")


# 1. Connect to existing ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="napoleon_hill"
)


# 2. Create embedding model
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=api_key
)

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key=api_key,
    temperature=0
)


# 3. Ask a question
# question = "How do I cook chicken biryani?"

# print(f"\nQuestion: {question}")



def ask_question(question):
    question_vector = embeddings_model.embed_query(question)

    # 5. Search ChromaDB
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=5
    )

    best_distance = results["distances"][0][0]

    RELEVANCE_THRESHOLD = 1.20

    print(f"Best distance: {best_distance:.3f}")

    if best_distance > RELEVANCE_THRESHOLD:
        print(
            f"No sufficiently relevant information found "
            f"(best distance = {best_distance:.3f})"
        )
        return

    context_parts = []

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]

        page = metadata.get("page_label", "Unknown")
        source = metadata.get("source", "Unknown")

        context_parts.append(
            f"""
            SOURCE {i + 1}
            File: {source}
            Page: {page}

            {document}
            """
        )

    context = "\n".join(context_parts)


    # 6. Display retrieved chunks
    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print("\n" + "=" * 60)

        print(f"Result #{i + 1}")
        print(f"Page: {metadata.get('page_label')}")
        print(f"Distance: {distance}")

        print("\nText:")
        print(document)


    prompt = f"""
    You are a knowledge assistant.

    Answer the user's question using only the information
    contained in the provided context.

    If the context does not contain enough information to
    answer the question, say that you could not find enough
    information in the provided documents.

    Do not invent facts.

    When making claims, cite the relevant source using
    [Source X, Page Y].

    QUESTION:
    {question}

    CONTEXT:
    {context}
    """
    response = llm.invoke(prompt)

    print("\nANSWER:\n")
    print(response.content)


ask_question("How do I cook chicken biryani?")
