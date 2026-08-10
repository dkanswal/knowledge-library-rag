from dotenv import load_dotenv
import os
import chromadb

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from difflib import SequenceMatcher

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found.")


# 1. Connect to existing ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="library"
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


def ask_question(question):
    question_vector = embeddings_model.embed_query(question)

    # 5. Search ChromaDB
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=20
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

    retrieved_chunks = []
    
        # 6. Display retrieved chunks
    for i, document in enumerate(results["documents"][0]):

        retrieved_chunks.append(
            {
                "document": document,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

    print(f"Retrieved {len(retrieved_chunks)} chunks.")
        
    quality_chunks = []

    for chunk in retrieved_chunks:
        text = chunk["document"].strip()
        if len(text) == 0:
          continue

        if len(text) < 150:
          continue

        if len(text.splitlines()) <= 3:
          continue

        quality_chunks.append(chunk)        

    if not quality_chunks:
        print("No useful chunks remained after quality filtering.")
        return
   
    filtered_chunks = [quality_chunks[0]]
    
    for chunk in quality_chunks[1:]:

        is_duplicate = False

        for kept_chunk in filtered_chunks:

            similarity = SequenceMatcher(
                None,
                chunk["document"],
                kept_chunk["document"]
            ).ratio()

            if similarity >= 0.80:
                print(
                    f"Duplicate removed "
                    f"({similarity:.2f})"
                )
                is_duplicate = True
                break

        if not is_duplicate:
            filtered_chunks.append(chunk)

    MAX_CONTEXT_CHUNKS = 5

    
    filtered_chunks.sort(
        key=lambda chunk: chunk["distance"]
    )

    filtered_chunks = filtered_chunks[:MAX_CONTEXT_CHUNKS]

    context_parts = []

    for chunk in filtered_chunks:
        
        metadata = chunk["metadata"]

        page = metadata.get("page_label", "Unknown")
        source = metadata.get("source", "Unknown")

        context_parts.append(
            f"""
            File: {source}
            Page: {page}

            {chunk["document"]}
            """            
        )

    book_summary = {}
    
    overall_total_distance = 0
    overall_chunk_count = 0

    for chunk in filtered_chunks:
        
        book_name = chunk["metadata"].get("source")
        overall_total_distance += chunk["distance"]
        overall_chunk_count += 1

        if book_name not in book_summary:
            book_summary[book_name] = {
            "count": 1,
            "total_distance": chunk["distance"]
        }
        else:
            book_summary[book_name]["count"] = book_summary[book_name]["count"] + 1 
            book_summary[book_name]["total_distance"] = book_summary[book_name]["total_distance"] + chunk["distance"]

    overall_average_distance = (
        overall_total_distance / overall_chunk_count
    )
    print(f"Overall Average Distance : {overall_average_distance:.3f}")

    for book_name, summary in book_summary.items():
        summary["average_distance"] = (
            summary["total_distance"] / summary["count"]
        )

    primary_source = None
    best_count = 0
    best_average_distance = float("inf")
    books_represented = []

    for book_name, summary in book_summary.items():
        if summary["count"] > best_count :
            best_count = summary["count"]
            primary_source = book_name
            best_average_distance = summary["average_distance"]
        elif summary["count"] == best_count:
            if best_average_distance > summary["average_distance"] :
                primary_source = book_name
                best_average_distance = summary["average_distance"]



    for book_name, summary in book_summary.items():

        books_represented.append(
            f"- {book_name} ({summary['count']} chunks)"
        )

    books_represented_text = "\n".join(books_represented)
        
    supporting_sources = []
    for book_name in book_summary:
        if book_name != primary_source:
            supporting_sources.append(f"- {book_name}")

    supporting_sources_text = "\n".join(supporting_sources)


    if overall_average_distance < 0.95 :
        confidence_val = "HIGH"
    elif 0.95 <= overall_average_distance < 1.10:
        confidence_val = "MEDIUM"
    else:
        confidence_val = "LOW"
        

    # print(f"Retrieved : {len(retrieved_chunks)}")
    # print(f"Quality   : {len(quality_chunks)}")
    # print(f"Unique    : {len(filtered_chunks)}")

    print("\nFINAL CHUNKS\n")

    # for chunk in filtered_chunks:
    #     print(
    #         chunk["distance"],
    #         chunk["metadata"].get("source"),
    #         chunk["metadata"].get("page_label")
    #     )

    retrieval_summary = f"""
        ========================================
        RETRIEVAL SUMMARY
        ========================================

        Books Represented
        -----------------
        {books_represented_text}

        Primary Source
        --------------
        {primary_source}

        Supporting Sources
        ------------------
        {supporting_sources_text}

        Primary Source Average Distance
        ------------------
        {best_average_distance:.3f}

        Average Distance:
        ----------------
        {overall_average_distance:.3f}

        Confidence:
        ----------
        {confidence_val}
        """

    context = retrieval_summary + "\n\n" + "\n".join(context_parts)

    print(context)
#     prompt = f"""
#     You are a knowledge assistant.

#     Answer the user's question using only the information
#     contained in the provided context.

#     If the context does not contain enough information to
#     answer the question, say that you could not find enough
#     information in the provided documents.

#     Do not invent facts.

#     When making claims, cite the relevant source using
#     [Source X, Page Y].

#     QUESTION:
#     {question}

#     CONTEXT:
#     {context}
#     """
#     response = llm.invoke(prompt)

#     print("\nANSWER:\n")
#     print(response.content)


# questions = [
#    "What is success?",
#    "How should I think?",
#     "How do I learn?",
#     "How should I lead?"

# ]

# for question in questions:

#     print("\n")
#     print("=" * 80)
#     print(f"QUESTION: {question}")
#     print("=" * 80)

#    ask_question(question)
ask_question("How do I think about success when failure is standing in front of me?")
