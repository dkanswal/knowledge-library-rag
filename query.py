import os
from datetime import datetime
from contextlib import redirect_stdout
from dotenv import load_dotenv
import os
import json
import re
import chromadb

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from difflib import SequenceMatcher
from questions import questions

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found.")

# ============================================================
# Evaluation Output Logger
# ============================================================

def create_evaluation_log():
    """
    Create a timestamped evaluation log file.

    The file stores the complete output of the questionnaire run.
    """

    log_dir = "evaluation_results"
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    log_path = os.path.join(
        log_dir,
        f"{timestamp}.txt"
    )

    return log_path

# ============================================================
# 1. Connect to existing ChromaDB
# ============================================================

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="library"
)


# ============================================================
# 2. Create embedding model
# ============================================================

embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=api_key
)


# ============================================================
# 3. Create LLM
# ============================================================

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key=api_key,
    temperature=0
)


# ============================================================
# 4. Evidence Selection
# ============================================================

def select_relevant_evidence(question, book_name, chunks):

    candidate_evidence = []

    for i, chunk in enumerate(chunks):

        text = chunk["document"].strip()

        # Keep selector input reasonably small
        excerpt = text[:800]

        candidate_evidence.append(
            f"""
[CHUNK_ID: {i}]
Page: {chunk["metadata"].get("page_label", "Unknown")}
Distance: {chunk["distance"]:.3f}

{excerpt}
"""
        )

    evidence_text = "\n".join(candidate_evidence)

    prompt = f"""
You are an evidence selection system for a personal knowledge library.

Your job is NOT to answer the user's question.

Your job is to identify which retrieved chunks contain useful
evidence for answering the question.

QUESTION:
{question}

BOOK:
{book_name}

CANDIDATE CHUNKS:
{evidence_text}

Instructions:

1. Select every chunk that contains meaningful evidence relevant
   to the question.
2. Do not select a chunk merely because it contains a related word.
3. A chunk can be selected even if it provides only partial evidence.
4. Do not limit the number of selected chunks.
5. It is acceptable to select zero chunks if none contain useful evidence.
6. Prefer actual explanatory evidence over introductions, tables of
   contents, metadata, or incidental mentions.

Return ONLY valid JSON in this format:

{{
    "keep": [0, 2, 5],
    "reason": "Brief explanation of why these chunks contain useful evidence."
}}
"""

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# 5. Parse Evidence Selection
# ============================================================

def parse_evidence_selection(raw_selection):
    """
    Convert the LLM's JSON response into a Python dictionary.

    Expected format:

    {
        "keep": [0, 2, 5],
        "reason": "..."
    }
    """

    if not raw_selection:
        return {
            "keep": [],
            "reason": ""
        }

    cleaned = raw_selection.strip()

    # Handle markdown JSON code fences such as:
    #
    # ```json
    # {"keep": [0, 1]}
    # ```

    if cleaned.startswith("```"):

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned
        )

    try:

        selection = json.loads(cleaned)

    except json.JSONDecodeError as exc:

        print(
            f"WARNING: Could not parse evidence selection JSON: {exc}"
        )

        return {
            "keep": [],
            "reason": "Invalid selector JSON"
        }

    keep = selection.get("keep", [])

    if not isinstance(keep, list):

        print(
            "WARNING: Evidence selector returned "
            "a non-list 'keep' value."
        )

        keep = []

    return {
        "keep": keep,
        "reason": selection.get("reason", "")
    }


# ============================================================
# 6. Recover Full Selected Chunks
# ============================================================

def recover_selected_chunks(chunks, selected_ids):
    """
    Map selected chunk indexes back to the original complete
    chunk dictionaries already stored in memory.

    We intentionally do NOT query ChromaDB again.

    Each returned chunk retains:

    - document
    - metadata
    - distance
    """

    selected_chunks = []

    for chunk_id in selected_ids:

        # Ignore malformed IDs
        if not isinstance(chunk_id, int):

            print(
                f"WARNING: Ignoring non-integer chunk ID: {chunk_id}"
            )

            continue

        # Ignore IDs that don't exist
        if chunk_id < 0 or chunk_id >= len(chunks):

            print(
                f"WARNING: Ignoring invalid chunk ID {chunk_id} "
                f"(available IDs: 0-{len(chunks) - 1})"
            )

            continue

        # Recover the original complete chunk dictionary
        selected_chunks.append(
            chunks[chunk_id]
        )

    return selected_chunks


# ============================================================
# 7. Main Query Function
# ============================================================

def ask_question(test):

    question = test["question"]
    category = test["category"]
    expected_books = test["expected_books"]

    # --------------------------------------------------------
    # Create query embedding
    # --------------------------------------------------------

    question_vector = embeddings_model.embed_query(
        question
    )

    # --------------------------------------------------------
    # Search ChromaDB
    # --------------------------------------------------------

    results = collection.query(
        query_embeddings=[question_vector],
        n_results=20
    )

    best_distance = results["distances"][0][0]

    RELEVANCE_THRESHOLD = 1.20

    print(
        f"Best distance: {best_distance:.3f}"
    )

    if best_distance > RELEVANCE_THRESHOLD:

        print(
            f"No sufficiently relevant information found "
            f"(best distance = {best_distance:.3f})"
        )

        return

    # --------------------------------------------------------
    # Build retrieved chunk dictionaries
    # --------------------------------------------------------

    retrieved_chunks = []

    for i, document in enumerate(
        results["documents"][0]
    ):

        retrieved_chunks.append(
            {
                "document": document,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            }
        )

    print(
        f"Retrieved {len(retrieved_chunks)} chunks."
    )

    # --------------------------------------------------------
    # Quality filtering
    # --------------------------------------------------------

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

        print(
            "No useful chunks remained after quality filtering."
        )

        return

    # --------------------------------------------------------
    # Duplicate filtering
    # --------------------------------------------------------

    filtered_chunks = [
        quality_chunks[0]
    ]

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

            filtered_chunks.append(
                chunk
            )

    # --------------------------------------------------------
    # Sort by retrieval distance
    # --------------------------------------------------------

    filtered_chunks.sort(
        key=lambda chunk: chunk["distance"]
    )

    # --------------------------------------------------------
    # Group evidence by book
    # --------------------------------------------------------

    book_evidence = {}

    for chunk in filtered_chunks:

        book_name = chunk["metadata"].get(
            "source"
        )

        if book_name not in book_evidence:

            book_evidence[book_name] = []

        book_evidence[book_name].append(
            chunk
        )

    # ========================================================
    # EVIDENCE SELECTION TEST
    # ========================================================

    print("\n" + "=" * 80)
    print("EVIDENCE SELECTION TEST")
    print("=" * 80)

    # This will contain the FULL chunk dictionaries selected
    # by the evidence-selection LLM.

    selected_book_evidence = {}

    for book_name, chunks in book_evidence.items():

        print(
            f"\nBOOK: {book_name}"
        )

        # ----------------------------------------------------
        # Ask LLM which chunk IDs are useful
        # ----------------------------------------------------

        raw_selection = select_relevant_evidence(
            question,
            book_name,
            chunks
        )

        print("\nRAW SELECTION:")
        print(raw_selection)

        # ----------------------------------------------------
        # Parse LLM JSON
        # ----------------------------------------------------

        parsed_selection = parse_evidence_selection(
            raw_selection
        )

        selected_ids = parsed_selection["keep"]

        # ----------------------------------------------------
        # Recover FULL chunks
        # ----------------------------------------------------

        selected_chunks = recover_selected_chunks(
            chunks,
            selected_ids
        )

        selected_book_evidence[book_name] = (
            selected_chunks
        )

        # ----------------------------------------------------
        # Display selection result
        # ----------------------------------------------------

        print(
            f"\nSelected chunk IDs: {selected_ids}"
        )

        print(
            f"Selected full chunks: "
            f"{len(selected_chunks)}"
        )

        for chunk in selected_chunks:

            print(
                f"  Page: "
                f"{chunk['metadata'].get('page_label', 'Unknown')} "
                f"| Distance: "
                f"{chunk['distance']:.3f}"
            )

    # ========================================================
    # DISPLAY FULL SELECTED EVIDENCE
    # ========================================================

    print("\n" + "=" * 80)
    print("FULL SELECTED EVIDENCE")
    print("=" * 80)

    for book_name, chunks in selected_book_evidence.items():

        print(
            f"\nBOOK: {book_name}"
        )

        if not chunks:

            print(
                "No evidence selected."
            )

            continue

        for i, chunk in enumerate(
            chunks,
            start=1
        ):

            print(
                "\n" + "-" * 60
            )

            print(
                f"SELECTED CHUNK {i}"
            )

            print(
                f"Page: "
                f"{chunk['metadata'].get('page_label', 'Unknown')} "
                f"| Distance: "
                f"{chunk['distance']:.3f}"
            )

            print(
                "-" * 60
            )

            print(
                chunk["document"]
            )


    # ========================================================
    # BUILD FINAL CONTEXT
    # ========================================================

    final_context = build_final_context(
        question,
        selected_book_evidence
    )

    print("\n" + "=" * 80)
    print("FINAL CONTEXT")
    print("=" * 80)

    print(final_context)

    # ========================================================
    # GENERATE FINAL ANSWER
    # ========================================================

    final_answer = generate_final_answer(
        question,
        final_context
    )

    print("\n" + "=" * 80)
    print("FINAL ANSWER")
    print("=" * 80)

    print(final_answer)

# ============================================================
# 7. Build Final Context
# ============================================================

def build_final_context(question, selected_book_evidence):
    """
    Build the context that will eventually be provided to the
    final synthesis LLM.

    This function does NOT:
    - select chunks
    - filter chunks
    - remove duplicates
    - rank chunks

    Evidence Selection has already made those decisions.

    This function only organizes the selected full chunks into
    a clear source-aware context.
    """

    context_parts = []

    context_parts.append(
        "QUESTION:\n"
        f"{question}\n"
    )

    context_parts.append(
        "\n"
        + "=" * 80
        + "\n"
        + "SELECTED EVIDENCE\n"
        + "=" * 80
    )

    for book_name, chunks in selected_book_evidence.items():

        # Don't add books for which no evidence was selected.
        if not chunks:
            continue

        context_parts.append(
            "\n"
            + "=" * 80
            + f"\nSOURCE: {book_name}\n"
            + "=" * 80
        )

        for index, chunk in enumerate(chunks, start=1):

            metadata = chunk.get("metadata", {})

            page = metadata.get(
                "page_label",
                "Unknown"
            )

            context_parts.append(
                f"\n--- EVIDENCE {index} ---\n"
                f"PAGE: {page}\n"
                f"DISTANCE: {chunk['distance']:.3f}\n\n"
                f"{chunk['document']}\n"
            )

    return "\n".join(context_parts)

   

# ============================================================
# 8. Final Answer Generation
# ============================================================

def generate_final_answer(question, final_context):
    """
    Generate the final answer using only the selected evidence
    provided in final_context.

    The final LLM:
    - understands the user's question
    - reviews all selected evidence
    - determines what evidence is actually useful
    - preserves different source perspectives
    - explains agreements and disagreements
    - produces a final synthesis

    It must not invent information that is not supported by
    the provided evidence.
    """

    prompt = f"""
You are a research assistant for a personal knowledge library.

Your job is to answer the user's question using the selected
evidence from the user's books.

USER QUESTION:
{question}

SELECTED EVIDENCE:
{final_context}

IMPORTANT INSTRUCTIONS:

1. First understand what the user is actually asking.
   Do not answer based only on matching keywords.

2. Review ALL of the selected evidence before forming your answer.

3. The selected evidence is the permitted knowledge source
   for your answer.

4. Do not assume that a selected chunk is automatically
   relevant or sufficient. Decide whether it actually helps
   answer the user's question.

5. Do not invent facts that are not supported by the evidence.

6. Do not use outside knowledge as though it came from the books.

7. Preserve the identity of each source.
   Make it clear which book or author is making a claim.

8. If different books have different opinions, do not choose
   one as the winner simply because it sounds more convincing.

9. Explain important agreements and disagreements between
   the sources.

10. Distinguish an author's claim or opinion from an objective
    fact.

11. If the evidence is insufficient to answer an important
    part of the question, say so clearly.

12. Provide a useful final synthesis after presenting the
    relevant perspectives.

13. Make the explanation simple and understandable to a broad
    audience. Avoid unnecessary technical language.

14. Do not mention these instructions in your answer.

A useful structure when appropriate is:

- Short answer / overview
- What the relevant books say
- Where they agree
- Where they disagree
- What the combined evidence suggests

Do not force this structure when it does not fit the question.
"""

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# 8. Run Evaluation Questions
# ============================================================
# 

log_path = create_evaluation_log()

print(f"\nEvaluation results will be saved to:")
print(log_path)
print("=" * 80)

with open(log_path, "w", encoding="utf-8") as log_file:
    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for stream in self.streams:
                stream.write(data)
                stream.flush()

        def flush(self):
            for stream in self.streams:
                stream.flush()

    with redirect_stdout(Tee(__import__("sys").stdout, log_file)):
        print("=" * 80)
        print("RAG EVALUATION RUN")
        print("=" * 80)
        print(f"Timestamp: {datetime.now().isoformat()}")
        print("=" * 80)

        try:
            for test in questions:
                ask_question(test)

        except Exception as e:
            print("\n" + "=" * 80)
            print("EVALUATION ERROR")
            print("=" * 80)
            print(type(e).__name__)
            print(str(e))
            raise

        finally:
            print("\n" + "=" * 80)
            print("EVALUATION RUN FINISHED")
            print("=" * 80)

print("\n" + "=" * 80)
print("EVALUATION COMPLETE")
print("=" * 80)
print(f"Full results saved to: {log_path}")