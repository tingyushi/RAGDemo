from pypdf import PdfReader
import os
from openai import OpenAI
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.text_splitter import SentenceTransformersTokenTextSplitter
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from collections import defaultdict


# Load environment variables from .env file
load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=openai_key)

reader = PdfReader("reports/microsoft-report.pdf")
pdf_texts = [p.extract_text().strip() for p in reader.pages]

# Filter the empty strings
pdf_texts = [text for text in pdf_texts if text]

character_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""], chunk_size=1000, chunk_overlap=0
)
character_split_texts = character_splitter.split_text("\n\n".join(pdf_texts))


token_splitter = SentenceTransformersTokenTextSplitter(
    chunk_overlap=0, tokens_per_chunk=256
)

token_split_texts = []
for text in character_split_texts:
    token_split_texts += token_splitter.split_text(text)


embedding_function = SentenceTransformerEmbeddingFunction()

# we then instantiate the Chroma client and create a collection called "microsoft-collection"
chroma_client = chromadb.Client()
chroma_collection = chroma_client.create_collection(
    name="microsoft-collection", embedding_function=embedding_function
)

# extract the embeddings of the token_split_texts
ids = [str(i) for i in range(len(token_split_texts))]

chroma_collection.add(ids=ids, documents=token_split_texts)


def generate_multi_query(query, model="gpt-3.5-turbo", num_augmented=5):

    prompt = f"""
    You are a knowledgeable financial research assistant. 
    Your users are inquiring about an annual report. 
    For the given question, propose up to {num_augmented} related questions to assist them in finding the information they need. 
    Provide concise, single-topic questions (withouth compounding sentences) that cover various aspects of the topic. 
    Ensure each question is complete and directly related to the original inquiry. 
    List each question on a separate line without numbering.
    """

    messages = [{"role": "system", "content": prompt}, 
                {"role": "user", "content": query}]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    content = response.choices[0].message.content
    content = content.split("\n")
    return content


original_query = "What details can you provide about the factors that led to revenue growth?"
aug_queries = generate_multi_query(original_query, num_augmented=10)


def multi_query_retrieve(collection, queries, per_query_k, unique_top_k):
    """
    Returns a single merged, reranked list of:
      (doc_id, best_distance, doc_text, votes)
    Priority: higher votes first, then lower distance.
    """
    if not queries:
        return []

    # Run one Chroma query with multiple queries (shape: lists of lists)
    res = collection.query(query_texts=queries, n_results=per_query_k)

    votes = defaultdict(int)
    best = {}  # id -> (best_distance, doc_text)

    # Merge results across queries
    for q_idx in range(len(queries)):
        ids_q = res["ids"][q_idx]
        docs_q = res["documents"][q_idx]
        dists_q = res["distances"][q_idx]
        for _id, _doc, _dist in zip(ids_q, docs_q, dists_q):
            if _id is None:
                continue
            votes[_id] += 1
            if (_id not in best) or (_dist < best[_id][0]):
                best[_id] = (_dist, _doc)

    # Build tuples and rerank (votes desc, distance asc)
    merged = [(doc_id, best[doc_id][0], best[doc_id][1], votes[doc_id]) for doc_id in best]
    reranked = sorted(merged, key=lambda x: (-x[3], x[1]))

    return reranked[:unique_top_k]


def build_context_with_citations(ranked_hits, max_chars=10000):
    """
    Input hits: (doc_id, distance, text, votes).
    Output: labeled context, each chunk prepended with [C#] and (id=..., votes=..., dist=...).
    """
    seen = set()
    out_chunks = []
    total = 0
    for idx, (doc_id, dist, text, votes) in enumerate(ranked_hits, start=1):
        # Normalize whitespace to reduce dup collisions
        cleaned = " ".join((text or "").split())
        if not cleaned or cleaned in seen:
            continue
        label = f"[C{idx}]"
        header = f"{label} (id={doc_id}, votes={votes}, dist={dist:.4f})"
        block = f"{header}\n{cleaned}"
        if total + len(block) + 4 > max_chars:
            break
        out_chunks.append(block)
        seen.add(cleaned)
        total += len(block) + 4
    return "\n\n---\n\n".join(out_chunks)



retrived_docs = multi_query_retrieve(chroma_collection, aug_queries, per_query_k=5, unique_top_k=10)
retrived_text = build_context_with_citations(retrived_docs)


def ask_with_context(client, question, context_block, model = "gpt-3.5-turbo"):
    
    prompt = f"""You are a financial analyst.
    Answer the QUESTION using ONLY the information in the CONTEXT.
    If the CONTEXT is insufficient, say so briefly.
    Cite evidence inline using the [C#] labels where relevant.

    QUESTION:
    {question}

    CONTEXT:
    {context_block}
    """

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )

    return resp.choices[0].message.content.strip()



answer = ask_with_context(client, original_query, retrived_text)

print(f"Original query: {original_query}")
print("Answer:")
print(answer)