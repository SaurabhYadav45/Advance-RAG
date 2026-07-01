from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilySearch

from pydantic import BaseModel
from dotenv import load_dotenv
from pathlib import Path
import re

load_dotenv()


path = Path(__file__).resolve().parent.parent/"documents"

# Initialize your embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

def store_documents():
    """Run this ONLY ONCE to process the PDF and save embeddings to disk."""

    # docs = ( PyPDFLoader(str(path/"book1.pdf")).load()
    #         + PyPDFLoader(str(path/"book3.pdf")).load()
    #     )
    docs = ( PyPDFLoader(str(path/"nodejs.pdf")).load())

    print("documents loaded \n")
    print("length of all docs: ",len(docs))

    # Create Chunks of loaded documents
    chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
    for chunk in chunks:
        chunk.page_content = chunk.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
    
    print("Chunking completed \n")

    # Store Embeddings in Vector database
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Retriver
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    return retriever

retriever = store_documents()

# Upper Threshold & Lower Threshold
UPPER_TH = 0.7
LOWER_TH = 0.3

# Initialize LLM Model
llm  = ChatOpenAI(model="gpt-4o-mini")

# Initialize the State of Graph
class State(TypedDict):
    question:str
    docs:List[Document]

    good_docs:List[Document]
    verdict:str
    verdict_reason:str

    strips: List[str]
    kept_strips:List[str]
    refined_context:str

    web_query:str
    web_docs: List[Document]

    answer:str


# ---------------------------------------------------------
# Retrieve Node 
# ---------------------------------------------------------
def retrieve(state:State)->State:
    question = state["question"]
    answer = retriever.invoke(question)
    return {"docs": answer}


# ----------------------------------------------------------
# Evaluate Each doc
# ----------------------------------------------------------

# Define a pydantic schema for structured and predictive output
class DocEvalScore(BaseModel):
    score:float
    reason:str

# Prompt for Document evaluation
doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only."
        ),
        ("human", "Question: {question} \n\n Chunk: \n{chunk}")
    ]
)

# LLM with prompt included in its context
doc_eval_chain = doc_eval_prompt | llm.with_structured_output(DocEvalScore)

# Actual Doc Evaluation Node
def evaluate_each_doc(state:State)->State:
    question = state["question"]
    scores:List[float] = []
    reasons:List[str] = []
    good_docs:List[Document] = []

    for doc in state["docs"]:
        res = doc_eval_chain.invoke({"question": question, "chunk": doc.page_content})
        scores.append(res.score)
        reasons.append(res.reason)
        # Chek for good docs where score > Lower threshold
        if res.score > 0.3:
            good_docs.append(doc)

    # CORRECT: If atleast one doc greater than Upper threshold(0.7)
    for score in scores:
        if score > UPPER_TH:
            return{
                "good_docs": good_docs, 
                "verdict":"CORRECT", 
                "verdict_reason": f"Atleast one retrieved chunk scored > {UPPER_TH}."
            }

    # INCORRECT: If all docs less than lower threshold (0.3)
    if len(good_docs) == 0:
        return{
            "good_docs": [],
            "verdict": "INCORRECT",
            "verdict_reason": f"All retrieved chunks scored < {LOWER_TH}."
        }
    
    # AMBIGUOUS: IF all docs in between Lower_thres and Upper thres
    why = "Mixed relevance signals."
    return {
        "good_docs": good_docs,
        "verdict": "AMBIGUOUS",
        "verdict_reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}. {why}",
    }


# ---------------------------------------------------------
# REFINING Node (Decompose -> Filter -> Recompose)
# ---------------------------------------------------------

# -----------------------------
# Sentence-level DECOMPOSER function
# -----------------------------
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

# -----------------------------
# FILTER (LLM judge)
# -----------------------------
class KeepOrDrop(BaseModel):
    keep: bool

filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)

# Actual Refine node function
# -----------------------------
# (CORRECT => internal only)
# (INCORRECT => web only)
# (AMBIGUOUS => internal + web)
# -----------------------------
def refine(state: State) -> State:
    question = state["question"]
    verdict = state["verdict"]

    if verdict == "CORRECT":
        docs_to_use = state["good_docs"]
    elif verdict == "INCORRECT":
        docs_to_use = state["web_docs"]
    else:
        docs_to_use = state["good_docs"] + state["web_docs"]
    
    context = "\n\n".join(d.page_content for d in docs_to_use).strip()

    # 1) DECOMPOSITION: context -> sentence strips
    strips = decompose_to_sentences(context)

    # 2) FILTER: keep only relevant strips
    kept: List[str] = []
    for s in strips:
        if filter_chain.invoke({"question": question, "sentence": s}).keep:
            kept.append(s)

    # 3) RECOMPOSE: glue kept strips back together (internal knowledge)
    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }


# ----------------------------------------------------------
# Generate Node
# ----------------------------------------------------------

#  Prompt to generate final response
answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
        "You are a helpful ML tutor. Answer ONLY using the provided refined bullets.\n"
        "If the bullets are empty or insufficient, say: 'I don't know based on the provided books.'"
        ),
        ("human", "Question: {question}\n\nRefined context:\n{refined_context}")
    ]
)
# LLM with just above written system prompt
answer_chain = (answer_prompt | llm)

# Generate graph node
def generate(state: State)-> State:
    res = answer_chain.invoke({"question": state["question"], "refined_context": state['refined_context']})
    return {"answer": res.content}



# ------------------------------------------------------------
# Rewrite Query Node
# ------------------------------------------------------------
class WebQuery(BaseModel):
    query:str

# Rewrite Query Prompt
rewrite_query_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a Web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short 6-14 words.\n"
            "- If a question implies recency (e.g., recent/latest/last week/last month), add a constrant like (last 30 days).\n"
            "- Do not answer the question.\n"
            "- Return a json with single key: query"
        ),
        ("human", "Question: {question}")
    ]
)
rewrite_query_chain = rewrite_query_prompt | llm.with_structured_output(WebQuery)

# rewrite query graph node.
def rewrite_query(state:State)-> State:
    res = rewrite_query_chain.invoke({"question": state["question"]})
    return {"web_query": res.query}


# ------------------------------------------------------------
# Web Search Node: Using generated Web Query
# ------------------------------------------------------------
tavily_search = TavilySearch(max=5)

def web_search(state:State)-> State:
    q = state["web_query"] or state["question"]
    tavily_response = tavily_search.invoke({"query": q})
    search_results = tavily_response.get("results", [])
    # print("result... ", results)
    
    web_docs : List[Document] = []
    for item in search_results:
        url = item.get("url")
        title = item.get("title")
        content = item.get("content")
        text = f"Title: {title}\n URL: {url}\n Content:\n {content}"
        web_docs.append(Document(page_content=text, metadata={"url":url, "title":title}))
    return {"web_docs": web_docs}


# ------------------------------------------------------------
# Router Node: 
# CORRECT => refine
# INCORRECT / AMBIGUOUS => rewrite -> web_search -> refine -> generate
# ------------------------------------------------------------
def route_after_evaluation(state:State):
    verdict = state["verdict"]
    if verdict == "CORRECT":
        return "refine"
    else:
        return "rewrite_query"

# ------------------------------------------------------------
# Build graph
# ------------------------------------------------------------
builder = StateGraph(State)

builder.add_node("retrieve", retrieve)
builder.add_node("evaluate_each_doc", evaluate_each_doc)
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("web_search", web_search)
builder.add_node("refine", refine)
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "evaluate_each_doc")
builder.add_conditional_edges(
    "evaluate_each_doc",
    route_after_evaluation, 
    {
        "refine": "refine", 
        "rewrite_query":"rewrite_query"
    }
)

builder.add_edge("rewrite_query", "web_search")
builder.add_edge("web_search", "refine")
builder.add_edge("refine", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

# -------------------------------------------------------------
# Invoke Graph
# -------------------------------------------------------------
# question = "Explain middleware in node.js"
# question = "Batch normalization vs layer normalization"
question = "how to handle cors issue in java"
response = graph.invoke({
     "question": question,
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "verdict_reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_query": "",
        "web_docs": [],
        "answer": "",
})

print("VERDICT:", response["verdict"])
print("REASON:", response["verdict_reason"])
print("WEB_QUERY:", response["web_query"])
print("\nOUTPUT:\n", response["answer"])