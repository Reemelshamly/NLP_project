# Contexta — Student Learning Assistant

Contexta is a student-focused, agentic Retrieval-Augmented Generation (RAG)
assistant. Students can organize course materials into notebooks, ask questions
grounded in those materials, and create study resources such as summaries,
quizzes, and flashcards.

The application uses LangChain-based document/model components and LangGraph
for stateful routing, retrieval feedback, answer evaluation, and human review.
The current interface is a Streamlit application connected directly to the
Python backend.

## Project domain and motivation

**Domain:** Academic learning and revision using a student's own course
materials.

A single-pass RAG system can retrieve irrelevant passages, miss evidence when
a question is complex, or produce unsupported answers. Contexta classifies a
question before retrieval, grades retrieved passages, and refines retrieval
when evidence is insufficient. It evaluates generated answers, can use
evaluation feedback to refine retrieval before regenerating, and pauses for
human approval before releasing document-grounded answers. General study
conversation is routed separately so it does not needlessly search course
documents.

## Current features

- Upload PDF, PPTX, and TXT course files into notebook-specific collections.
- Extract and chunk documents, generate embeddings, and store them in persistent
  ChromaDB collections.
- Ask course questions using notebook-scoped dense retrieval and grounded
  answer generation.
- Route general conversation, simple and complex document questions,
  document-required requests, out-of-scope requests, and unclear questions
  through distinct graph paths.
- Select the source documents to search and preserve that scope during initial
  and retry retrieval.
- Grade retrieval results and repeat rewritten retrieval up to a configurable
  limit when the initial passages are not relevant.
- Evaluate generated answers for faithfulness, relevance, unsupported claims,
  and whether the system should abstain.
- On failed answer evaluation, use its feedback to rewrite the search, retrieve
  and grade fresh evidence, regenerate, and reevaluate up to a configured limit.
- Pause a passing answer at a LangGraph HITL interrupt. The user can approve or
  reject it in the UI, which resumes the same graph thread.
- Create summaries, quizzes, flashcards, document comparisons, and knowledge
  maps from course material.
- Display the route and workflow steps in the Streamlit chat interface.

**Scope note:** The repository includes dense, BM25, hybrid-retrieval, and
reranking components. The current interactive LangGraph path uses
notebook-scoped dense retrieval; BM25, hybrid retrieval, and reranking are
available as separate components and experiments, but are not all wired into
the graph.

## Architecture

```mermaid
flowchart LR
    U[Student] --> UI[Streamlit UI]
    UI --> ING[PDF / PPTX / TXT ingestion]
    ING --> CH[Cleaning and chunking]
    CH --> EMB[Sentence Transformer embeddings]
    EMB --> VS[(Persistent ChromaDB<br/>notebook collections)]
    UI --> G[LangGraph workflow]
    G --> LC[Query classifier and router]
    LC -->|Document question| RET[Notebook-scoped retrieval]
    RET --> GRADE[Relevance grading]
    GRADE -->|Rewrite needed| RW[Rewrite, reretrieve, and re-grade]
    RW -->|Relevant or retry limit reached| GEN[Grounded answer generation]
    RW -->|Still needs rewrite and retries remain| RW
    GRADE -->|Evidence available| GEN
    GEN --> EVAL[Answer evaluation]
    EVAL -->|Passed and no abstention| HITL{{Human approval interrupt}}
    EVAL -->|Fail, retries remain| RETRY[Refine query, retrieve and grade evidence, regenerate]
    RETRY --> EVAL
    EVAL -->|Retry limit reached| ABSTAIN[Abstain]
    ABSTAIN --> UI
    HITL -->|Approve / reject| UI
    LC -->|General conversation| GENERAL[General response]
    LC -->|Unclear / out of scope / no documents| ALT[Clarification or guidance]
    VS -. retrieval .-> RET
```

### LangGraph workflow and state

The interactive application builds its graph in
[`backend/app/graph/build_graph.py`](backend/app/graph/build_graph.py). The
diagram below shows the principal state fields and graph transitions.
Relevance grading can loop through query rewriting and retrieval up to its
retry limit. When answer evaluation fails, its feedback can trigger another
search within the selected sources, followed by regeneration and reevaluation.

```mermaid
flowchart TD
    subgraph S[Shared graph state]
        S1["Input: query, notebook_id, document_summaries, selected_document_names"]
        S2["Routing: query_category, complexity, data_source, documents_available, route"]
        S3["Retrieval: original_query, refined_query, retrieved_chunks, relevant_chunks, irrelevant_chunks, needs_rewrite, retry_count"]
        S4["Answer: answer, answer_evaluation, answer_retry_count"]
        S5["Review/output: approval_status, final_answer, retrieval_path"]
    end

    START([Start]) --> C[Classify query]
    C -->|Simple document question| R[Retrieve top_k]
    C -->|Complex document question| RX[Expanded retrieval]
    C -->|General conversation| GC[Generate general response]
    C -->|No selected documents| DR[Explain documents are required]
    C -->|Out of scope| OS[Out-of-scope response]
    C -->|Unclear| CL[Clarification response]

    R --> G[Grade relevance]
    RX --> G
    G -->|Relevant evidence| A[Generate grounded answer]
    G -->|Needs rewrite| W[Rewrite query, retrieve, grade]
    W -->|Still needs rewrite and retries remain| W
    W -->|Relevant evidence or retry limit reached| A

    A --> E[Evaluate answer]
    E -->|Passed and no abstention| H{{HITL interrupt<br/>checkpointed}}
    E -->|Failed; retries remain| AR["Use evaluation feedback to rewrite, retrieve, grade, and regenerate"]
    AR --> E
    E -->|Retry limit reached| AB[Abstain]

    H -->|Approve| AP[Approved final answer]
    H -->|Reject| RJ[Rejected]
    AP --> END([End])
    RJ --> END
    AB --> END
    GC --> END
    DR --> END
    OS --> END
    CL --> END
```

**State fields:** The graph carries the user's `query`, `notebook_id`,
`document_summaries`, and optional `selected_document_names`; classification
fields (`query_category`, `complexity`, `data_source`, `documents_available`,
and `route`); original/refined queries, retrieved/relevant/irrelevant chunks,
and retrieval retry status; the generated `answer`, `answer_evaluation`, and
answer retry count; and approval/output fields (`approval_status`,
`final_answer`, and `retrieval_path`). LangGraph checkpoints the state using
the thread ID supplied by the UI.

**Design rationale:**

- Classification avoids retrieval for ordinary conversation and directs
  complex questions to a larger initial retrieval set.
- Relevance grading routes insufficient evidence through a bounded
  query-rewrite and retrieval loop.
- Answer evaluation prevents a low-quality answer from proceeding directly to
  approval. Its feedback informs a bounded retrieval-and-regeneration retry.
- The HITL interrupt separates automated evaluation from release of a
  document-grounded answer. Approval resumes the same checkpointed thread;
  rejection does not return the answer as the final answer.
- Explicit route/status fields let the UI explain what the workflow did.

The current graph uses LangGraph's `MemorySaver`. Pending approvals can be
resumed within the running application but are **not durable across a server
restart**. The clarification route currently returns a clarification response;
it does not pause the graph for a clarification interrupt.

## Repository layout

```text
NLP_project/
├── backend/
│   ├── app/
│   │   ├── agents/       # Classifier, graders, rewriter, routing, workflow nodes
│   │   ├── chunking/     # Fixed, recursive, semantic chunkers and comparisons
│   │   ├── embeddings/   # Sentence Transformer embedding wrapper
│   │   ├── evaluation/   # Ingestion, retrieval, generation evaluation/reporting
│   │   ├── generation/   # Answers, evaluation, summaries, quizzes, flashcards
│   │   ├── graph/        # Active LangGraph assembly and HITL checkpointing
│   │   ├── ingestion/    # PDF, PPTX, TXT extraction and metadata
│   │   ├── retrieval/    # Dense, BM25, hybrid, reranking components
│   │   └── vectorstore/  # ChromaDB notebook collections
│   ├── reports/          # Experiment outputs already generated
│   ├── tests/            # Component and workflow tests
│   └── run_*.py          # Demo and experiment entry points
├── data/sample_documents/ # Small original demo corpus
├── frontend/app.py        # Streamlit interface
├── .env.example           # LLM provider configuration template
└── requirements.txt
```

## Setup

### Requirements

- Python environment compatible with the packages in `requirements.txt`
  (Python 3.11 is a practical starting point).
- An API key for the selected LLM provider. The example configuration uses
  Groq.
- Internet access on first use to install packages and download the embedding
  model.

### Install

From the repository root, create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The default Groq provider uses the LangChain Groq integration, which is not
listed separately in the current requirements file. Install it with:

```powershell
python -m pip install langchain-groq
```

For OpenAI, install `langchain-openai`; OpenRouter uses the `openai` client
already listed in `requirements.txt`.

Create a local `.env` file and add your provider key:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace the example value with your key. Do not commit `.env`
or share API keys. For Groq, configure `GROQ_API_KEY`. For another provider,
set `CTX_LLM_PROVIDER` and the corresponding key as documented in
[`.env.example`](.env.example).

### Start the application

```powershell
python -m streamlit run frontend/app.py
```

Open the local URL printed by Streamlit. Create a notebook, upload course
documents, and ask questions in the Chat section. The Sources and Study Tools
sections expose document management and generation features.

### Run the demo corpus

The repository includes two small original TXT lecture handouts for smoke
testing. From the project root:

```powershell
python -m backend.run_sample_demo
```

This demo indexes its dedicated sample collection and exercises retrieval; it
does not require an LLM API key. The first run may download the embedding model.

## Example queries

| Branch | Example |
|---|---|
| Simple document retrieval | “How is lemmatization different from stemming?” |
| Complex / expanded retrieval | “Compare dense retrieval and BM25, and explain what a reranker adds.” |
| General conversation | “What is a good way to study these notes?” |
| Documents required | Ask a course-content question before selecting or uploading documents. |
| Clarification | “Can you explain this?” |
| Out of scope | “What is tomorrow’s weather?” |
| HITL interrupt | Ask a document question that passes answer evaluation, then approve or reject it in the UI. |

Classification is model-generated, so use these as demonstrations rather than
guaranteed exact routes for every model or prompt version.

## Tests and evaluation

Run the backend test suite from the repository root:

```powershell
python -m pytest backend/tests -q
```

The evaluation modules report retrieval metrics such as Precision@K, Recall@K,
F1@K, MRR, and Hit Rate@K, along with answer faithfulness, relevance,
unsupported claims, pass/fail, and abstention decisions. The LangGraph tests
cover conditional routing, iterative query rewriting, evaluation-guided
retrieval and answer retries, selected-source filtering, and HITL pause/resume
for both approval and rejection.

Experiment entry points include `backend/run_chunking_comparison.py`,
`backend/run_embedding_comparison.py`,
`backend/run_dimension_comparison.py`, and
`backend/run_multilingual_retrieval.py`. Existing experiment outputs are under
`backend/reports/`.

### Recorded results

| Experiment | Results | Scope |
|---|---|---|
| Chunking comparison | Fixed-size: **1** chunk, mean length **1,011**; recursive: **8**, mean **151.75**; semantic: **8**, mean **125.50** (processing time **5.3627 s**). | One short 1,011-character sample; comparison is illustrative, not representative of large documents. |
| Embedding model comparison | Similarity gap: multilingual MiniLM **0.7802**, all-MiniLM **0.3402**, multilingual E5 **0.1233**. | Preliminary sentence-pair comparison; not a large retrieval benchmark. |
| Embedding dimensions | 384 dimensions: gap **0.6448**; 128 dimensions: gap **0.3517** with **66.7%** storage reduction. | PCA comparison on 16 synthetic sentence pairs; 384 dimensions had the largest gap. |
| Cross-language retrieval | English→Arabic and Arabic→English: Recall@1, Recall@3, and MRR **1.0000** in both directions. | `paraphrase-multilingual-MiniLM-L12-v2`; six matching pairs and three distractors per direction. |
| Answer generation | Eight cases; average faithfulness and relevance **1.0000**. Phrase-based abstention detection identified both designed abstention cases; the LLM evaluator recommended abstention in **0/8** cases. | Automated LLM evaluation and a separate phrase heuristic; results are not human-verified. |
| Claim-level groundedness | Average score **0.9688**; **7/8** cases passed the 0.8 threshold; **20/21** claims were supported. | Automated LLM-as-judge classification; one unsupported claim was found. |
| End-to-end academic PDF | One PDF produced **23 chunks**. Of six questions, five answerable cases passed evaluation and reached pending approval; the unsupported question took the abstention route. **0 execution errors**. | No human decision was recorded in this run; pending approval is not counted as approval. |

The corresponding experiment records are
[`chunking_report.json`](backend/reports/chunking_report.json),
[`generation_experiment.json`](backend/reports/generation_experiment.json),
[`groundedness_experiment.json`](backend/reports/groundedness_experiment.json),
and [`document_e2e_experiment_20261220_041529.json`](backend/reports/document_e2e_experiment_20261220_041529.json),
with CSV exports for the generation, groundedness, and end-to-end runs. These
results document the tested configurations; small or controlled datasets and
automated judging limit generalization. Route-specific latency and a larger
human-reviewed benchmark remain useful next evaluation steps.

The controlled answer and groundedness experiments used Groq with
`openai/gpt-oss-20b`; their LLM-based judgments are automated and not
human-verified.



### Team contribution matrix

Replace the placeholders with actual names, GitHub usernames, merged PRs, and
contributions before submission. Do not claim contributions that are not
verifiable in the repository history.

| Member | GitHub username | Primary ownership areas | Actual contributions Percentage |
|---|---|---|---|
| Member 1 | https://github.com/Reemelshamly | PDF ingestion, fixed-size chunking, embedding comparison, ChromaDB, dense retrieval, prompts, and query routing | 25% |
| Member 2 | https://github.com/mariam818 | PPTX ingestion, recursive chunking, embedding-dimension experiments, hybrid retrieval, relevance grading, context formatting, and citations | 25% |
| Member 3 | https://github.com/JudyHesham | Text cleaning, semantic chunking, multilingual embeddings, query rewriting/retries, and study-generation features | 25% |
| Member 4 | https://github.com/Salma281 | Metadata/page preservation, chunk and embedding evaluation, notebook-aware retrieval, reranking, generation evaluation, and HITL | 25% |



## Collaboration

Work in feature branches, open pull requests, request a peer review, and run
relevant tests before merging. Suggested commit prefixes:

```text
feat: add document ingestion
fix: handle empty notebook retrieval
test: cover approval resume behavior
docs: describe the LangGraph workflow
```

---

**Project:** Contexta
**Domain:** Student learning and academic assistance
**Core orchestration:** LangGraph
**Interface:** Streamlit
