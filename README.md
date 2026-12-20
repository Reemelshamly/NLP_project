# Contexta: Student Learning Assistant

**Contexta** is an AI-powered student learning assistant for university students. Students can organize lecture notes, textbook excerpts, and other course materials into notebooks, then ask grounded questions, create lecture summaries, generate multiple-choice or true/false quizzes, and make flashcards using Retrieval-Augmented Generation (RAG) and agentic workflows.

The ingestion pipeline uses LangChain's text-splitting utilities, while
**LangGraph** provides stateful agent orchestration, conditional routing,
retrieval evaluation, and iterative answer refinement.

## Project domain

The project focuses on **Student Learning and Academic Assistance**. Its target
users are university students revising their own course materials. The assistant
is designed to explain concepts clearly while grounding answers and study
outputs in documents uploaded by the student.

---

# 1. Project Objectives

Contexta aims to:

- Allow users to create and manage multiple knowledge notebooks.
- Support uploading different document formats, including PDF, PPTX, and TXT.
- Extract, process, and organize document content.
- Implement efficient document chunking and embedding strategies.
- Store and retrieve document representations using a vector database.
- Combine semantic and keyword-based retrieval.
- Improve retrieval quality through reranking.
- Generate accurate, context-grounded answers with citations.
- Implement an agentic workflow using LangGraph.
- Evaluate retrieval and generation quality.
- Generate lecture summaries, multiple-choice and true/false quizzes,
  flashcards, and comparisons across course documents.
- Support human approval before saving generated notes.

# 2. Main Technologies

| Component | Proposed Technology |
|---|---|
| Programming Language | Python |
| RAG Framework | LangChain |
| Agent Orchestration | LangGraph |
| Embedding Models | Sentence Transformers |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Semantic Retrieval | Dense Vector Search |
| Hybrid Retrieval | Dense + BM25 |
| Reranking | Cross-Encoder |
| Language Model | API-based LLM |
| Backend | Modular Python application |
| Frontend | Streamlit UI integrated with the backend |
| Version Control | Git and GitHub |
| Experimentation | Jupyter Notebook |

Technologies may be changed following experiments and team agreement.

# 3. System Architecture

Contexta will be developed through the following pipeline:

1. **Notebook Management:** Create separate knowledge spaces for different topics and projects.
2. **Document Ingestion:** Upload and extract content from supported documents.
3. **Text Processing:** Clean and normalize extracted content.
4. **Chunking:** Divide documents into meaningful text segments.
5. **Embedding Generation:** Convert chunks into vector representations.
6. **Vector Storage:** Store embeddings and document metadata.
7. **Retrieval:** Retrieve relevant content using dense and sparse search.
8. **Reranking:** Reorder retrieved results based on relevance.
9. **Generation:** Generate grounded responses using retrieved context.
10. **Agentic Workflow:** Use LangGraph to coordinate retrieval, evaluation, rewriting, and generation.
11. **Evaluation:** Measure retrieval quality, answer quality, and faithfulness.
12. **Additional Features:** Generate summaries, multiple-choice and true/false
    quizzes, flashcards, comparisons, and saved notes.

# 4. Team Structure and Responsibilities

The project consists of four members. All members are expected to contribute to every major stage of the system.

The division is based on individual technical contributions within shared tasks rather than assigning each member an isolated system component.

## 4.1 Team Members

| Member | Primary Responsibility |
|---|---|
| Member 1 | Document processing and dense retrieval |
| Member 2 | Chunking, embedding experiments, and BM25 |
| Member 3 | Embedding evaluation, hybrid retrieval, and agent grading |
| Member 4 | Metadata, reranking, generation, and answer evaluation |

These are primary ownership areas, not exclusive responsibilities.

## 4.2 Detailed Task Distribution

### Stage 1: Document Ingestion

**Objective:** Extract usable text and metadata from different document formats.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | PDF text extraction | PDF loader implementation |
| Member 2 | PPTX text extraction | Presentation loader implementation |
| Member 3 | TXT extraction and text normalization | Text processing module |
| Member 4 | Metadata extraction and page preservation | Metadata management module |

**Shared responsibilities:**
- Test extraction on different documents.
- Compare extracted content with original documents.
- Identify missing text, encoding issues, and extraction errors.
- Integrate all loaders into a unified ingestion pipeline.

**Must be completed before:** Chunking experiments can be performed on extracted text. Full ingestion integration is required before the complete chunking pipeline is finalized.

### Stage 2: Text Chunking

**Objective:** Divide extracted documents into meaningful segments while preserving context.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | Fixed-size chunking | Fixed-size splitter |
| Member 2 | Recursive character splitting | Recursive splitter |
| Member 3 | Semantic chunking | Semantic splitter |
| Member 4 | Chunking comparison and evaluation | Experimental comparison |

**Shared responsibilities:**
- Test different chunk sizes.
- Experiment with overlap values.
- Compare context preservation.
- Examine whether chunks split sentences or important information.
- Select the most suitable strategy.

**Must be completed before:** Final embedding and vector-storage pipeline integration.

### Stage 3: Embedding Generation

**Objective:** Convert document chunks into meaningful vector representations.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | Compare Sentence Transformer models | Model comparison |
| Member 2 | Experiment with embedding configurations and dimensions | Embedding experiments |
| Member 3 | Test multilingual embedding models | Multilingual evaluation |
| Member 4 | Compare embedding performance and quality | Evaluation report |

**Shared responsibilities:**
- Compare embedding models using the same dataset.
- Examine semantic similarity.
- Evaluate retrieval performance using different embeddings.
- Consider English and multilingual document support.
- Select the embedding model for the integrated system.

**Must be completed before:** The final embedding configuration is used for the shared vector database.

### Stage 4: Vector Database and Storage

**Objective:** Store document chunks, embeddings, and metadata while maintaining notebook isolation.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | ChromaDB setup and integration | Vector database implementation |
| Member 2 | Notebook collections and isolation | Collection management |
| Member 3 | Metadata filtering | Filter implementation |
| Member 4 | Persistence and retrieval testing | Storage testing module |

**Shared responsibilities:**
- Test storing and retrieving embeddings.
- Ensure documents belong to the correct notebook.
- Test deletion and updating of documents.
- Verify metadata preservation.
- Ensure persistent storage works across application restarts.

**Must be completed before:** The final retrieval pipeline is integrated.

### Stage 5: Information Retrieval

**Objective:** Retrieve the most relevant document chunks for user queries.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | Dense retrieval | Semantic search implementation |
| Member 2 | BM25 retrieval | Keyword search implementation |
| Member 3 | Hybrid retrieval | Combined retrieval implementation |
| Member 4 | Reranking | Cross-encoder reranking implementation |

**Shared responsibilities:**
- Test all retrieval approaches on the same questions.
- Compare retrieval results.
- Experiment with top-k values.
- Evaluate Precision@K, Recall@K, and MRR.
- Select the best retrieval configuration.

**Must be completed before:** The final retrieval component is connected to the generation pipeline and LangGraph workflow.

### Stage 6: Answer Generation

**Objective:** Generate accurate answers grounded in retrieved document content.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | Prompt engineering | Prompt templates |
| Member 2 | Context construction and management | Context formatting module |
| Member 3 | Citation generation and source references | Citation implementation |
| Member 4 | Hallucination control and answer quality evaluation | Answer evaluation module |

**Shared responsibilities:**
- Test different prompt configurations.
- Ensure answers are grounded in retrieved context.
- Preserve document and page references.
- Handle questions with insufficient supporting information.
- Evaluate answer relevance and faithfulness.

**Must be completed before:** The generation component is integrated into the agentic workflow.

### Stage 7: Agentic RAG Using LangGraph

**Objective:** Build a stateful workflow that evaluates and improves the retrieval and generation process.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | Query classification and routing | Query routing node |
| Member 2 | Retrieval relevance grading | Relevance grader node |
| Member 3 | Query rewriting and retrieval retry logic | Query rewriting node |
| Member 4 | Answer grading and human-in-the-loop approval | Answer evaluator and approval nodes |

**Shared responsibilities:**
- Define the shared LangGraph state.
- Establish node inputs and outputs.
- Implement conditional edges.
- Define retry limits and stopping conditions.
- Integrate retrieval and generation.
- Test the complete workflow.

**Expected workflow:**

User Query → Query Classification → Retrieval → Relevance Grading → Query Rewriting (if necessary) → Answer Generation → Answer Evaluation → Retry (if necessary) → Human Approval (where required) → Final Response.

**Must be completed before:** The agentic Q&A workflow is considered part of the MVP.

### Stage 8: Additional Knowledge Features

These features build on the completed document processing, retrieval, and generation components.

| Member | Assigned Task | Expected Deliverable |
|---|---|---|
| Member 1 | Document summarization | Summarization module |
| Member 2 | Quiz generation | Quiz generation module |
| Member 3 | Flashcard generation | Flashcard generation module |
| Member 4 | Multi-document comparison | Document comparison module |

**Shared responsibilities:**
- Ensure outputs are grounded in uploaded documents.
- Test output accuracy.
- Include source references where appropriate.
- Integrate features with notebook-specific content.

### Stage 9: Evaluation and Final Integration

All four members participate in final evaluation.

| Member | Primary Evaluation Responsibility |
|---|---|
| Member 1 | Document extraction and chunking quality |
| Member 2 | Embedding and storage performance |
| Member 3 | Retrieval performance |
| Member 4 | Generation and agentic workflow performance |

**Shared responsibilities:**
- Build a common evaluation dataset.
- Run end-to-end tests.
- Identify system limitations.
- Compare experimental configurations.
- Fix integration issues.
- Prepare final results and demonstrations.

# 5. Development Order and Dependencies

The following order must be respected because later components depend on earlier implementations.

| Order | Stage | Dependency | Completion Requirement |
|---|---|---|---|
| 1 | Project setup | None | Repository and environment ready |
| 2 | Document ingestion | Project setup | Documents extracted successfully |
| 3 | Chunking | Extracted documents | Chunks preserve useful context |
| 4 | Embeddings | Chunking | Embeddings generated successfully |
| 5 | Vector storage | Embeddings and metadata | Chunks stored and retrieved correctly |
| 6 | Retrieval | Vector storage | Dense and BM25 retrieval working |
| 7 | Reranking | Initial retrieval | Relevant results ranked effectively |
| 8 | Generation | Retrieval and reranking | Grounded answers with citations |
| 9 | Agentic RAG | Retrieval and generation | LangGraph workflow working |
| 10 | Additional features | Stable RAG pipeline | Additional outputs generated |
| 11 | Evaluation | Integrated system | Metrics and results documented |
| 12 | Final integration | All required modules | Complete working application |

**Important:** Some activities can run in parallel. For example, PPTX extraction and PDF extraction can be developed simultaneously. However, the integrated output of one stage must satisfy its completion criteria before it becomes a dependency for the next stage.

# 6. Development Phases and Milestones

## Phase 1: Project Foundation

Tasks:
- Create GitHub repository.
- Configure branches and collaborators.
- Establish project folder structure.
- Set up Python environment.
- Install and document dependencies.
- Agree on coding conventions.

**Milestone:** All members can run the project locally.

## Phase 2: Document Processing

Tasks:
- Implement document loaders.
- Extract text and metadata.
- Clean and normalize text.
- Implement chunking strategies.
- Compare chunking configurations.

**Milestone:** Supported documents can be processed into structured chunks.

## Phase 3: Embeddings and Storage

Tasks:
- Compare embedding models.
- Generate embeddings.
- Configure ChromaDB.
- Implement notebook-specific collections.
- Test persistence and metadata filtering.

**Milestone:** Document chunks are stored and searchable.

## Phase 4: Retrieval and Generation

Tasks:
- Implement dense retrieval.
- Implement BM25.
- Integrate hybrid retrieval.
- Implement reranking.
- Build context formatting.
- Generate cited answers.

**Milestone:** Working baseline RAG system.

## Phase 5: Agentic Workflow

Tasks:
- Implement LangGraph state.
- Create routing nodes.
- Implement relevance grading.
- Implement query rewriting.
- Implement answer evaluation.
- Add conditional retries.
- Add human approval checkpoints.

**Milestone:** Agentic RAG workflow successfully handles user questions.

## Phase 6: Advanced Features

Tasks:
- Summarization.
- Quiz generation.
- Flashcards.
- Multi-document comparison.
- Saved notes and human approval.

**Milestone:** Core knowledge assistant features are available.

## Phase 7: Evaluation and Application Integration

Tasks:
- Build evaluation datasets.
- Measure retrieval quality.
- Evaluate answer faithfulness and relevance.
- Conduct end-to-end testing.
- Integrate the backend with the frontend.
- Fix bugs and prepare the final demonstration.

**Milestone:** Complete Contexta application.

# 7. GitHub Collaboration Workflow

## Branch Structure

- `main`: Stable and tested versions.
- `develop`: Shared development and integration branch.
- `feature/*`: Individual task implementations.
- `fix/*`: Bug fixes.

Example:

```text
main
  |
  └── develop
        |
        ├── feature/pdf-extraction
        ├── feature/pptx-extraction
        ├── feature/semantic-chunking
        ├── feature/embeddings
        ├── feature/bm25
        ├── feature/hybrid-retrieval
        └── feature/langgraph-workflow
```

## Contribution Rules

1. Every member works on their own feature branch.
2. Branches should be created from the latest `develop`.
3. Every implementation must be committed to GitHub.
4. Every feature must have a pull request.
5. At least one other member must review each pull request.
6. Code must be tested before merging.
7. Integration must happen through `develop`.
8. Only stable, tested versions should be merged into `main`.

## Commit Message Convention

Use clear commit messages:

```text
feat: add PDF extraction
feat: implement semantic chunking
feat: add BM25 retrieval
fix: resolve metadata filtering issue
test: add retrieval evaluation tests
docs: update architecture documentation
```

# 8. Shared Development Rules

To avoid integration problems, all members must follow these rules.

### Common Interfaces

Before implementing a component, agree on:
- Input format.
- Output format.
- Function names.
- Required metadata.
- Error handling.
- Dependencies on other components.

### Reproducible Experiments

All experiments should:
- Use documented datasets.
- Record model names and versions.
- Record parameters and configurations.
- Use consistent evaluation questions.
- Save experimental results.
- Explain the reason behind the selected approach.

### Code Quality

- Use meaningful function and variable names.
- Write reusable functions.
- Avoid duplicated implementations.
- Add appropriate error handling.
- Include docstrings for important functions.
- Write unit tests for critical components.

### Equal Contribution

Every member must:
- Implement technical components.
- Participate in experiments.
- Review other members' code.
- Participate in integration.
- Understand the complete pipeline.
- Contribute to final evaluation.

Task ownership does not mean exclusive responsibility.

# 9. Definition of Done

A task is considered complete only when:

- Its implementation is working.
- Its expected inputs and outputs are documented.
- Relevant tests pass.
- Its results are reproducible.
- Its code has been reviewed.
- Its pull request is merged into `develop`.
- Its integration with dependent components is verified.

A task is not complete simply because code has been written.

# 10. Proposed Project Structure

```text
Contexta/
│
├── backend/
│   ├── app/
│   │   ├── ingestion/
│   │   ├── chunking/
│   │   ├── embeddings/
│   │   ├── vectorstore/
│   │   ├── retrieval/
│   │   ├── generation/
│   │   ├── agents/
│   │   ├── evaluation/
│   │   └── api/
│   │
│   └── tests/
│
├── frontend/
│
├── notebooks/
│   ├── 01_document_ingestion.ipynb
│   ├── 02_chunking_experiments.ipynb
│   ├── 03_embedding_experiments.ipynb
│   ├── 04_retrieval_experiments.ipynb
│   └── 05_rag_evaluation.ipynb
│
├── data/
│   └── sample_documents/
│
├── docs/
│   ├── architecture.md
│   ├── development_plan.md
│   └── evaluation.md
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

# 11. Final Expected Outcome

By the end of development, Contexta should provide:

1. Notebook creation and management.
2. Multi-format document uploading.
3. Document extraction and processing.
4. Configurable chunking and embedding.
5. Persistent vector storage.
6. Hybrid retrieval with reranking.
7. Grounded question answering with citations.
8. Stateful Agentic RAG using LangGraph.
9. Retrieval and answer evaluation.
10. Lecture summaries, multiple-choice and true/false quizzes, flashcards, and
    document comparisons.
11. Human-in-the-loop approval for saved notes.
12. A complete user interface integrated with the backend.

---

**Project Name:** Contexta  
**Project Type:** Natural Language Processing / Agentic RAG  
**Team Size:** 4 Members  
**Primary Frameworks:** LangChain and LangGraph  
**Development Approach:** Collaborative, modular, experiment-driven development

**Core Principle:** Every member contributes to the technical development of Contexta. Individual responsibilities are distributed across tasks, while implementation, integration, testing, and evaluation remain shared team responsibilities.

## Streamlit interface

The Streamlit app connects directly to the Python backend. Uploaded PDF, PPTX,
and TXT files are extracted, chunked, embedded, and stored in the notebook's
persistent ChromaDB collection. Question answering uses the LangGraph workflow.
The Study Tools tab exposes document summaries, multiple-choice and
true/false quizzes, flashcards, and comparisons using indexed course content.
Notebook and conversation lists are still held in Streamlit session state, and
the app does not expose a FastAPI service or a React frontend.

### Chat routing

The LangGraph classifier identifies query intent, complexity, and required data
source before choosing a route:

- **General conversation** (for example, “How can you help me study?”) goes to
  the assistant without document retrieval.
- **Simple document questions** retrieve the normal number of course passages.
- **Complex document questions** such as comparisons use an expanded retrieval
  limit before the relevance and answer-quality checks.
- **Document questions with no selected sources** ask the user to select or
  upload course materials instead of attempting retrieval.
- **Out-of-scope** and **unclear** questions receive separate responses.

The chat shows the selected route, query complexity, data source, and workflow
steps. General conversation remains available without selected documents;
course-content answers require selected materials.

When an answer passes evaluation, LangGraph pauses at a human-approval
`interrupt()` checkpoint. The chat identifies the paused state and offers
**Approve & resume** or **Reject & resume**; rejection discards the answer.
The current checkpointer is in-memory, so a pending approval will not survive
a server restart.

### Repeatable sample-corpus demo

`data/sample_documents/` contains two original TXT lecture-note handouts
covering NLP foundations and RAG retrieval/evaluation. They were written for
this project and contain no third-party excerpts. This small corpus is for
demonstration, not a representative evaluation benchmark.

From the project root, run:

```bash
python -m backend.run_sample_demo
```

The script recreates only the dedicated `contexta_sample_demo` collection in
`backend/data/sample_demo_chroma/`, indexes both notes, checks the stored chunk
count, and runs a retrieval query. It does not require an LLM API key. The
first run may download the configured sentence-transformer model.

To demo the UI, start Streamlit, create a notebook, and upload the two TXT files
from `data/sample_documents/`. Try these route examples:

- Document retrieval: “How is lemmatization different from stemming?”
- Complex document question: “Compare dense retrieval and BM25, and explain
  what a reranker adds.”
- General conversation: “What is a good way to study these notes?”
- Clarification: “Can you explain this?”
- Out of scope: “What is tomorrow’s weather?”

For the HITL demonstration, ask a document question that passes answer
evaluation. The UI pauses for approval; approve or reject to resume the graph.

Install the project requirements, then run from the project root:

```bash
python -m streamlit run frontend/app.py
```

Set the API key for the selected provider in the environment or a local `.env`
file: `GROQ_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY`. Groq remains
the default primary provider. To fall back to OpenRouter when Groq returns a
rate-limit error, set `CTX_LLM_FALLBACK_PROVIDER=openrouter` and provide
`OPENROUTER_API_KEY`. The fallback uses `CTX_LLM_MODEL` by default; override it
with `CTX_LLM_FALLBACK_MODEL` if needed. Alternatively, set
`CTX_LLM_PROVIDER=openrouter` to use OpenRouter as the primary provider.
Document ingestion itself does not require an LLM key.