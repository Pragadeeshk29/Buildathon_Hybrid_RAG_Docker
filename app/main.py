import os
import re
import tempfile
from contextlib import asynccontextmanager
from typing import Any, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question about Spotify or ingested docs")
    top_k: int = Field(default=4, ge=1, le=10)
    use_graph: bool = Field(default=True)
    use_vector: bool = Field(default=True)


class ChatResponse(BaseModel):
    answer: str
    vector_contexts: List[str] = []
    graph_contexts: List[str] = []
    neo4j_connected: bool = False
    faiss_loaded: bool = False


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = Field(default="manual_text")
    extract_graph: bool = Field(default=True)


class HybridRAGService:
    def __init__(self) -> None:
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required in environment / .env")

        self.chat_model_name = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
        self.embedding_model_name = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
        self.faiss_index_path = os.getenv("FAISS_INDEX_PATH", "/app/data/faiss_index").strip()

        self.neo4j_uri = os.getenv("NEO4J_URI", "").strip()
        self.neo4j_username = os.getenv("NEO4J_USERNAME", "neo4j").strip()
        self.neo4j_password = os.getenv("NEO4J_PASSWORD", "").strip()
        self.neo4j_database = os.getenv("NEO4J_DATABASE", "neo4j").strip()

        self.llm = ChatOpenAI(
            model=self.chat_model_name,
            api_key=self.openai_api_key,
            temperature=0.2,
        )
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model_name,
            api_key=self.openai_api_key,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
        )

        self.vectorstore: Optional[FAISS] = None
        self.neo4j_graph: Optional[Neo4jGraph] = None
        self.neo4j_status: str = "not_configured"

        self._init_faiss()
        self._init_neo4j()

    def _init_faiss(self) -> None:
        os.makedirs(os.path.dirname(self.faiss_index_path) or ".", exist_ok=True)
        index_file = os.path.join(self.faiss_index_path, "index.faiss")
        if os.path.exists(index_file):
            try:
                self.vectorstore = FAISS.load_local(
                    self.faiss_index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception as exc:
                print(f"[FAISS] Failed to load existing index at {self.faiss_index_path}: {exc}")
                self.vectorstore = None

    def _init_neo4j(self) -> None:
        if not self.neo4j_uri or not self.neo4j_password:
            self.neo4j_status = "missing_credentials"
            print("[Neo4j] NEO4J_URI or NEO4J_PASSWORD missing; running with FAISS/LLM only.")
            return

        if "your-instance-id" in self.neo4j_uri or "<" in self.neo4j_uri:
            self.neo4j_status = "placeholder_uri"
            print("[Neo4j] Placeholder NEO4J_URI detected; skipping Neo4j connection.")
            return

        try:
            self.neo4j_graph = Neo4jGraph(
                url=self.neo4j_uri,
                username=self.neo4j_username,
                password=self.neo4j_password,
                database=self.neo4j_database,
            )
            self.neo4j_graph.query("RETURN 1 AS ok")
            self.neo4j_status = "connected"
            print(f"[Neo4j] Connected to {self.neo4j_uri} (database={self.neo4j_database})")
        except Exception as exc:
            self.neo4j_graph = None
            self.neo4j_status = f"error: {exc}"
            print(f"[Neo4j] Startup connection warning: {exc}")

    def add_texts(self, texts: List[str], metadatas: List[dict[str, Any]], extract_graph: bool = True) -> int:
        docs = self.splitter.create_documents(texts=texts, metadatas=metadatas)
        if not docs:
            return 0

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(docs, self.embeddings)
        else:
            self.vectorstore.add_documents(docs)

        self.vectorstore.save_local(self.faiss_index_path)

        if extract_graph and self.neo4j_graph is not None:
            for chunk in docs[:5]:
                self._extract_and_store_triples(chunk.page_content, chunk.metadata.get("source", "doc"))

        return len(docs)

    def _extract_and_store_triples(self, text: str, source: str) -> None:
        if self.neo4j_graph is None:
            return

        prompt = (
            "Extract up to 5 factual relationships from the text as lines formatted strictly as:\n"
            "Subject | RELATION_TYPE | Object\n"
            "Use UPPER_SNAKE_CASE for RELATION_TYPE (e.g., CREATED_BY, PART_OF, MENTIONS, RELATES_TO).\n"
            "If no clear relationships exist, output NONE.\n\n"
            f"Text:\n{text[:1500]}"
        )
        try:
            resp = self.llm.invoke([HumanMessage(content=prompt)])
            content = (resp.content or "").strip()
            if not content or content.upper() == "NONE":
                return

            for line in content.splitlines():
                parts = [p.strip() for p in line.split("|")]
                if len(parts) != 3:
                    continue
                subj, rel, obj = parts
                rel = re.sub(r"[^A-Z0-9_]", "_", rel.upper()).strip("_") or "RELATES_TO"
                if not subj or not obj:
                    continue

                cypher = (
                    f"MERGE (a:Entity {{name: $subj}}) "
                    f"SET a.source = $source "
                    f"MERGE (b:Entity {{name: $obj}}) "
                    f"SET b.source = $source "
                    f"MERGE (a)-[r:{rel}]->(b)"
                )
                self.neo4j_graph.query(cypher, params={"subj": subj[:120], "obj": obj[:120], "source": source[:120]})
        except Exception as exc:
            print(f"[Neo4j] Triple extraction/write skipped: {exc}")

    def retrieve_vector(self, query: str, k: int = 4) -> List[str]:
        if self.vectorstore is None:
            return []
        try:
            results = self.vectorstore.similarity_search(query, k=k)
            return [
                f"[{doc.metadata.get('source', 'faiss')}] {doc.page_content}"
                for doc in results
            ]
        except Exception as exc:
            print(f"[FAISS] Search error: {exc}")
            return []

    def retrieve_graph(self, query: str, limit: int = 10) -> List[str]:
        if self.neo4j_graph is None:
            return []

        keywords = [
            w for w in re.findall(r"[A-Za-z0-9_]{3,}", query)
            if w.lower() not in {"what", "who", "where", "when", "which", "how", "about", "the", "and", "for"}
        ][:4]

        try:
            if keywords:
                cypher = (
                    "MATCH (a:Entity)-[r]->(b:Entity) "
                    "WHERE any(kw IN $keywords WHERE toLower(a.name) CONTAINS toLower(kw) OR toLower(b.name) CONTAINS toLower(kw)) "
                    "RETURN a.name AS source, type(r) AS relation, b.name AS target "
                    "LIMIT $limit"
                )
                rows = self.neo4j_graph.query(cypher, params={"keywords": keywords, "limit": limit})
            else:
                cypher = (
                    "MATCH (a:Entity)-[r]->(b:Entity) "
                    "RETURN a.name AS source, type(r) AS relation, b.name AS target "
                    "LIMIT $limit"
                )
                rows = self.neo4j_graph.query(cypher, params={"limit": limit})

            return [f"{row['source']} -[{row['relation']}]-> {row['target']}" for row in rows]
        except Exception as exc:
            print(f"[Neo4j] Retrieval error: {exc}")
            return []

    def ask(self, req: ChatRequest) -> ChatResponse:
        vector_ctx = self.retrieve_vector(req.query, k=req.top_k) if req.use_vector else []
        graph_ctx = self.retrieve_graph(req.query) if req.use_graph else []

        combined_context = []
        if vector_ctx:
            combined_context.append("Vector Context (FAISS):\n" + "\n".join(f"- {c}" for c in vector_ctx))
        if graph_ctx:
            combined_context.append("Graph Context (Neo4j):\n" + "\n".join(f"- {c}" for c in graph_ctx))

        context_block = "\n\n".join(combined_context) if combined_context else "No external context retrieved yet."

        system_msg = SystemMessage(
            content=(
                "You are the Spotify Hybrid RAG AI Assistant. Answer clearly and accurately using the "
                "provided FAISS vector context and Neo4j graph context. If the answer isn't in the context, "
                "say so clearly and give general help where appropriate."
            )
        )
        human_msg = HumanMessage(
            content=f"Context:\n{context_block}\n\nQuestion:\n{req.query}"
        )

        response = self.llm.invoke([system_msg, human_msg])
        return ChatResponse(
            answer=(response.content or "").strip(),
            vector_contexts=vector_ctx,
            graph_contexts=graph_ctx,
            neo4j_connected=self.neo4j_graph is not None,
            faiss_loaded=self.vectorstore is not None,
        )


rag_service: Optional[HybridRAGService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_service
    rag_service = HybridRAGService()
    yield


app = FastAPI(title="Spotify Hybrid RAG AI Assistant", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    if rag_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return {
        "status": "ok",
        "chat_model": rag_service.chat_model_name,
        "embedding_model": rag_service.embedding_model_name,
        "faiss_loaded": rag_service.vectorstore is not None,
        "faiss_index_path": rag_service.faiss_index_path,
        "neo4j_connected": rag_service.neo4j_graph is not None,
        "neo4j_status": rag_service.neo4j_status,
        "neo4j_database": rag_service.neo4j_database,
    }


@app.post("/ingest-text")
def ingest_text(payload: IngestTextRequest) -> dict[str, Any]:
    if rag_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    chunks_added = rag_service.add_texts(
        texts=[payload.text],
        metadatas=[{"source": payload.source}],
        extract_graph=payload.extract_graph,
    )
    return {"status": "ingested", "source": payload.source, "chunks_added": chunks_added}


@app.post("/ingest-pdf")
async def ingest_pdf(file: UploadFile = File(...), extract_graph: bool = True) -> dict[str, Any]:
    if rag_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        texts = [p.page_content for p in pages if p.page_content.strip()]
        metadatas = [
            {"source": file.filename, "page": p.metadata.get("page", idx)}
            for idx, p in enumerate(pages)
            if p.page_content.strip()
        ]
        chunks_added = rag_service.add_texts(texts=texts, metadatas=metadatas, extract_graph=extract_graph)
        return {
            "status": "ingested",
            "filename": file.filename,
            "pages_processed": len(texts),
            "chunks_added": chunks_added,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    if rag_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    try:
        return rag_service.ask(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc