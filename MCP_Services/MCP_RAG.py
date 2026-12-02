
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from mcp.server import MCPServer

BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"]
)

# Abrir la base vectorial existente
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

base_vectorial = Chroma(
    collection_name="documentos_rag",
    embedding_function=embeddings,
    persist_directory=str(BASE / "base_vectorial")
)

# Crear servidor MCP
mcp = MCPServer("RAG")

@mcp.tool()
def consultar_rag(pregunta: str) -> str:
    """
    Consulta información del resumen de El señor de los anillos.
    Útil para preguntas sobre personajes, acontecimientos,
    lugares y contenido del documento.
    """

    documentos = base_vectorial.similarity_search(pregunta, k=3)

    if not documentos:
        return "No se encontró información en los documentos."

    contexto = "\n\n".join(
        doc.page_content for doc in documentos
    )

    respuesta = llm.invoke([
        ("system", "Responde solo con el contexto proporcionado."),
        ("human", f"Contexto: {contexto}\nPregunta: {pregunta}")
    ])

    return respuesta.content


if __name__ == "__main__":
    mcp.run(transport="stdio")
