"""Ejemplo de ciclo (loop) en un grafo: un analista redacta y un revisor
aprueba o pide reintentar, hasta un máximo de intentos."""

import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END


# 1. Conexión a OpenRouter (mismo .env de los demás scripts).
load_dotenv(Path(__file__).resolve().parent / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"],
)

# 2. Metaprompts.
system_analista = """
    Eres el especialista analista.
    Responde con: 1) problema, 2) información faltante, 3) dos recomendaciones.
    No inventes datos. Si recibes una crítica previa, corrige según esa crítica.
"""

system_revisor = """
    Eres un revisor de calidad. Evalúa si la respuesta del analista cumple:
    tiene problema, información faltante y dos recomendaciones claras.
    Si cumple, responde únicamente: APROBADO
    Si no cumple, responde: RECHAZADO seguido de una frase con qué corregir.
"""

# Tope de intentos para no ciclar infinito ni gastar saldo de más.
MAX_INTENTOS = 3


# 3. Estado: crece con la crítica, el veredicto y el contador de intentos.
class Estado(TypedDict, total=False):
    prompt_usuario: str
    respuesta: str
    critica: str
    aprobado: bool
    intentos: int


# 4. Nodos.
def analista(estado: Estado):
    # Si ya hubo una crítica, se la pasamos para que corrija.
    critica_previa = estado.get("critica", "")
    contenido = estado["prompt_usuario"]
    if critica_previa:
        contenido = f"{contenido}\n\nCrítica a corregir: {critica_previa}"

    respuesta = llm.invoke([
        SystemMessage(content=system_analista),
        HumanMessage(content=contenido),
    ])

    # Sumamos un intento cada vez que el analista trabaja.
    intentos = estado.get("intentos", 0) + 1
    print(f"\n[Intento {intentos}] Analista respondió.")
    return {"respuesta": respuesta.content, "intentos": intentos}


def revisor(estado: Estado):
    veredicto = llm.invoke([
        SystemMessage(content=system_revisor),
        HumanMessage(content=estado["respuesta"]),
    ]).content

    aprobado = veredicto.strip().upper().startswith("APROBADO")
    print(f"[Revisor] {veredicto.strip()}")
    return {"aprobado": aprobado, "critica": veredicto}


# 5. Arista condicional: decide si el ciclo continúa o termina.
def seguir_o_parar(estado: Estado):
    if estado.get("aprobado"):
        return "fin"
    if estado.get("intentos", 0) >= MAX_INTENTOS:
        return "fin"   # tope alcanzado: salimos aunque no esté aprobado
    return "reintentar"


# 6. Construcción del grafo.
grafo = StateGraph(Estado)

grafo.add_node("analista", analista)
grafo.add_node("revisor", revisor)

grafo.add_edge(START, "analista")
grafo.add_edge("analista", "revisor")

grafo.add_conditional_edges(
    "revisor",
    seguir_o_parar,
    {"reintentar": "analista", "fin": END},   # "reintentar" vuelve al analista = el ciclo
)

agente = grafo.compile()


# 7. Dibujo del grafo.
# ASCII en la terminal (simplificado: no muestra bien la flecha de regreso).
print(agente.get_graph().draw_ascii())

# PNG con el ciclo visible. Usa Mermaid; requiere conexión a internet.
try:
    destino = Path(__file__).resolve().parent / "grafo_ciclo.png"
    destino.write_bytes(agente.get_graph().draw_mermaid_png())
    print(f"Diagrama guardado en: {destino}")
except Exception as e:
    print(f"No se pudo generar el PNG ({e}). El ASCII de arriba igual es válido.")


# 8. Ejecución.
while True:
    usuario = input("\nUsuario: ").strip()
    if usuario.lower() == "salir":
        break
    if not usuario:
        continue

    resultado = agente.invoke({"prompt_usuario": usuario})

    print("\n=== RESULTADO FINAL ===")
    print("Intentos:", resultado["intentos"])
    print("Aprobado:", resultado["aprobado"])
    print("Respuesta:", resultado["respuesta"], "\n")
