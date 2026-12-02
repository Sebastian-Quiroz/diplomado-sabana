"""Agente ReAct construido a mano.

A diferencia de IntroAgentes.py (donde TÚ defines el orden de los pasos con if),
aquí el MODELO decide qué herramienta usar, en qué orden y cuántas veces.

El ciclo es: modelo -> ¿pidió herramienta? -> ejecutarla -> volver al modelo ...
hasta que el modelo responde sin pedir más herramientas.

Reutiliza los servicios existentes vía subprocess (Opción A): no modifica
leer_csv.py, analizar_solicitudes.py ni IntroAgentes.py.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

import os


# 1. Rutas y conexión (igual que en IntroAgentes.py).
BASE = Path(__file__).resolve().parent
LEER = BASE / "IntroServicios" / "leer_csv.py"
ANALIZAR = BASE / "IntroServicios" / "analizar_solicitudes.py"
CSV = BASE / "data" / "solicitudes.csv"

load_dotenv(BASE / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"],
)


# 2. Herramientas (tools).
#    El decorador @tool convierte una función normal en algo que el MODELO
#    puede decidir invocar. La descripción (docstring) y los tipos le dicen
#    al modelo qué hace y qué argumentos necesita.

@tool
def leer_csv(codigos: list[str]) -> dict:
    """Lee del CSV las solicitudes indicadas por sus códigos (ej. SOL-014).
    Devuelve las solicitudes encontradas y la lista de no encontradas."""
    proceso = subprocess.run(
        [sys.executable, str(LEER), str(CSV)],
        input=json.dumps({"codigos": codigos}),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proceso.stdout)


@tool
def analizar_solicitudes(solicitudes: list[dict]) -> dict:
    """Calcula prioridad (alta/media/baja) de una lista de solicitudes.
    Cada solicitud debe tener: codigo, impacto, urgencia."""
    proceso = subprocess.run(
        [sys.executable, str(ANALIZAR)],
        input=json.dumps({"solicitudes": solicitudes}),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proceso.stdout)


# Lista de herramientas y un índice para buscarlas por nombre al ejecutarlas.
herramientas = [leer_csv, analizar_solicitudes]
print('herramientas: ', herramientas)
herramientas_por_nombre = {h.name: h for h in herramientas}
print('herramientas_por_nombre',herramientas_por_nombre)

# bind_tools: le "muestra" las herramientas al modelo para que pueda pedirlas.
llm_con_tools = llm.bind_tools(herramientas)
print('\nllm_con_tools',llm_con_tools)


# 3. Estado.
#    Un agente ReAct guarda la CONVERSACIÓN completa (mensajes), porque el
#    modelo necesita recordar qué pidió y qué resultó. add_messages hace que
#    los mensajes nuevos se AGREGUEN a la lista en vez de reemplazarla.
class Estado(TypedDict):
    mensajes: Annotated[list, add_messages]


# 4. Nodos.
def nodo_modelo(estado: Estado):
    """Llama al modelo. Él decidirá si responde o si pide una herramienta."""
    respuesta = llm_con_tools.invoke(estado["mensajes"])
    print('\n\nrespuesta nodo_modelo.content: ',respuesta.content)
    print('\n\nrespuesta nodo_modelo.tool_calls: ', respuesta.tool_calls)
    return {"mensajes": [respuesta]}


def nodo_tools(estado: Estado):
    """Ejecuta las herramientas que el modelo pidió en su último mensaje."""
    ultimo_mensaje = estado["mensajes"][-1]
    salidas = []

    for llamada in ultimo_mensaje.tool_calls:
        herramienta = herramientas_por_nombre[llamada["name"]]
        resultado = herramienta.invoke(llamada["args"])
        # El resultado vuelve como ToolMessage, ligado al id de la llamada.
        salidas.append(ToolMessage(
            content=json.dumps(resultado, ensure_ascii=False),
            tool_call_id=llamada["id"],
        ))

    return {"mensajes": salidas}


# 5. Arista condicional: el corazón del ciclo ReAct.
def hay_que_usar_tools(estado: Estado):
    """Mira el último mensaje del modelo:
    - si pidió herramientas -> vamos al nodo_tools
    - si no -> terminamos (el modelo ya dio respuesta final)."""
    ultimo_mensaje = estado["mensajes"][-1]
    if getattr(ultimo_mensaje, "tool_calls", None):
        return "usar_tools"
    return "fin"


# 6. Construcción del grafo.
grafo = StateGraph(Estado)

grafo.add_node("modelo_node", nodo_modelo)
grafo.add_node("tools_node", nodo_tools)

grafo.add_edge(START, "modelo_node")

grafo.add_conditional_edges(
    "modelo_node",
    hay_que_usar_tools,
    {"usar_tools": "tools_node", "fin": END},
)

# Tras ejecutar las tools, SIEMPRE volvemos al modelo. Ese regreso es el ciclo.
grafo.add_edge("tools_node", "modelo_node")

agente = grafo.compile()


# 7. Dibujo del grafo (para ver el ciclo modelo <-> tools).
# ASCII en la terminal.
print(agente.get_graph().draw_ascii())

# PNG con el ciclo visible. Usa Mermaid; requiere conexión a internet.
try:
    destino = BASE / "grafo_react.png"
    destino.write_bytes(agente.get_graph().draw_mermaid_png())
    print(f"Diagrama guardado en: {destino}")
except Exception as e:
    print(f"No se pudo generar el PNG ({e}). El ASCII de arriba igual es válido.")


# 8. Ejecución.
system = SystemMessage(content=(
    "Eres un asistente de solicitudes. Usa las herramientas disponibles "
    "para leer y analizar solicitudes antes de responder. No inventes datos."
))

while True:
    usuario = input("\nUsuario: ").strip()
    if usuario.lower() == "salir":
        break
    if not usuario:
        continue

    # stream: en vez de esperar el resultado final, vemos el estado tras cada nodo.
    # Cada vuelta entrega el ESTADO COMPLETO en ese momento del ciclo.
    print("\n--- Pasos del agente ---")
    estado_final = None
    for estado_actual in agente.stream(
        {"mensajes": [system, HumanMessage(content=usuario)]},
        stream_mode="values",
    ):
        estado_final = estado_actual
        ultimo_mensaje = estado_actual["mensajes"][-1]

        # El modelo pidió una o más herramientas.
        if getattr(ultimo_mensaje, "tool_calls", None):
            for llamada in ultimo_mensaje.tool_calls:
                print(f"[modelo] pide herramienta: {llamada['name']}({llamada['args']})")
        # Resultado devuelto por una herramienta.
        elif ultimo_mensaje.__class__.__name__ == "ToolMessage":
            print(f"[tool] resultado: {ultimo_mensaje.content}")
        # Mensaje de texto del modelo (puede ser la respuesta final).
        elif ultimo_mensaje.__class__.__name__ == "AIMessage" and ultimo_mensaje.content:
            print(f"[modelo] dice: {ultimo_mensaje.content[:80]}...")

    print("\nRespuesta final:", estado_final["mensajes"][-1].content, "\n")
