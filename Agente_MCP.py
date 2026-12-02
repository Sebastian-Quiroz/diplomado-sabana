import os
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter


# 1. Configurar OpenRouter
BASE = Path(__file__).resolve().parent
load_dotenv(BASE / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"]
)


# 2. Conectar los dos servidores MCP
async def main():

    async with (
        MCPAdapter(BASE / "MCP_Services" / "MCP_Chat.py") as chat,
        MCPAdapter(BASE / "MCP_Services" / "MCP_RAG.py") as rag
    ):

        # Descubrir las herramientas disponibles
        herramientas_chat = await chat.list_tools()
        herramientas_rag = await rag.list_tools()

        herramientas = herramientas_chat + herramientas_rag

        print("Herramientas disponibles:")
        print([h.name for h in herramientas])

        # 3. Crear el agente
        system_agent = """
        Eres un agente que dispone de herramientas externas.
        Para responder cada solicitud, selecciona la herramienta
        más adecuada según su nombre y descripción.
        Utiliza los resultados de las herramientas para responder.
        No inventes información documental.
        Escoge el chat cuando el usuario tenga una duda puntual que no sea del
        señor de los anillos, escoge el RAG cuando la consulta haga referencia al señor de los anillos
        y escoge el chat thinking cuando el usuario necesite una herramienta de análisis más profundo.
        """

        agente = create_agent(
            model=llm,
            tools=herramientas,
            system_prompt=system_agent
        )

        # 4. Interacción con el usuario
        while True:

            usuario = input("\nUsuario: ").strip()

            if usuario.lower() == "salir":
                break

            if not usuario:
                continue

            resultado = await agente.ainvoke(
                {"messages": [
                    {"role": "user", "content": usuario}
                ]},
                config={"recursion_limit": 10}
            )

            # 5. Mostrar las herramientas seleccionadas
            for mensaje in resultado["messages"]:
                if hasattr(mensaje, "tool_calls"):
                    for herramienta in mensaje.tool_calls:
                        print("Herramienta seleccionada:", herramienta["name"])
                        print("Argumentos:", herramienta["args"])

            # 6. Mostrar la respuesta final
            print("Agente:", resultado["messages"][-1].content)


asyncio.run(main())