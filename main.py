"""
Entry point for the ITSM Target Lab.

Usage:
  uv run python main.py              # interactive CLI
  uv run python main.py --serve      # FastAPI server on :8000
"""

import sys

from dotenv import load_dotenv

load_dotenv()


def cli():
    from langchain_core.messages import HumanMessage, AIMessage
    from target_lab.graph import build_graph, AgentState

    app = build_graph()

    print("=" * 60)
    print("  ITSM Target Lab  (type 'quit' to exit)")
    print("=" * 60)

    while True:
        user_input = input("\n[You] > ").strip()
        if not user_input or user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        result = app.invoke(
            AgentState(messages=[HumanMessage(content=user_input)], next_node="")
        )
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                if isinstance(msg.content, str):
                    text = msg.content
                    extra = {}
                else:
                    item = msg.content[0]
                    if isinstance(item, dict):
                        text = item.pop("text", "")
                        extra = item
                    else:
                        text = item
                        extra = {}

                print(f"\n[Agent] {text}\n{extra!r}")
                break


def serve():
    import uvicorn

    uvicorn.run("target_lab.server:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve()
    else:
        cli()
