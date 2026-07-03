"""
Tool-calling engineering agent.

Takes a natural-language engineering question, lets the LLM decide which
tool(s) to call and with what arguments, executes those tools in Python
(so the math is always exact), feeds results back to the LLM, and repeats
until the LLM has enough information to give a final answer. This is the
standard agentic tool-use loop.

Supports two backends via LLM_PROVIDER env var:
  - "groq" (default): free tier, no billing required.
  - "anthropic": requires a funded Anthropic Console account.

Usage:
    export LLM_PROVIDER=groq
    export GROQ_API_KEY=gsk_...
    python src/agent.py "What's the FOS for a 5kN load on a 100mm^2 Al 7075-T6 section?"
"""

import os
import sys
import json

from tools import TOOL_SCHEMA, FUNCTION_MAP

PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = "llama-3.3-70b-versatile"
ANTHROPIC_MODEL = "claude-sonnet-4-6"
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """You are an engineering calculation assistant. You have access to tools \
for factor-of-safety calculations, unit conversion, material property lookup, and beam \
deflection. Rules:
- Always use the tools for any numeric calculation — never compute or estimate numbers yourself.
- If a question requires multiple steps (e.g. convert units, then calculate FOS), call the \
tools in sequence, using the output of one as input to the next.
- If the question is missing information a tool needs, ask for it instead of guessing.
- After getting tool results, give a short, direct answer stating the key number and whether \
it passes any relevant threshold (e.g. FOS >= 1.2).
"""


def get_client():
    if PROVIDER == "groq":
        if not os.environ.get("GROQ_API_KEY"):
            print("Set GROQ_API_KEY environment variable first (free key at console.groq.com).")
            sys.exit(1)
        from groq import Groq
        return "groq", Groq()
    elif PROVIDER == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("Set ANTHROPIC_API_KEY environment variable first.")
            sys.exit(1)
        from anthropic import Anthropic
        return "anthropic", Anthropic()
    else:
        print(f"Unknown LLM_PROVIDER '{PROVIDER}'. Use 'groq' or 'anthropic'.")
        sys.exit(1)


def _anthropic_tool_schema():
    """Convert the OpenAI/Groq-style tool schema into Anthropic's format."""
    tools = []
    for t in TOOL_SCHEMA:
        fn = t["function"]
        tools.append({
            "name": fn["name"],
            "description": fn["description"],
            "input_schema": fn["parameters"],
        })
    return tools


def run_agent(question, provider, client, log=None):
    """
    Run the tool-calling loop. Returns (final_answer_text, trace) where trace
    is a list of {"tool": name, "input": args, "output": result} dicts, in
    call order, for display in the UI.
    """
    trace = []

    if provider == "groq":
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        for _ in range(MAX_TOOL_ROUNDS):
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                tools=TOOL_SCHEMA,
                tool_choice="auto",
                max_tokens=800,
            )
            msg = response.choices[0].message
            if not msg.tool_calls:
                return msg.content, trace

            messages.append({"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls})
            for call in msg.tool_calls:
                fn_name = call.function.name
                args = json.loads(call.function.arguments)
                result = FUNCTION_MAP[fn_name](**args)
                trace.append({"tool": fn_name, "input": args, "output": result})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                })
        return "Stopped after max tool-call rounds without a final answer.", trace

    else:  # anthropic
        anthropic_tools = _anthropic_tool_schema()
        messages = [{"role": "user", "content": question}]
        for _ in range(MAX_TOOL_ROUNDS):
            response = client.messages.create(
                model=ANTHROPIC_MODEL,
                system=SYSTEM_PROMPT,
                max_tokens=800,
                tools=anthropic_tools,
                messages=messages,
            )
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                text_blocks = [b.text for b in response.content if b.type == "text"]
                return "\n".join(text_blocks), trace

            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for tu in tool_uses:
                result = FUNCTION_MAP[tu.name](**tu.input)
                trace.append({"tool": tu.name, "input": tu.input, "output": result})
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": json.dumps(result),
                })
            messages.append({"role": "user", "content": tool_results})
        return "Stopped after max tool-call rounds without a final answer.", trace


def main():
    provider, client = get_client()
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        answer, trace = run_agent(question, provider, client)
        print("\n--- tool calls ---")
        for t in trace:
            print(f"  {t['tool']}({t['input']}) -> {t['output']}")
        print("\n" + answer)
    else:
        print(f"Engineering Agent (provider: {provider}). Type 'exit' to quit.\n")
        while True:
            question = input("Q: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            answer, trace = run_agent(question, provider, client)
            for t in trace:
                print(f"  [{t['tool']}] {t['input']} -> {t['output']}")
            print("\n" + answer + "\n")


if __name__ == "__main__":
    main()
