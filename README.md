# Engineering Calculation Agent

A tool-calling agent that answers engineering calculation questions by choosing
and executing real Python functions instead of guessing numbers from language-model
memory. Built for Factor of Safety, unit conversion, material lookup, and beam
deflection — the kind of arithmetic LLMs are notoriously unreliable at doing
in their heads.

**Live demo:** https://agenttrain-bqczrdvnpddhhrbhkehskg.streamlit.app/

## Why this exists

Ask an LLM "what's the FOS for 5kN on a 100mm² Al 7075-T6 section" directly and
it will often get the arithmetic subtly wrong, especially with unit conversions
chained together. This agent instead has the LLM identify *which* calculation is
needed and *what inputs* to extract from the sentence — then Python does the
actual math, deterministically, every time. This is the core design pattern
behind reliable AI agents: the LLM plans and extracts, tools execute.

## How it works

```
question → LLM (with tool schema) → picks a tool + extracts arguments
         → Python function executes exactly → result returned to LLM
         → LLM may call another tool (chaining) → final grounded answer
```

Multi-step queries are supported natively — e.g. "convert 5kN to lbf, then use
that to calculate FOS on a 0.5 in² section" chains `convert_units` into
`calculate_fos` automatically, without any hardcoded logic for that specific
combination.

## Tools implemented

| Tool | Purpose |
|---|---|
| `calculate_fos` | Factor of Safety = yield strength / (load / area) |
| `convert_units` | Convert between engineering units (force, length, pressure, etc.) via `pint` |
| `lookup_material` | Yield strength, density, elastic modulus for common materials |
| `beam_deflection` | Max deflection for cantilever or simply supported beams under a point load |

## Project structure

```
agent_project/
├── src/
│   ├── tools.py     # calculation functions + tool schema for the LLM
│   └── agent.py     # tool-calling loop (Groq + Anthropic supported)
├── app.py           # Streamlit UI
└── requirements.txt
```

## Setup

Uses [Groq](https://console.groq.com) by default — free tier, no billing required.

```bash
pip install -r requirements.txt
export LLM_PROVIDER=groq
export GROQ_API_KEY=gsk_...        # free key at console.groq.com -> API Keys

python src/agent.py "What's the FOS for a 5kN load on a 100mm² Al 7075-T6 section?"

streamlit run app.py               # or launch the web UI
```

To use Anthropic Claude instead:
```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...
```

## Example

```
Q: What's the FOS for a 5kN load on a 100mm² Al 7075-T6 cross-section?

[lookup_material] {'material_name': 'Al 7075-T6'} ->
  {'yield_strength_mpa': 503, 'density_kg_m3': 2810, 'elastic_modulus_gpa': 71.7}
[calculate_fos] {'load_n': 5000, 'cross_section_area_mm2': 100, 'yield_strength_mpa': 503} ->
  {'applied_stress_mpa': 50.0, 'factor_of_safety': 10.06, 'pass_fail': 'PASS'}

FOS is 10.06, well above the 1.2 threshold — PASS.
```

Note the agent chained two tool calls on its own: it looked up the material's
yield strength before it could calculate the FOS, without being told to do so
explicitly in the question.

## Extending

Add a new material to `MATERIALS` in `tools.py`, or add a new tool by writing
a function + adding its schema to `TOOL_SCHEMA` + registering it in `FUNCTION_MAP`.
No other code changes needed — the agent picks up new tools automatically.
