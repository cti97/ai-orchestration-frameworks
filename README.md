# AI Orchestration Frameworks: A Sourced Field Guide

**Choosing between LangChain, LangGraph, CrewAI, AutoGen, Microsoft Agent Framework and Google ADK —
and being able to tell which claims are established, which are unverified, and which are
already stale.**

*By [Catalin Istratoiu](https://linkedin.com/in/catalin-istratoiu) · first published October
2026 · every claim verified or flagged as of 2026-12-07*


---

## Why this document exists

Most framework comparisons are written once and quietly rot. Version numbers drift, APIs
move, and a project can stop shipping for a year while the article recommending it stays
up. That is not hypothetical here: **one of the framework families below has been archived —
read-only, no security fixes, period — and part of another was archived in June 2026** —
which is the first thing this document tells you, before any comparison. And within a month
of the last verification pass, the recommended successor ecosystem suffered a supply-chain
compromise: two versions of Microsoft's `agent-framework` package on PyPI were credential-stealing
fakes. Both were pulled within about a day; 1.26.0 was never affected. See §4d.

So the organising rule here is provenance. Every version number is pinned to a registry and
dated. Every API claim traces to official documentation. And **§7 lists each claim I could
not confirm, in numbered form — including the fact that none of the code below was
executed.** A comparison that cannot tell you where its own edges are is not one you can
build on.

**Who this is for:** engineers and technical leads choosing an agent framework for real
work — and anyone whose knowledge of these libraries came from a tutorial written before
late 2025, which is most people.

**If you read only one section, read §1:** the question "who owns the control flow — the
model, or you?" predicts nearly every practical difference between these frameworks.

**This document decays.** Versions and API names in this space churn weekly. Re-check the
version table and §4 before pinning anything to it.

---

**Purpose.** Understand LangChain, LangGraph, CrewAI, AutoGen, Microsoft Agent Framework and
Google ADK well enough to pick one and build a multi-step, tool-calling agent that does real
work.

**Three findings change the decision before any other comparison matters:**

1. **AutoGen is archived.** Microsoft has archived the `microsoft/autogen` repository:
   read-only, and explicitly **no bug fixes, security fixes, or support of any kind**. The
   last Python release was **0.7.5 on 2025-09-30**, and the archival banner commit landed
   2026-10-16. Its successor, **Microsoft Agent Framework (MAF)**, hit **1.0 GA on
   2026-04-03** and is at **1.26.0** — but note the supply-chain incident: on 2026-11-17,
   two unauthorized `agent-framework` releases (1.26.1, 1.26.2) carrying credential-stealing
   code appeared on PyPI and were removed. **Pin `agent-framework==1.26.0`.** See §4d.
2. **The LangChain ecosystem consolidated hard.** `langchain-community` was **archived on
   2026-06-24** and is being sunset. Everything legacy now lives in `langchain-classic`.
   Any tutorial older than late 2025 is probably wrong. See §4a.
3. **Google now ships a first-party framework too.** Its **Agent Development Kit (ADK)** hit
   1.0 in May 2025 and 2.0 in May 2026 (current: **2.16.0**, 2026-12-03) — Apache-2.0,
   Gemini-first but model-agnostic, with both an LLM-agent mode and a graph-based `Workflow`
   runtime. The Microsoft-vs-open-source framing is no longer the whole story; see §4e.

Meanwhile LangChain 1.5.2, LangGraph 1.2.25, CrewAI 1.15.50 and Google ADK 2.16.0 were all
published within three weeks of this document's date. That contrast — four projects shipping
weekly, one that is archived and unsupported — is the most decision-relevant fact here:

| Package | Version | Released | Role | Health |
|---|---|---|---|---|
| `langchain` | **1.5.2** | 2026-11-18 | agent harness | active — **Python 3.11+** |
| `langchain-core` | **1.9.2** | 2026-12-07 | base abstractions | active — Python 3.11+ |
| `langgraph` | **1.2.25** | 2026-12-01 | graph runtime | active — Python 3.10+ |
| `crewai` | **1.15.50** | 2026-12-04 | roles / tasks / flows | active — Python 3.10–3.13 |
| `google-adk` | **2.16.0** | 2026-12-03 | Google's first-party framework | active — Python 3.11+ (PyPI); docs say 3.10+ — see §4e |
| `agent-framework` (MAF) | **1.26.0** | 2026-11-12 | Microsoft successor | active, LTS — **Python 3.11+** — **pin this version**, see §4d |
| `langchain-classic` | 1.1.0 | 2026-11-23 | legacy compat shim | maintenance — Python 3.11+ since 1.1.0 |
| `langchain-community` | 0.4.2 | 2026-05-22 | integrations | **archived 2026-06-24** |
| `autogen-agentchat` | **0.7.5** | 2025-09-30 | AutoGen AgentChat | **archived — no fixes, no support** |
| `pyautogen` | 0.10.0 | 2025-07-15 | thin proxy; **do not use** | disclaimed by Microsoft |

---

## 1. The one idea that makes the comparison tractable

All of these frameworks implement the same core loop:

> **call the model → the model asks for a tool → run the tool → feed the result back → repeat until the model stops asking.**

Every framework here is a different answer to one question:

> **Who owns the control flow — the model, or you?**

That single axis explains nearly every practical difference:

- **Model owns the flow** (LangChain agents, CrewAI Crews, AutoGen/MAF teams, Google ADK
  `Agent`s). You write a prompt and hand over a toolset. Fewer lines, less deterministic,
  harder to constrain. The model decides which tool next, and when to stop.
- **You own the flow** (LangGraph, CrewAI Flows, Google ADK `Workflow`s). You write the
  edges. More code, but the
  path is inspectable, resumable, and testable — you can point at the exact line that
  decided to do the wrong thing.

The second-order differences (tool decorators, state schemas, persistence) are mostly
cosmetic once you see which side of that line a framework sits on. **Most real production
systems end up on the "you own the flow" side**, using the model-owned mode only inside
individual steps. That is why LangChain v1 now ships `create_agent` *built on* LangGraph, why
CrewAI's own quickstart now positions **Flows**, not Crews, as the recommended way to
structure production apps — and why Google's ADK ships both an `Agent` (model-driven) and a
`Workflow` (graph-driven) API in the same package rather than picking a side.

A useful analogy: these frameworks are to LLM workflows roughly what Airflow is to data
pipelines — but with a non-deterministic, tool-choosing component embedded inside a step.
The orchestration is ordinary software engineering; the LLM is the unreliable part you wrap
in structure.

---

## 2. The reference agent (used in every example)

To compare fairly, all examples below build the **same** small but genuinely multi-step,
tool-calling agent. It is deliberately boring and has a real side effect:

**Task:** *"Find what our notes say about the topic, then save a brief."*

| Tool | Signature | Kind | Why it's here |
|---|---|---|---|
| `search_notes` | `(query: str) -> str` | read, idempotent | retrieval step |
| `read_note` | `(path: str) -> str` | read, idempotent | second retrieval step |
| `save_brief` | `(title: str, body: str) -> str` | **write, irreversible** | the dangerous one |

The shape matters more than the domain. It forces three things every real agent needs:

1. **Multiple dependent steps** — you cannot write the brief before searching.
2. **A tool that must not run unsupervised** — `save_brief` overwrites a file. This is the
   natural place for a human-approval gate, and where the frameworks differ most visibly.
3. **A place where the loop can go wrong silently** — the model may "summarize" without ever
   calling `search_notes`, and still produce a confident brief. §6 is about catching that.

Swap the LLM for the offline stub in §6 and every example still runs — that is the point of
keeping the tools pure Python.

---

## 3. The comparison table

| Dimension | **LangChain v1** | **LangGraph v1** | **CrewAI** | **AutoGen / MAF** | **Google ADK** |
|---|---|---|---|---|---|
| Core abstraction | agent harness: model + tools + middleware | graph of nodes over shared state | `Agent` (role/goal/backstory) + `Task` → `Crew`; `Flow` for control | AutoGen: `AssistantAgent` + `Team`. MAF: `Agent` + workflow builders | `Agent` (LLM) + graph-based `Workflow` (2.0) / template workflow agents |
| Who picks the next step | the model, in one loop | **you** — edges + a router function | `Process` (sequential/hierarchical) + agent delegation | group-chat speaker selection / handoffs | the model, or you — both are first-class |
| Unit of composition | one agent | node + edge | agent + task | agent + team/workflow | agent / workflow node |
| Tool definition | `@tool` from `langchain.tools` | any Python function / `@tool` | `@tool` from `crewai.tools`, or `BaseTool` subclass | AutoGen: plain function auto-wrapped. MAF: `@tool` with `Annotated` | plain functions (signature → schema); prebuilt tools, OpenAPI, MCP |
| State | `AgentState.messages`; extend via `state_schema=` (**TypedDict only**) | typed schema + **reducers** (`add_messages`) | task outputs auto-relayed; `context=[...]`; Flows typed | AutoGen: per-agent history + `save_state`. MAF: explicit `AgentSession` | session + state deltas; `Task` API for agent-to-agent delegation |
| Flow control | low — middleware hooks are the lever | **highest** | low in Crews, high in Flows | medium (builders / workflows) | low–medium for agents; high for `Workflow` graphs |
| Human-in-the-loop | `HumanInTheLoopMiddleware` | `interrupt()` + `Command(resume=...)` | `@human_feedback` (Flows, ≥1.8.0) | AutoGen: `UserProxyAgent` (input only). MAF: sessions | tool-confirmation flow (pause/approve before a tool runs) |
| Persistence | `checkpointer` + `thread_id` | checkpointer + `thread_id` | `checkpoint=True`; Flows `@persist` | AutoGen: `save_state`/`load_state`. MAF: sessions | sessions — in-memory, database, or managed (Agent Runtime) |
| Determinism | low–medium | high | low (Crews) / high (Flows) | low–medium | low (agents) / high (workflows) |
| Learning curve | lowest | highest | medium | medium | low–medium |
| **Multi-turn tool loop** | default | default (you wire it) | default | **AutoGen: OFF by default.** MAF: on | default on |
| **Status 2026-12** | 1.5.2, active | 1.2.25, active | 1.15.50, active | **AutoGen archived; MAF 1.26.0 active (pinned)** | 2.16.0, active |

The "multi-turn tool loop" row deserves attention — it is the most common silent failure in
this entire document. **AutoGen's `AssistantAgent` defaults to one tool iteration**, so an
agent that calls a tool and then stops without answering is default behaviour, not a bug.
MAF inverted this: its `Agent` loops by default. Details in §4d.

---

## 4. The reference agent, resolved five ways

> **These snippets were not executed.** They use documented APIs verified against official
> docs on 2026-12-07 (see §8), but the environment they were written in has no framework
> installed and no API key. Treat them as accurate-shape pseudo-code, not a test suite.
> §7 lists the specific symbols I could not independently confirm.

### 4a. LangChain v1 — the low-ceremony default

LangChain v1 (GA Oct 2025) reorganized around one entry point: **`create_agent`**, which the
docs call "the standard way to build agents in LangChain 1.0." It replaces
`AgentExecutor`, `initialize_agent`, and LangGraph's `create_react_agent`.

```python
# pip install -U "langchain[anthropic]"        # or langchain-openai, etc.

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, ModelRetryMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

@tool
def search_notes(query: str) -> str:
    """Search the local notes directory for a topic. Returns matching snippets."""
    return NOTES_INDEX.search(query)          # your real implementation

@tool
def read_note(path: str) -> str:
    """Read one note file by relative path."""
    return (NOTES_DIR / path).read_text()

@tool
def save_brief(title: str, body: str) -> str:
    """Write the final brief to disk. Overwrites an existing brief of the same name."""
    (OUT_DIR / f"{title}.md").write_text(body)
    return f"wrote {title}.md"

agent = create_agent(
    model="your-provider:your-model",         # "provider:model", or an init_chat_model() instance
    tools=[search_notes, read_note, save_brief],
    system_prompt=(
        "You research a topic from the notes and save a brief. "
        "Always search before writing. Never invent facts."
    ),
    middleware=[
        # The approval gate: pause before the irreversible tool.
        HumanInTheLoopMiddleware(interrupt_on={"save_brief": True}),
        ModelRetryMiddleware(max_retries=3),
    ],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "brief-2026-10-12"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Brief me on the orchestration notes."}]},
    config=config,
)
print(result["messages"][-1].content_blocks)
```

**Mental model: "Agent = Model + Harness."** `create_agent` hands you a pre-built harness —
the docs define the harness as "everything around that loop: the prompt, the tools, and any
middleware that shapes the model's behavior." LangChain now provides the *entire* agent loop
itself and delegates only the *runtime* (durable execution, checkpointing, streaming,
interrupts) to LangGraph underneath.

**The defining feature is `middleware`**, which replaced the older
`pre_model_hook`/`post_model_hook`/`state_modifier` approach. Hooks fire at every stage:

| Hook | Fires | Typical use |
|---|---|---|
| `before_agent` | before the agent runs | load memory, validate input |
| `before_model` | before each LLM call | trim/reshape context |
| `wrap_model_call` | around each LLM call | swap model or tools dynamically |
| `wrap_tool_call` | around each tool call | intercept/modify tool execution |
| `after_model` | after each LLM response | validate output, guardrails |
| `after_agent` | when the agent finishes | persist, clean up |

Prebuilt middleware covers the common cases: `PIIMiddleware` (redact/block before the model
sees it), `SummarizationMiddleware`, `HumanInTheLoopMiddleware`, `ModelRetryMiddleware`,
`ToolRetryMiddleware`.

**The ecosystem split that breaks old tutorials.** v1 trimmed the `langchain` namespace to
`agents`, `messages`, `tools`, `chat_models`, `embeddings`. Everything else moved:

- **`langchain-classic`** now holds legacy chains (`LLMChain`, `ConversationChain`),
  retrievers, `langchain.indexes`, `langchain.hub`, `CacheBackedEmbeddings`, and — notably —
  `AgentExecutor`, `initialize_agent`, and `create_react_agent`. Imports become
  `langchain_classic.*`.
- **`langchain-community` is archived** (2026-06-24) and sunset. Install provider packages
  directly (`langchain-openai`, `langchain-ollama`, …) rather than relying on community
  re-exports.

The v1 namespace you should actually use:

```python
from langchain.agents import create_agent      # agent building
from langchain.tools import tool               # tool decorator
from langchain.messages import AIMessage, HumanMessage
from langchain.chat_models import init_chat_model
```

**v1 migration landmines**, all verified: `prompt=` → `system_prompt=`; the streaming node
name `"agent"` → `"model"`; prompted `response_format=(prompt, Schema)` removed (use
`ToolStrategy`/`ProviderStrategy`); pre-bound models are rejected
(`create_agent(model=ChatX().bind_tools([...]), tools=[])` no longer works); `ToolNode`
instances are no longer accepted by `create_agent`; runtime context now goes through
`context=` rather than `config["configurable"]`; `state_schema` must be a **TypedDict**
subclassing `langchain.agents.AgentState` (Pydantic models and dataclasses are out).
`langchain-community` imports are the heavy, dead path — its sdist was ~33 MB.

**A note on LCEL.** Expression chains (`prompt | model | StrOutputParser()`) still work,
still appear in current official docs, and are **not** deprecated. But LCEL is no longer the
headline abstraction for building agents, and the dedicated LCEL/runnables doc pages now
404. Positioning today: use `create_agent` for agents, LCEL/Runnables for custom
deterministic pipelines.

**The 1.5 line and the 1.9 core release are what may bite you first:** LangChain **1.5.0**
(2026-11-11; 1.5.2 is current as of 2026-11-18, adding HITL tool-message source metadata and
warning-filter race fixes) **drops Python 3.10** (now EOL). The floor is **Python 3.11** plus
`langchain-core>=1.8.0`; 3.10 users stay pinned to 1.4.x. It also adds a **model router and
auto-mode middleware** (`ModelRouterMiddleware`, still marked **beta** as of 1.5.2 — "API may
change without notice") — per-step model selection as a first-class feature, which sharpens
the model-portability argument in §5. `langchain-classic` followed suit: **1.1.0**
(2026-11-23) also drops Python 3.10.

**`langchain-core` 1.9.0 (2026-12-03) changed a default you may feel in tests:** every
`BaseMessage` now gets an auto-generated `lc_<uuid4>` `id` when none is set (previously
`id=None`). Message `==` still ignores auto ids, and `model_copy()` keeps the id, but
`repr`/`str`/`model_dump()` now include it, snapshot tests asserting `msg.id is None` will
fail, and `add_messages` replaces instead of appends when the id matches — which is the
point: replayed/edited messages now findable for `RemoveMessage` and forks. Use
`langchain_core.messages.messages_equal_ignoring_ids` (or pass `id=None` explicitly) where a
test needs id-less messages. 1.9.0 also exposes prompt-cache policies in model profiles.

**Also new:** a separate `deepagents` package (`create_deep_agent`) builds on `create_agent`
with planning, filesystem tools, subagents, and memory pre-assembled. `langchain.mcp`
(`MCPAdapter`, needs `langchain[mcp]>=1.4.0`) is explicitly **beta — API may change**.

**Use it when:** you want an agent working today, your flow is "model loops until done," and
you want escape hatches without learning a graph API.

**Where it hurts:** you are not authoring the control flow, so genuinely custom orchestration
means dropping to LangGraph anyway. And because `create_agent` *is* a LangGraph graph, the
debugging story is LangGraph's — you will want the graph mental model regardless.

---

### 4b. LangGraph v1 — the explicit state machine

LangGraph v1's release notes call it "a stability-focused release … the core graph APIs and
execution model are unchanged." The one thing v1 *did* deprecate is `create_react_agent`, in
favor of `langchain.agents.create_agent`. The deprecation is explicit in source:
`@deprecated(..., category=LangGraphDeprecatedSinceV10)` with the message *"create_react_agent
has been moved to `langchain.agents`."* On migration, note the argument rename:
`prompt=` → `system_prompt=`.

Three primitives, and the docs' own summary is the best one: **"nodes do the work, edges
tell what to do next."**

| Primitive | What it is |
|---|---|
| **State** | a shared, typed snapshot (`TypedDict` or Pydantic) |
| **Nodes** | functions: receive state, do work, return an *update* (not the whole state) |
| **Edges** | functions deciding what runs next — static or conditional |

**Reducers are the concept people miss.** Each state key has a reducer deciding how a node's
update merges into the existing value. The default reducer **overwrites**. For accumulating
values, annotate a reducer:

```python
from operator import add
from typing import Annotated
from typing_extensions import TypedDict

class State(TypedDict):
    foo: int
    bar: Annotated[list[str], add]     # appended, not overwritten
```

For messages, use `add_messages`, not `operator.add`: it tracks message IDs and *updates*
existing messages instead of blindly appending, which is what human-in-the-loop edits
require. Forgetting it replaces your message history instead of accumulating it — a classic
bug. `MessagesState` (from `langgraph.graph`) is the prebuilt shorthand, already typed as
`messages: Annotated[list[AnyMessage], add_messages]`.

Two sharp edges worth internalizing now:

- **Merging reducers cannot be cleared by returning empty.** With `bar: Annotated[list, add]`,
  returning `{"bar": []}` merges an empty list into the existing one and keeps everything. To
  actually clear it, wrap the update: `{"bar": Overwrite([])}` (from `langgraph.types`).
- **`Command` adds dynamic edges *in addition to* static ones.** If a node returns
  `Command(goto="x")` *and* you also declared `add_edge(node, "y")`, **both** `x` and `y`
  run. Per node, pick one routing mechanism.

```python
from typing import Literal
from langchain.messages import SystemMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

@tool
def search_notes(query: str) -> str:
    """Search the local notes directory for a topic."""
    return NOTES_INDEX.search(query)

@tool
def read_note(path: str) -> str:
    """Read one note file by relative path."""
    return (NOTES_DIR / path).read_text()

@tool
def save_brief(title: str, body: str) -> str:
    """Write the final brief to disk. Overwrites an existing brief of the same name."""
    (OUT_DIR / f"{title}.md").write_text(body)
    return f"wrote {title}.md"

TOOLS = [search_notes, read_note, save_brief]
SYSTEM = SystemMessage(content="Research from the notes, then save a brief.")

def model_node(state: MessagesState) -> dict:
    response = MODEL.bind_tools(TOOLS).invoke([SYSTEM] + state["messages"])
    return {"messages": [response]}

def route_after_model(state: MessagesState) -> Literal["tools", "await_approval", "__end__"]:
    """YOU decide where execution goes — this function is the whole point of LangGraph."""
    calls = state["messages"][-1].tool_calls
    if not calls:
        return END
    if any(c["name"] == "save_brief" for c in calls):
        return "await_approval"            # gate the irreversible tool
    return "tools"

def approval_node(state: MessagesState) -> Command[Literal["tools", "model"]]:
    """Pause for a human. Resumes when someone sends Command(resume=...)."""
    # NOTE: this node re-runs from the top on resume — keep everything before
    # interrupt() idempotent, and never wrap interrupt() in a bare try/except.
    decision = interrupt({"question": "Save this brief?", "pending": state["messages"][-1]})
    if decision == "approve":
        return Command(goto="tools")
    return Command(update={"messages": [rejection_message()]}, goto="model")

graph = (
    StateGraph(MessagesState)
    .add_node("model", model_node)
    .add_node("tools", ToolNode(TOOLS))        # must be named "tools" for tools_condition
    .add_node("await_approval", approval_node)
    .add_edge(START, "model")
    .add_conditional_edges("model", route_after_model)
    .add_edge("tools", "model")
    .compile(checkpointer=InMemorySaver())     # compile is REQUIRED before use
)

config = {"configurable": {"thread_id": "brief-2026-10-12"}}
result = graph.invoke(
    {"messages": [{"role": "user", "content": "Brief me on the notes."}]}, config
)
# Execution pauses at the interrupt. With plain invoke() the payload surfaces under
# result["__interrupt__"]. A human then resumes:
graph.invoke(Command(resume="approve"), config)
```

**On the prebuilt helpers.** `ToolNode` and `tools_condition` are current and usable —
`tools_condition` is the standard two-way router returning `"tools"` or `"__end__"`, and it
requires the tool node to be named `"tools"`. I used a custom three-way router above because
the approval gate needs a third destination. If you want zero prebuilt surface, the manual
equivalent is a `tool_node` that loops over `state["messages"][-1].tool_calls` returning
`ToolMessage(content=..., tool_call_id=...)` objects, plus your own `should_continue`
function — that is exactly what the official Quickstart does.

**Durable execution is the real payoff.** State is checkpointed per super-step against a
`thread_id`, which buys you resume-after-crash, streaming, time travel (rewind to any
checkpoint), and human-in-the-loop pauses that survive process restarts. This is the
capability that makes an agent *operable* rather than merely demonstrable. `InMemorySaver` is
RAM-only and lost on restart; production wants `PostgresSaver` (call `.setup()`) or
`SqliteSaver`, each a separate package. Note `PostgresSaver` requires `thread_id` < 255 chars.

**The interrupt gotcha that will bite you.** Interrupts pause by *raising*, and **the node
re-runs from the start when resumed**, with multiple `interrupt()` calls matched by index.
Four documented consequences:

- Never wrap `interrupt()` in a bare `try/except` — you will swallow the pause.
- Never conditionally skip or reorder `interrupt()` calls.
- Don't build `while True` + `interrupt()` validation loops; the replay is exponential. Use
  one `interrupt()` per node invocation plus a conditional edge.
- Anything before an `interrupt()` must be idempotent, because it runs again.

Also: static breakpoints (`interrupt_before=` / `interrupt_after=`) exist but the docs say
they are **not recommended for HITL** — they are debugging tools. Use `interrupt()`. For a
typed resume payload, `interrupt(payload, response_schema=MyModel)` requires
`langgraph>=1.2.12`. For streaming, the current driver is
`graph.stream_events(input, config=config, version="v3")` with `stream.output`,
`stream.interrupted`, and `stream.interrupts`.

**Recursion limits.** Execution is bounded by `recursion_limit`, a **top-level** `config` key
— *not* inside `configurable`. It defaults to 1000 steps as of 1.0.6. Exceeding it raises
`GraphRecursionError`. You can degrade gracefully instead: the `RemainingSteps` managed value
exposes steps left, letting a node route to a fallback before hitting the wall. For agent
loops a step cap is not optional — it is the difference between a bad answer and a runaway
bill.

**Resuming a conversation:** only `Command(resume=...)` is intended as `invoke`/`stream`
*input*. Passing a bare `Command(update=...)` to continue a conversation resumes from the
latest checkpoint rather than `__start__`, and the graph "will appear stuck." Pass a plain
input dict instead.

**Schema-migration constraint worth knowing early:** renaming or removing a node breaks
already-interrupted threads, and renamed state keys lose their saved state. Add new state
fields as `NotRequired`/`Optional`.

**Use it when:** the workflow must be auditable, resumable, or gated; when you need
guaranteed ordering; or when "the model went a weird way" must be a debuggable event rather
than a mystery.

**Where it hurts:** the most code and the most concepts (reducers, super-steps,
checkpointers, interrupts, `Command`, replay semantics). Overkill for a single tool-calling
assistant.

---

### 4c. CrewAI — roles, tasks, and an escape hatch into real control flow

CrewAI's primitive is the **Agent**, defined by three required strings:

| Attribute | Meaning |
|---|---|
| `role` | what this agent *is* |
| `goal` | what it is trying to achieve |
| `backstory` | context and personality |

Agents are assigned **Tasks** (each with required `description` and `expected_output`), and
Tasks are grouped into a **Crew** with a **Process**. This is the most *readable* framework
here — configuration reads like a job description — and the least deterministic, because
ordering and delegation emerge from prompts rather than edges.

```python
from crewai import Agent, Crew, Process, Task
from crewai.tools import tool

@tool("Search Notes")
def search_notes(query: str) -> str:
    """Search the local notes directory for a topic."""
    return NOTES_INDEX.search(query)

@tool("Read Note")
def read_note(path: str) -> str:
    """Read one note file by relative path."""
    return (NOTES_DIR / path).read_text()

@tool("Save Brief")
def save_brief(title: str, body: str) -> str:
    """Write the final brief to disk. Overwrites an existing brief of the same name."""
    (OUT_DIR / f"{title}.md").write_text(body)
    return f"wrote {title}.md"

researcher = Agent(
    role="Research Analyst",
    goal="Find what the notes say about {topic}",
    backstory="A meticulous analyst who only reports what the notes actually contain.",
    tools=[search_notes, read_note],
    verbose=True,
    allow_delegation=False,
)

writer = Agent(
    role="Technical Writer",
    goal="Turn the research into a short brief about {topic}",
    backstory="A clear writer who never adds facts the research did not supply.",
    tools=[save_brief],
    verbose=True,
    allow_delegation=False,
)

research_task = Task(
    description="Research {topic} in the notes and list the 5 key findings.",
    expected_output="A numbered list of 5 findings, one sentence each.",
    agent=researcher,
)

write_task = Task(
    description="Write a brief on {topic} from the research, then save it.",
    expected_output="A markdown brief, at most 400 words.",
    agent=writer,
    context=[research_task],      # explicit dependency
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,   # default; or Process.hierarchical
    verbose=True,
)

result = crew.kickoff(inputs={"topic": "agent orchestration"})
print(result.raw)
```

**Two processes, one important caveat.** `Process.sequential` runs tasks in order, relaying
each task's output as context to the next. `Process.hierarchical` puts a manager agent in
charge of planning, delegation, and validation — **and requires you to supply `manager_llm=`
or `manager_agent=`**, or it raises at kickoff.

**Crews vs Flows — the distinction that matters.** Crews are the autonomy-first, role-driven
mode above. **Flows** are the opposite: an explicit, event-driven graph whose nodes are
ordinary Python methods, with typed shared state. Flows are where CrewAI becomes
deterministic and where you get real control flow.

```python
from crewai.flow.flow import Flow, listen, router, start

class BriefFlow(Flow):
    @start()
    def get_topic(self):
        self.state["topic"] = "agent orchestration"
        return self.state["topic"]

    @listen(get_topic)
    def research(self, topic):
        return crew.kickoff(inputs={"topic": topic}).raw

    @router(research)
    def quality_gate(self, brief):
        return "publish" if len(brief.split()) < 400 else "revise"

    @listen("publish")
    def publish_brief(self, brief):
        return brief

    @listen("revise")
    def request_revision(self, brief):
        return "too long — revise"
```

Decorators to know: `@start`, `@listen`, `@router`, plus `or_` / `and_` for combining
dependencies. `self.state` is dict-like, or typed via `Flow[MyState]` with a Pydantic model
(every flow state gets an auto-generated UUID `id`). Persistence via `@persist` (SQLite by
default), with `kickoff(inputs={"id": ...})` to **resume** and `kickoff(restore_from_state_id=...)`
to **fork**. Human-in-the-loop via `@human_feedback` (requires CrewAI ≥1.8.0), which can
collect free-form feedback and optionally collapse it into routed outcomes like `"approved"` /
`"rejected"`.

**Recent approval-flow additions worth knowing (1.15.46–1.15.50):** Crews can now pause a
conversational turn for approval before listed tools run (1.15.48) and let the approver attach
a reason when resuming (a "reason for resumed call", 1.15.50), and flows gained
`Flow.install_persistence` for late-bound persistence backends (1.15.46). Tool calls and
their results are now kept across conversational turns (1.15.48). These tighten exactly the
approval-gate pattern §2 leans on — but they are new and churning weekly; check the changelog
before building on them. The docs site (currently served as `v1.15.45`) trails the package
release (1.15.50) — expect the docs URL version to lag the PyPI version.

**Install:** `pip install crewai` for the framework; the toolkit is a separate distribution
`crewai-tools` (imported as `crewai_tools`), and the documented extra is
`pip install 'crewai[tools]'`. Requires Python `>=3.10,<3.14`.

**Use it when:** the work decomposes into roles a human would recognize (researcher, writer,
reviewer), you want the fastest path to a multi-agent prototype, or you want non-engineers to
read the configuration.

**Where it hurts:** Crews are hard to constrain precisely. If you need guaranteed step order
or an audit trail, you will end up in Flows — at which point you are writing an explicit
graph and the "CrewAI is simpler" advantage largely evaporates. Its own quickstart now
describes Flows as the recommended production structure, with agents doing work inside flow
steps.

---

### 4d. AutoGen is archived — Microsoft Agent Framework is the successor

**AutoGen is archived, not maintained.** As of 2026-12-07 the `microsoft/autogen` repository
is read-only. Its README now carries a red **Archived** badge and states plainly:

> **⚠️ Project archived and no longer maintained**
>
> Microsoft is not providing bug fixes, security fixes, new features, or support for this
> project. The repository remains available for historical/reference purposes.

The change landed in-repo in October–November 2026: `docs: clarify AutoGen is archived and
no longer maintained` (2026-10-16), `docs: add archive caution to landing page`
(2026-10-28), and a final `docs: build stable and 0.7.5 from caution docs branch`
(2026-11-12). The last artifact of any kind was that docs build. The last Python release
was **0.7.5 on 2025-09-30**. This is materially worse than the "maintenance mode" status this
section described at the last verification pass: there is **no security-fix path at all**.
New users should start with MAF; existing users should migrate. AutoGen Studio is explicitly
**not production-ready**, and its newest PyPI release pins `autogen-core<0.6`, so it does not
even track the 0.7.x line.

**Microsoft Agent Framework reached 1.0 GA on 2026-04-03** and is at **1.26.0** (Python,
2026-11-12; .NET **1.28.0**, 2026-11-06 — the two no longer move in lockstep), with an LTS
commitment and a roughly monthly cadence. **MAF 1.25.0 (2026-11-07) dropped Python 3.10
eligibility — 3.11+ is now enforced.** Microsoft describes it as "the successor to Semantic
Kernel and AutoGen," unifying Semantic Kernel's enterprise foundations with AutoGen's
orchestration patterns, built by the same core teams. Migration guides exist for both
predecessors.

> **⚠️ Pin it: `agent-framework` had a supply-chain compromise in November 2026.**
> On **2026-11-17**, two unauthorized releases of the `agent-framework` Python meta-package —
> **1.26.1** and **1.26.2** — appeared on PyPI carrying credential-stealing code. Both shipped
> a `.pth` startup file that runs on every Python interpreter start (no `import` needed),
> harvesting environment variables matching `TOKEN`/`SECRET`/`KEY`/`AZURE`/`AWS`/`GITHUB`/
> `OPENAI`/CI names, cloud credential files (`~/.azure`, `.aws`, `.git-credentials`,
> `.npmrc`, …), other processes' `/proc/*/environ`, and Azure/GitHub OIDC tokens, then POSTed
> them to an external webhook. Both releases were removed from PyPI (within about a day);
> **1.26.0 and earlier are not affected; .NET packages and Semantic Kernel were not
> affected.** The repository was taken offline as a precaution and restored public on
> 2026-11-30 (issues/PRs remained disabled). Microsoft's guidance: **pin
> `agent-framework==1.26.0`** (or the exact sub-packages you need) — do not float on
> `agent-framework` — and if you ever installed 1.26.1 or 1.26.2, treat the environment as
> compromised: rotate every credential it could reach and rebuild from a clean image. See
> [PYSEC-2026-4388](https://osv.dev/vulnerability/PYSEC-2026-4388) and Microsoft's
> [repository update (2026-11-25)](https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-repository-update).
> This document's MAF examples below assume the pinned 1.26.0.

**So the honest answer to "should I build on AutoGen?" is no, not for new work.** Evaluate
**MAF**. AutoGen remains worth understanding because MAF inherits its multi-agent patterns —
and because the AutoGen API is what the migration guide maps from.

#### The v0.2 → v0.4 rewrite is the trap

AutoGen was substantially rearchitected around v0.4 into an async, event-driven actor runtime.
Older tutorials are a minefield. Package layout:

| Package | Role | Status |
|---|---|---|
| `autogen-core` | async event-driven actor runtime | archived at 0.7.5 |
| `autogen-agentchat` | opinionated high-level agent/team API | archived at 0.7.5 |
| `autogen-ext` | model clients, code executors, MCP, tools | archived at 0.7.5 |
| `pyautogen` | **old** v0.2 line, now a thin proxy | disclaimed; **do not use** |

Microsoft states it "no longer has admin access to the `pyautogen` PyPI package," and that
releases from it "are no longer from Microsoft since version 0.2.34." If you must run v0.2
code, the guide says use `autogen-agentchat~=0.2`, not `pyautogen`. Also worth knowing: v0.4.0
itself was **yanked** for accidentally including a GPL dependency.

**The behavioural break that matters most:** in v0.4+, a single `AssistantAgent` executes its
own tools inside one `run()` call. v0.2 required a separate `UserProxyAgent` as tool executor
in a two-agent chat. `UserProxyAgent` still exists but now **only collects human input** —
`code_execution_config`, `llm_config`, `human_input_mode`, `max_consecutive_auto_reply`, and
`register_reply` are all v0.2-only. For code execution the modern mapping is a
`CodeExecutorAgent` inside a team.

#### AutoGen 0.7.5 (for existing code only)

```python
# pip install -U "autogen-agentchat" "autogen-ext[openai]"
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# A plain function is auto-wrapped into a FunctionTool; the schema comes from the
# signature and docstring.
async def search_notes(query: str) -> str:
    """Search the local notes directory for a topic."""
    return NOTES_INDEX.search(query)

async def main() -> None:
    model_client = OpenAIChatCompletionClient(model="your-model")

    researcher = AssistantAgent(
        "researcher",
        model_client=model_client,
        tools=[search_notes],
        system_message="Research from the notes. Never invent facts.",
        max_tool_iterations=10,      # REQUIRED for multi-step: the default is 1
    )
    reviewer = AssistantAgent(
        "reviewer",
        model_client=model_client,
        system_message="Give brief feedback. Reply 'APPROVE' when satisfied.",
    )

    termination = TextMentionTermination("APPROVE") | MaxMessageTermination(10)
    team = RoundRobinGroupChat([researcher, reviewer], termination_condition=termination)

    await Console(team.run_stream(task="Brief me on the orchestration notes."))

    await team.reset()               # clear state between unrelated tasks
    await model_client.close()

asyncio.run(main())
```

#### Microsoft Agent Framework 1.26.0 (new work)

```python
# pip install "agent-framework==1.26.0"   # PINNED — see the supply-chain note above; Python 3.11+
import asyncio
from typing import Annotated

from pydantic import Field

from agent_framework import Agent, tool
from agent_framework.openai import OpenAIChatClient
from agent_framework.orchestrations import SequentialBuilder

@tool
def search_notes(
    query: Annotated[str, Field(description="Topic to search the notes for")]
) -> str:
    """Search the local notes directory for a topic."""
    return NOTES_INDEX.search(query)

async def main() -> None:
    client = OpenAIChatClient(model="your-model")

    researcher = Agent(
        name="researcher",
        client=client,
        instructions="Research from the notes. Never invent facts.",
        tools=[search_notes],          # multi-turn tool loop is the DEFAULT
    )
    reviewer = Agent(
        name="reviewer",
        client=client,
        instructions="Review the previous message briefly, then reply APPROVED.",
    )

    workflow = SequentialBuilder(participants=[researcher, reviewer]).build()
    async for event in workflow.run("Brief me on the orchestration notes.", stream=True):
        if event.type == "output":
            print(event.data[-1].text)

    # State is explicit in MAF: no session means stateless.
    session = researcher.create_session()
    print((await researcher.run("What's in the notes?", session=session)).text)
    print((await researcher.run("Summarize that in one line.", session=session)).text)

asyncio.run(main())
```

**Mental model.** MAF keeps AutoGen's agent/team vocabulary but makes the loop and the state
explicit: `Agent(name=..., client=..., instructions=..., tools=[...])` loops over tools by
default, is stateless unless you pass an `AgentSession`, and composes through
`agent_framework.orchestrations` builders (`SequentialBuilder`, `ConcurrentBuilder`,
`MagenticBuilder`) or a custom `WorkflowBuilder` graph.

**AutoGen gotchas that carry over conceptually:**
- **`max_tool_iterations` defaults to 1** — the silent-failure trap. Your agent calls a tool,
  returns raw tool output, and never answers.
- **`reflect_on_tool_use`** — by default the tool result comes back as a
  `ToolCallSummaryMessage` string; set `reflect_on_tool_use=True` if your tool returns
  non-natural-language data.
- **Caching is off by default in 0.4+** (v0.2's `cache_seed` is gone); wrap with
  `ChatCompletionCache` + a store. This changes cost and determinism expectations.
- **OpenAI-compatible endpoints need `model_info=`** — capability flags must be declared
  manually or tool calling silently will not be offered. AutoGen's docs warn these compatible
  APIs are untested.
- **Everything is `async` and stateful.** Forgetting `await`, not calling
  `await model_client.close()`, or reusing a team without `reset()` are the common failure
  modes.

**Use MAF when:** starting fresh on the Microsoft stack, or migrating. **Use AutoGen when:**
maintaining existing 0.7.x code and unable to migrate yet.

**Where both hurt — and this one matters most in practice:** code execution deserves real
caution. AutoGen's `LocalCommandLineCodeExecutor` runs LLM-generated code **directly on your
host** (the docs say "use it with caution"); use `DockerCommandLineCodeExecutor` with
`autogen-ext[docker]` instead, and never mount `/var/run/docker.sock` — that is a real
privilege escalation, not a convenience. Note that **MAF does not yet ship local code
execution at all**; it is listed as planned. And both READMEs warn: *"Only connect to trusted
MCP servers as they may execute commands in your local environment or expose sensitive
information."*

---

### 4e. Google ADK — the first-party, Gemini-first framework

Google's **Agent Development Kit (ADK)** is the third serious first-party framework option
after MAF, and the one whose trajectory most resembles MAF's: an April 2025 launch
(announced at Cloud Next; `google-adk` 0.1.0 on 2025-04-09), **1.0 on 2025-05-20**, **2.0 on
2026-05-19**, and **2.16.0 as of 2026-12-03** — roughly bi-weekly releases, Apache-2.0,
Python-first with ports to **Java, Go, and Kotlin** (Kotlin hit 1.0 GA on 2026-09-09 with
android/on-device focus; a TypeScript port also exists per the docs). The GitHub repo
(`google/adk-python`, ~22.6k stars) is active; nothing about it is archived or maintenance-mode.

ADK's distinguishing trait is that it does not choose a side in the model-owns vs you-own
split — it ships both in one package:

- **`Agent`** — an LLM-driven agent (the LangChain/MAF pattern): model + instruction +
  tools, multi-agent hierarchies via sub-agents, dynamic delegation.
- **`Workflow`** — ADK 2.0's graph-based execution engine: routing, fan-out/fan-in, loops,
  retry, dynamic nodes, human-in-the-loop, nested workflows — the LangGraph-style pattern.
- **Template workflow agents** — pre-built `BaseAgent` subclasses for fixed execution
  patterns (sequential, parallel, loop) when you want structure without drawing a graph.
- **Task API** — structured agent-to-agent delegation (multi-turn tasks, single-turn
  controlled output, task agents as workflow nodes).

```python
# pip install "google-adk==2.16.0"   # Python 3.11+ per PyPI (docs say 3.10+ — see §7)
from google.adk.agents.llm_agent import Agent

def search_notes(query: str) -> dict:
    """Search the local notes directory for a topic."""
    return {"status": "success", "snippets": NOTES_INDEX.search(query)}

def read_note(path: str) -> str:
    """Read one note file by relative path."""
    return (NOTES_DIR / path).read_text()

def save_brief(title: str, body: str) -> dict:
    """Write the final brief to disk. Overwrites an existing brief of the same name."""
    (OUT_DIR / f"{title}.md").write_text(body)
    return {"status": "success", "path": f"{title}.md"}

root_agent = Agent(
    name="brief_agent",
    model="gemini-flash-latest",        # any Gemini model; other providers via LiteLLM/Agent Platform
    description="Researches the notes and writes a brief.",
    instruction=(
        "You research a topic from the notes and save a brief. "
        "Always search before writing. Never invent facts."
    ),
    tools=[search_notes, read_note, save_brief],   # plain functions; signature = schema
)
```

Run it with `adk run <agent_dir>` or the dev UI via `adk web` (**development only — not for
production**); deploy with `adk deploy cloud_run` or to the managed **Agent Runtime** on
Gemini Enterprise Agent Platform (formerly Vertex AI Agent Engine).

**What Google gets right here.** First-party deployment targets (Cloud Run / Agent Runtime),
a local dev UI, an eval story, MCP and OpenAPI-spec tools out of the box, A2A (agent-to-
agent) protocol support, and a clear migration ramp for teams already on Gemini. The 2.x
line is also where ADK stops being "agents only": the `Workflow` engine, grounding
verification, and grid-search agent optimization (2.16.0) make it a genuine orchestration
framework, not just an SDK wrapper. The same company builds Gemini, so model–framework
coupling is unusually tight: new model capabilities tend to land in ADK first.

**Where it hurts.** (1) It is **Gemini-first**: other models work via LiteLLM / Agent
Platform proxies, but the paved path, docs, defaults and samples all assume Gemini — you are
buying into Google's model roadmap. (2) The 2.x line is young — the `Workflow` graph API
landed in May 2026, and the docs lag the package in places (see §7). (3) PyPI says
`Requires-Python >= 3.11` while the quickstart says "Python 3.10 or later" — trust PyPI.
(4) It is a cloud-vendor framework: the best deployment path leads to Google Cloud, even
though the framework itself is Apache-2.0 and runs anywhere. (5) The community template and
tool ecosystem is thinner than LangChain's.

**Use it when:** you are on (or being pushed onto) Google Cloud / Gemini and want the
first-party path with the least glue — models, evals, deployment, sessions, and enterprise
controls in one stack. It is also the strongest choice if your agents must talk **A2A**.

**Where it hurts vs. the others:** if you need provider flexibility above all else, LangChain/
LangGraph is broader; if you need the most auditable control flow today, LangGraph's
checkpointing is still the deepest; if you are not on Google Cloud, ADK's managed-runtime
advantages mostly evaporate and it becomes one more good open-source framework.

---

### 4f. Not covered, but you've probably seen it: Microsoft FreeHand

Since early December 2026 there is also **`microsoft/FreeHand`** (`freehand-ai` on PyPI, MIT,
~9k stars within weeks) — a Microsoft Research–built **agent harness**, not an orchestration
framework. It is the minimalist pole of the design space: a ~200-word runtime description, a
single `bash` tool with a model-set timeout, a transcript file the model edits to manage its
own context, and a per-turn meter (context size, tokens, cost, elapsed time). No preset
tools, no workflow templates, no approval popups — the pitch, demonstrated in a Microsoft
Research paper (arXiv 2612.02442), is that frontier models outperform their first-party
harnesses (Codex, Claude Code, Gemini CLI) when the harness stops second-guessing them.

**Why this document does not compare it against the rest:** it is not something you build a
product on. It is a coding-agent runtime in the Claude Code / Codex CLI category — a
ready-made harness for terminal tasks, built as an MSRA research artifact. There is no
multi-agent composition story, no workflow engine, no deployment path for embedding in an
application; there is deliberately *less* scaffolding than even `create_agent`. Treating it as
a seventh framework would invert the comparison.

**Why it is worth knowing anyway:** (1) it is the live counter-argument to this document's §1
thesis — that production agents belong on the "you own the flow" side — taken to its extreme:
for terminal tasks with frontier models, Freehand is published evidence that radical
minimize-the-harness can win on score, cost, and latency. Whether that generalizes beyond
benchmark terminal tasks is an open question, and it does not rescue the "you own the flow"
argument for anything with audit or approval requirements. (2) It is **alpha
software with no sandbox**: commands run with your user permissions, with no confirmation
prompt — run it only in a container or VM, or not at all on anything you care about. The
benchmarks are Microsoft's own, un-reproduced by third parties, and the paper is a preprint.
(3) If Microsoft productizes any of it, the most likely landing zone is Agent Framework or the
Copilot stack — watch §4d, not this section.

Bottom line: if you are choosing a framework to build with, ignore it. If you are tracking
where harnesses are going, it is the strongest signal this year.

---

## 5. Decision guide

| If your situation is… | Reach for | Because |
|---|---|---|
| Single agent, model loops until done, ship it today | **LangChain v1** `create_agent` | least ceremony; middleware covers approval/retry/PII |
| Need audits, resume-after-crash, guaranteed order, step caps | **LangGraph v1** | checkpointed state, explicit edges, `interrupt` |
| Work splits into recognizable roles; fast multi-agent prototype | **CrewAI** Crews | config reads like job descriptions |
| Need role-based prototyping *and* deterministic production flow | **CrewAI** Flows | event-driven graph with typed state; can call Crews |
| Maintaining existing AutoGen code | **AutoGen** 0.7.5 | archived 2026 — no fixes of any kind; plan the migration, don't extend |
| Starting fresh on the Microsoft stack | **Microsoft Agent Framework** | 1.0 GA, LTS — but **pin `agent-framework==1.26.0`** after the Nov 2026 PyPI incident; never float the dependency |
| On Google Cloud / Gemini, want the first-party path | **Google ADK** | Apache-2.0, ships both `Agent` and graph `Workflow`; native Gemini, Agent Runtime deploys, A2A |
| Local/offline or self-hosted models | any — see §6 | all allow swapping the model client |

**The pattern most teams converge on:** LangGraph (or CrewAI Flows, or MAF workflows) as the
outer, deterministic skeleton, with a model-owned agent loop inside individual nodes. The
outer layer is what you test, log, and gate. The inner layer is where the intelligence lives.

**If you want one recommendation:** start with **LangGraph**. Not because it is the
friendliest — it is the least friendly — but because the state-machine model is the one that
transfers. `create_agent`, CrewAI, ADK's `Workflow`, and MAF all hide a loop you will eventually need to open.
Learning the explicit version first means every other framework reads as a convenience
wrapper rather than magic. The exception: if your organization is standardized on one cloud,
its first-party framework is the path of least resistance — MAF (pinned) on Azure/Microsoft,
ADK on Google Cloud — and the lock-in is usually worth it for the managed runtime alone.

**And avoid AutoGen for anything new.** It is not merely second-best anymore: the repo is
archived and Microsoft will issue no security fixes at all. The only reason to touch it is a
migration deadline, and the only sane direction is toward MAF (pinned) — with the November
2026 PyPI incident as your reminder to pin, not float, every dependency on that path.

---

## 6. Running offline with a stubbed model

All of these frameworks let you run offline against a stubbed model, so nothing depends
on an API key. But there is a **critical caveat that will bite you if you skip it**:

> **A stub validates your plumbing, not your agent.** Tool *selection* is the model's job. A
> generic fake model that returns canned text will never emit a tool call, so your graph takes
> the "no tools" branch and finishes immediately — looking green while testing nothing. To
> test the loop, the stub must emit **scripted tool calls on purpose.**

| Framework | How to stub | Confidence |
|---|---|---|
| LangGraph v1 | **strongest option** — a node is just a function, so replace `model_node` with one returning a hardcoded `AIMessage` carrying `tool_calls`. No LLM object needed. | verified: nodes are plain functions |
| LangChain v1 | pass a model *instance* to `create_agent(model=...)`; `langchain_core` documents fake chat models (e.g. `GenericFakeChatModel`) | class name in reference docs; import path **unverified** |
| CrewAI | `Agent(llm=...)` accepts `Union[str, LLM, Any]` — a custom/local LLM object, or route through Ollama/litellm | attribute type verified; custom-LLM contract unverified |
| AutoGen / MAF | inject a different `model_client` / `client` | package structure verified; specific offline client unverified |
| Google ADK | point the `Agent` at a non-Gemini provider via LiteLLM/Ollama, or a fake/scripted model object; docs list LiteLLM, Ollama, vLLM and Gemini API as model backends | backend list verified; exact offline stub class unverified |

One caveat on the LangChain row: `create_agent` rejects *pre-bound* models
(`model=ChatX().bind_tools([...])`), but passing a plain model instance is supported — so a
fake chat model still works.

**LangGraph is the best framework for offline development**, and it is not close. Because
"nodes are nothing more than functions — they can contain an LLM or just good ol' code," you
can drive the entire multi-step flow with ordinary Python and *zero* model calls, then swap in
a real model at exactly one node. That also makes the graph unit-testable without mocking an
SDK.

**A scripted stub that actually tests the loop** (LangGraph-shaped, but the idea ports):

```python
from langchain.messages import AIMessage

_SCRIPT = [
    # turn 1: pretend the model decided to search
    AIMessage(content="", tool_calls=[
        {"name": "search_notes", "args": {"query": "orchestration"}, "id": "c1"}
    ]),
    # turn 2: pretend it read a file
    AIMessage(content="", tool_calls=[
        {"name": "read_note", "args": {"path": "langgraph.md"}, "id": "c2"}
    ]),
    # turn 3: the irreversible call — this should trip your approval gate
    AIMessage(content="", tool_calls=[
        {"name": "save_brief", "args": {"title": "brief", "body": "..."}, "id": "c3"}
    ]),
    # turn 4: stop
    AIMessage(content="Done."),
]

def model_node(state):
    return {"messages": [_SCRIPT[state["turn"]]]}
```

This is how you get a fast, free, deterministic regression test for the parts that actually
break in production: reducer behaviour, tool-result threading, the interrupt firing, the write
being blocked before approval, the step cap triggering. Keep it green, and the only remaining
variable is the model.

**What a stub cannot tell you:** whether your prompt makes the model *choose* the right tool,
whether it hallucinates, whether it stops. Those need a real model — ideally a cheap one, on a
golden set of a few dozen cases, scored on "did it call the right tools in the right order"
rather than on prose quality.

---

## 7. What I did not verify (read this before trusting the code)

Here is the honest provenance of everything above. This section is the point of the
document rather than a disclaimer bolted onto it: a comparison that cannot tell you where
its own edges are is not one you can build on.

**Verified against official docs and package registries on 2026-10-12 (first pass), 2026-11-15 (second pass) and 2026-12-07 (third pass):**
- LangChain v1: `create_agent` is the standard agent API and replaces
  `langgraph.prebuilt.create_react_agent`; middleware is its defining feature and replaces
  `pre_model_hook`/`post_model_hook`/`state_modifier`; legacy code moved to
  `langchain-classic`; `langchain-community` archived 2026-06-24; the six middleware hooks;
  `state_schema` is TypedDict-only; pre-bound models rejected.
- LangGraph v1: core graph APIs unchanged; `create_react_agent` deprecated with an explicit
  `@deprecated` decorator; the State/nodes/edges/reducer model, `add_messages`,
  `MessagesState`, `Overwrite`, `Send`, `Command` (incl. `resume`), `interrupt` (incl.
  node-replay semantics), `InMemorySaver`, `thread_id` + checkpointer, `recursion_limit` as a
  top-level config key defaulting to 1000 (since 1.0.6), `RemainingSteps`, and the
  private-channel/streaming caveat.
- AutoGen: **archived** (verified 2026-12-07): the repository is read-only, the README carries
  an "Archived / no longer maintained" banner, and Microsoft states it provides no bug fixes,
  security fixes, features, or support. Archival commits landed 2026-10-16/2026-10-28/2026-11-12.
  Previously this read "maintenance mode" — that was true at the first two passes and is now
  stale. Also verified: the `autogen-core`/`autogen-agentchat`/`autogen-ext` split; Python
  3.10+; `AssistantAgent`, `AgentTool`, `McpWorkbench`, `Console`, `RoundRobinGroupChat`,
  termination conditions; `max_tool_iterations` defaulting to 1.
- MAF: 1.0 GA (2026-04-03) and successor status, from Microsoft's own FAQ, the 1.0
  announcement, and the AutoGen README. **2026-12-07 additions:** PyPI carries exactly one
  post-incident 1.26.x — `agent-framework` 1.26.0 (2026-11-12); 1.26.1/1.26.2 (the malicious
  releases of 2026-11-17) are gone from PyPI; the GitHub repository was restored public on
  2026-11-30 after the incident (issues/PRs remained disabled per Microsoft's 2026-11-25
  update); `.NET` is at 1.28.0 (2026-11-06). Python 3.11+ is enforced as of MAF 1.25.0
  (2026-11-07).
- CrewAI: Agent/Task/Crew/Process model, `@tool` from `crewai.tools`, `crewai[tools]`, Flows
  with `@start`/`@listen`/`@router`/`or_`/`and_`, `@human_feedback` (≥1.8.0), `@persist` with
  resume vs fork, and the Crews-vs-Flows production positioning.

**Verified in a second pass (release metadata cross-checked against the registries):**
- Version numbers and release dates in the table at the top, from PyPI JSON and the GitHub
  Releases API.
- `ToolNode` and `tools_condition` exist in `langgraph.prebuilt` at 1.2.x, and
  `tools_condition` requires the tool node to be named `"tools"`.
- AutoGen's `max_tool_iterations` default of 1, and MAF's default of multi-turn.
- `langchain-classic` holds `AgentExecutor`, `initialize_agent`, and `create_react_agent`.

**Verified in the third pass (2026-12-07, registries + upstream repos):**
- Version bumps since 2026-11-15: `langchain` 1.5.0→1.5.2 (2026-11-18), `langchain-core`
  1.8.0→1.9.2 (1.9.0 on 2026-12-03 introduced the auto `lc_<uuid4>` message id — a real
  behavior change, see §4a), `langgraph` 1.2.22→1.2.25 (patch-only), `crewai`
  1.15.41→1.15.50 (notable: tool-approval pause in 1.15.48, approval reason on resume in
  1.15.50, `Flow.install_persistence` in 1.15.46), `langchain-classic` 1.0.8→1.1.0
  (2026-11-23, drops Python 3.10).
- `ModelRouterMiddleware` is still marked beta in the 1.5.2 reference docs — not promoted.
- Google ADK (added this pass): `google-adk` 2.16.0 on PyPI (released 2026-12-03),
  `Requires-Python >=3.11`; `google/adk-python` active, not archived (~22.6k stars, pushed
  the same week); Apache-2.0; 1.0.0 (2025-05-20), 2.0.0 (2026-05-19); docs served from
  adk.dev (redirected from google.github.io/adk-docs); Kotlin ADK 1.0 GA 2026-09-09;
  Java/Go ports exist (repos live, unverified in depth); TypeScript port referenced in docs.
- AutoGen archived status: repository archived flag set in the GitHub API; banner commits in
  the repo history; README text quoted above.
- MAF supply-chain incident: 1.26.1/1.26.2 published 2026-11-17, removed from PyPI (verified
  absent from the PyPI release list on 2026-12-07); advisory PYSEC-2026-4388; Microsoft
  guidance is to pin 1.26.0; .NET packages unaffected.
- CrewAI docs are currently served at `v1.15.45` and trail the package (1.15.50).
- Microsoft FreeHand (added this pass, §4f, deliberately out of the comparison): `freehand-ai`
  0.1.5 on PyPI (first release 2026-12-02), `microsoft/FreeHand` on GitHub (created
  2026-11-17, MIT, ~9k stars, active), paper at arXiv 2612.02442. Benchmarks are self-reported;
  no third-party reproduction found. Install name on PyPI vs import name `freehand` checked
  only at the metadata level (author "Microsoft Corporation"); no install was performed.

**NOT verified — treat as unconfirmed:**

1. **Nothing here was executed.** No framework was installed; no snippet was run. The
   environment has none of these installed (checked) and no API keys were used. These are
   documented-API transcripts, not a test suite.
2. **`tools_condition` provenance is weaker than the rest.** It appears in official package
   source (`from langgraph.prebuilt.tool_node import ... tools_condition`, signature
   `(state, messages_key="messages") -> Literal["tools", "__end__"]`) but not on a rendered
   docs page I fetched. `ToolNode` *is* documented in prose. If you want only docs-cited
   symbols, use the manual `tool_node` + `should_continue` fallback.
3. **Whether `create_react_agent` is still importable from `langgraph.prebuilt`** at 1.2.25 —
   only its deprecation and its reference relocation to `langchain-classic` were verified.
4. **Exact fake-model class names** for offline stubbing. `GenericFakeChatModel` appears in
   LangChain's reference docs, but I did not confirm its current import path or behaviour.
5. **CrewAI `@tool` import path contradicts itself across official sources**: the concepts and
   migration docs say `from crewai.tools import tool`; the `crewai-tools` PyPI README shows
   `from crewai import tool`. §4c uses the docs/migration-guide form.
6. **CrewAI `CodeInterpreterTool` status is self-contradictory** — one page lists it as
   available, another says it was removed from `crewai-tools`.
7. **CrewAI's `max_retries` deprecation target looks stale** — the docs say it "will be
   removed in v1.0.0" while the current release is 1.15.50.
8. **AutoGen termination-condition naming conflicts.** MS Learn's migration guide shows
   `StopAfterNMessages`; AutoGen's own docs use `MaxMessageTermination`. `StopAfterNMessages`
   appears nowhere in the AutoGen docs. §4d uses `MaxMessageTermination`. MS Learn also shows
   `RoundRobinGroupChat(participants=[...])` while AutoGen's docs use positional args; I could
   not confirm a `participants=` keyword exists.
9. **MAF `Agent.run` return shape** — the migration guide uses `result.text`, while the 1.0
   blog's streaming example reads `event.data`. The attribute used inside my stream loop is
   the one to check first against a pinned version.
10. **MAF Python/.NET version drift** — Python 1.26.0 vs .NET 1.28.0 (checked 2026-12-07;
    was 1.24.0 at the last pass). No page states whether they are meant to be lockstep. And
    while 1.26.x remains the pinned Python line for safety reasons, future Python releases
    may diverge further until the incident response closes.
11. **`agent_framework.orchestrations` packaging** — `agent-framework-core[all]` pulls
    `agent-framework-orchestrations`, so the pinned `agent-framework==1.26.0` install should
    suffice, but this was not confirmed by an install. Also unverified: whether and when
    Microsoft will resume publishing Python releases post-incident, and what the post-incident
    pinning guidance looks like beyond "stay on 1.26.0".
12. **`pyautogen` ownership contradiction** — PyPI lists Microsoft among the owners, while the
    AutoGen migration guide says Microsoft no longer has admin access. Unresolved and
    irrelevant to the advice: don't start there.
13. **Release-date discrepancies** — LangChain 1.0.0 is dated Oct 17, 2025 on PyPI, Oct 20 in
    the docs timeline, and Oct 22 in the blog. LangGraph 1.0.0 is Oct 17 (PyPI) vs Oct 20
    (changelog). Treat mid-to-late October 2025 as the safe statement.
14. **LCEL is not deprecated.** I found no official deprecation statement, and one current
    official LCEL example; only the dedicated LCEL/runnables doc pages 404. Do not
    over-claim its removal.
15. **Model identifiers.** Official docs currently show fast-moving flagship names. I used
    placeholders (`"your-provider:your-model"` / `"gemini-flash-latest"`) on purpose — any
    specific model string here would be stale by the time you read it.
16. **Google ADK example is quickstart-shaped, not executed.** The `Agent(...)` form,
    `root_agent` convention, `adk run`/`adk web` commands, and plain-function tools are taken
    from the official docs; the file-layout (`my_agent/agent.py`), session services, and the
    exact `Workflow`/`SequentialAgent` import paths in 2.x were not exercised. Verify against
    `adk.dev` before pinning.
17. **ADK tool-confirmation (HITL) API** — the docs and README confirm the *existence* of a
    tool-confirmation flow, but the exact call signature was not verified. Treat the ADK
    approval-gate story as "present, details unconfirmed" rather than drop-in ready.
18. **ADK offline testing** — the doc lists LiteLLM/Ollama/vLLM/Gemini API as model backends,
    but no stub class or scripted-fake recipe was verified; the offline story for ADK is
    plausible, not proven.
19. **ADK docs vs PyPI discrepancy** — the quickstart says "Python 3.10 or later"; PyPI
    `Requires-Python` for `google-adk` 2.16.0 says `>=3.11`. PyPI wins for installs; the
    docs text is likely stale.
20. **A2A** — ADK's A2A support is documented and the `a2a-sdk` package is live (1.4.1 at
    time of writing), but no interop was executed here; treat cross-framework A2A claims as
    untested until you run them.

**How to close the gaps cheaply.** The single highest-value next step is to install LangGraph
in a throwaway venv and run §6's scripted-stub graph end-to-end. That is one command, and it
validates the concepts that transfer everywhere: state reducers, the tool loop, the
interrupt, and the step cap. It is the item on this list I would most like to move from
*verified* to *executed*, and the first thing that will change on the next revision.

---

## 8. Sources

**LangChain / LangGraph**
- [What's new in LangChain v1](https://docs.langchain.com/oss/python/releases/langchain-v1)
- [What's new in LangGraph v1](https://docs.langchain.com/oss/python/releases/langgraph-v1)
- [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangGraph Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph Quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
- [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph v1 migration guide](https://docs.langchain.com/oss/python/migrate/langgraph-v1)
- [langchain on PyPI](https://pypi.org/project/langchain/) · [langgraph on PyPI](https://pypi.org/project/langgraph/) · [langchain-classic](https://pypi.org/project/langchain-classic/) · [langchain-community (archived)](https://pypi.org/project/langchain-community/)
- [LangChain and LangGraph reach v1.0 (announcement)](https://www.langchain.com/blog/langchain-langgraph-1dot0)

**CrewAI**
- [Agents](https://docs.crewai.com/en/concepts/agents) *(docs currently served as v1.15.45; trails PyPI, currently 1.15.50)*
- [Crews](https://docs.crewai.com/en/concepts/crews)
- [Flows](https://docs.crewai.com/en/concepts/flows)
- [Tools](https://docs.crewai.com/en/concepts/tools)
- [crewai on PyPI](https://pypi.org/project/crewai/)
- [CrewAI releases](https://github.com/crewAIInc/crewAI/releases)

**Deep-dive verification sources for the 2026-12-07 pass**
- [Microsoft Agent Framework — repository update (2026-11-25)](https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-repository-update) — the PyPI compromise notice and pin guidance
- [PYSEC-2026-4388 (OSV)](https://osv.dev/vulnerability/PYSEC-2026-4388) — `agent-framework` 1.26.1/1.26.2 credential-stealing releases
- [langchain-core 1.9.0 release notes](https://github.com/langchain-ai/langchain/releases/tag/langchain-core%3D%3D1.9.0) — `BaseMessage` auto-id behavior change
- [ModelRouterMiddleware reference (beta)](https://reference.langchain.com/python/langchain/agents/middleware/model_router)

**Google ADK**
- [google/adk-python (GitHub)](https://github.com/google/adk-python) — active; Apache-2.0
- [google-adk on PyPI](https://pypi.org/project/google-adk/)
- [ADK documentation](https://adk.dev/) — Python quickstart, workflows, agents
- [ADK Python quickstart](https://adk.dev/get-started/python/)
- [ADK workflows](https://adk.dev/workflows/)
- [A2A docs](https://adk.dev/a2a/quickstart-consuming/)
- [google-adk-kotlin GA announcement (Google Developers Blog, 2026-09-09)](https://developers.googleblog.com/announcing-adk-for-kotlin-10-building-production-ready-ai-agents-in-kotlin-android-and-beyond)
- [google-genai on PyPI](https://pypi.org/project/google-genai/) · [a2a-sdk on PyPI](https://pypi.org/project/a2a-sdk/)

**Microsoft FreeHand (out of scope for the comparison — see §4f)**
- [microsoft/FreeHand (GitHub)](https://github.com/microsoft/FreeHand) — MIT, alpha, no sandbox
- [freehand-ai on PyPI](https://pypi.org/project/freehand-ai/)
- [Freehand: The Bitter Lesson Comes to Agent Harnesses (paper)](https://arxiv.org/abs/2612.02442)
- [Project page](https://microsoft.github.io/FreeHand)

**AutoGen / Microsoft Agent Framework**
- [AutoGen README (archived notice)](https://github.com/microsoft/autogen)
- [AutoGen Update discussion #7066](https://github.com/microsoft/autogen/discussions/7066)
- [AutoGen v0.2 → v0.4 migration guide](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/migration-guide.html)
- [AutoGen command-line code executors (Docker vs local safety)](https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/components/command-line-code-executors.html)
- [AutoGen → Microsoft Agent Framework migration guide](https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-autogen/)
- [Microsoft Agent Framework 1.0](https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-version-1-0/)
- [Semantic Kernel and Microsoft Agent Framework](https://devblogs.microsoft.com/agent-framework/semantic-kernel-and-microsoft-agent-framework/)
- [Introducing Microsoft Agent Framework](https://devblogs.microsoft.com/foundry/introducing-microsoft-agent-framework-the-open-source-engine-for-agentic-ai-apps/)

---

## 9. A 90-minute path to actually understanding this

1. **15 min** — install `langgraph` in a throwaway venv. Build §4b's graph with the §6
   scripted stub. Get the interrupt to fire and a human `Command(resume="approve")` to release
   it. *This is the whole lesson; everything else is syntax.*
2. **15 min** — break it deliberately. Return `{"bar": []}` against an `add` reducer and watch
   the state *not* clear. Set `recursion_limit=5` and watch `GraphRecursionError`. Move a
   `print()` above the `interrupt()` and watch it fire twice on resume. Sharp edges you have
   felt are sharp edges you will remember.
3. **20 min** — swap the stub for a real cheap model and give it the three real tools. Ask for
   a topic that does not exist in the notes, and watch whether it calls `search_notes` anyway
   and then invents a brief. That failure is the actual product problem.
4. **20 min** — rebuild the same agent with LangChain `create_agent` (§4a). Note how much less
   code you wrote and how much of the loop you can no longer see.
5. **20 min** — skim CrewAI Flows (§4c), the MAF docs (§4d), and the ADK docs (§4e). Judge
   whether role-based delegation (CrewAI), Microsoft's first-party stack (MAF), or
   Google-first + A2A interop (ADK) buys you anything your problem actually needs.

Then pick one and build the real thing. The frameworks are not the hard part — deciding what
you refuse to let the model decide is.

---

*Verified 2026-10-12, re-verified 2026-11-15 and 2026-12-07 against official documentation and package registries (the 2026-12-07 pass also added Google ADK as a covered framework). If you are reading this more than a few weeks later, check the version table at the top before you trust anything below it. If a claim here is wrong, I would rather know than not.*
