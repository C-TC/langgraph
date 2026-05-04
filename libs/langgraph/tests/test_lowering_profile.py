import operator
from typing import Annotated

import pytest
from typing_extensions import TypedDict

from langgraph.constants import START
from langgraph.graph import (
    StateGraph,
    append_round_part_update,
    append_round_update,
    append_sequence_update,
    branch_route,
    emit,
    fanout_route,
    get_node_profile,
    get_route_profile,
    get_state_profiles,
    host_node,
    input_binding,
    literal_source,
    llm_node,
    op_output_source,
    opaque_state,
    optional_schema,
    output_phase,
    prompt_part,
    prompt_round,
    prompt_template,
    record_schema,
    replay_result_source,
    resource_ref,
    seq_schema,
    sequence_source,
    sequence_state,
    set_state_update,
    state_profile,
    state_source,
    text_schema,
    tool_node,
    transcript_source,
    transcript_state,
)
from langgraph.graph.lowering_profile import (
    LOWERING_PROFILE_METADATA_KEY,
    binding_source,
)
from langgraph.types import Send


class LowerableState(TypedDict):
    objective: Annotated[
        str,
        state_profile(prompt_hot_path=True, schema=record_schema({"text": text_schema()})),
    ]
    history: Annotated[list[str], operator.add, transcript_state()]
    items: Annotated[
        list[str],
        operator.add,
        sequence_state(
            replayable=True,
            append_only=True,
            immutable_items=True,
            cohort_shared_fields=("target_language",),
        ),
    ]
    scratch: str


def _writer_prompt():
    return prompt_template(
        "writer_ctx",
        prompt_round(
            "writer_round",
            role="user",
            renderer="chat",
            parts=[
                prompt_part("history", transcript_source("history")),
                prompt_part("items", sequence_source("items")),
                prompt_part("literal", literal_source("hello")),
                prompt_part("current", binding_source("item", path=("source_text",))),
                prompt_part("rows", replay_result_source("rows", path=("text",))),
            ],
        ),
    )


def test_llm_profile_preserves_structured_prompt_spec() -> None:
    graph = StateGraph(LowerableState)

    @llm_node(
        reads=("history",),
        writes=("history",),
        model="gpt-test",
        prompt_spec=_writer_prompt(),
        emits=[
            emit("draft"),
            emit("summary", kind="val", schema=optional_schema(text_schema())),
            emit(
                "tool_calls",
                kind="val",
                schema=seq_schema(record_schema({"tool_name": text_schema(), "query": text_schema()})),
            ),
        ],
        output_phases=[
            output_phase("reasoning_trace", "summary", optional=True),
            output_phase("tool_calls", "tool_calls", optional=True),
        ],
        updates=[
            set_state_update("scratch", op_output_source("think", "summary")),
            append_sequence_update("items", op_output_source("think", "tool_calls")),
            append_round_update(
                "history",
                prompt_round(
                    "append",
                    role="assistant",
                    renderer="chat",
                    parts=[prompt_part("draft", state_source("scratch"))],
                ),
            ),
            append_round_part_update(
                "history",
                "tool_calls",
                op_output_source("think", "tool_calls"),
                phase_name="tool_calls",
            ),
        ],
        inputs=[input_binding("history_in", transcript_source("history"))],
        extractor="writer_extract",
    )
    def think(state: LowerableState) -> dict:
        return {"history": ["thought"]}

    graph.add_node("think", think)

    profile = get_node_profile(graph.nodes["think"].metadata)
    assert profile is not None
    assert profile.kind == "llm"
    assert profile.model == "gpt-test"
    assert profile.prompt_spec is not None
    assert profile.prompt_spec.template_id == "writer_ctx"
    assert profile.prompt_spec.rounds[0].parts[0].source.kind == "transcript"
    assert profile.prompt_spec.rounds[0].parts[1].source.kind == "sequence"
    assert profile.prompt_spec.rounds[0].parts[2].source.kind == "literal"
    assert profile.prompt_spec.rounds[0].parts[3].source.kind == "binding"
    assert profile.prompt_spec.rounds[0].parts[3].source.path == ("source_text",)
    assert profile.prompt_spec.rounds[0].parts[4].source.kind == "replay_result"
    assert profile.prompt_spec.rounds[0].parts[4].source.path == ("text",)
    assert profile.emits[0].name == "draft"
    assert profile.emits[1].kind == "val"
    assert profile.emits[1].schema is not None
    assert profile.emits[1].schema.kind == "optional"
    assert profile.emits[2].schema is not None
    assert profile.emits[2].schema.kind == "seq"
    assert profile.output_phases[0].phase_name == "reasoning_trace"
    assert profile.output_phases[0].output_name == "summary"
    assert profile.updates[0].source is not None
    assert profile.updates[0].source.kind == "op_output"
    assert profile.updates[0].kind == "set_state"
    assert profile.updates[1].kind == "append_sequence"
    assert profile.updates[2].kind == "append_round"
    assert profile.updates[3].kind == "append_round_part"
    assert profile.updates[3].part_name == "tool_calls"
    assert profile.updates[3].phase_name == "tool_calls"
    assert profile.extractor == "writer_extract"


def test_tool_and_host_profiles_preserve_attrs_emits_and_resources() -> None:
    graph = StateGraph(LowerableState)

    @tool_node(
        reads=("history",),
        writes=("scratch",),
        tool_name="search",
        impl="tool_impl",
        attrs={"tool": "search"},
        emits=[emit("tool_result")],
        resource_refs=[resource_ref("external:///search", mode="write")],
        inputs=[input_binding("query", state_source("scratch"))],
    )
    def search(state: LowerableState) -> dict:
        return {"scratch": "ok"}

    @host_node(
        reads=("scratch",),
        writes=("items",),
        impl="postprocess",
        attrs={"custom": "postprocess"},
        emits=[emit("rows")],
        updates=[set_state_update("scratch", state_source("scratch"))],
        resource_refs=[resource_ref("external:///host", mode="read")],
    )
    def postprocess(state: LowerableState) -> dict:
        return {"items": ["done"]}

    graph.add_node("search", search, metadata={"existing": "value"})
    graph.add_node("postprocess", postprocess)

    search_meta = graph.nodes["search"].metadata
    assert search_meta is not None
    assert search_meta["existing"] == "value"
    search_profile = get_node_profile(search_meta)
    assert search_profile is not None
    assert search_profile.kind == "tool"
    assert search_profile.tool_name == "search"
    assert search_profile.resource_refs[0].uri == "external:///search"
    assert search_profile.inputs[0].name == "query"

    host_profile = get_node_profile(graph.nodes["postprocess"].metadata)
    assert host_profile is not None
    assert host_profile.kind == "host"
    assert host_profile.impl == "postprocess"
    assert host_profile.emits[0].name == "rows"
    assert host_profile.updates[0].kind == "set_state"


def test_callable_instances_are_wrapped_without_manual_metadata() -> None:
    graph = StateGraph(LowerableState)

    class ModelStep:
        def __call__(self, state: LowerableState) -> dict:
            return {"history": ["wrapped"]}

    profiled = llm_node(
        reads=("history",),
        writes=("history",),
        model="gpt-class",
        prompt_spec=_writer_prompt(),
    )(ModelStep())

    graph.add_node("model_step", profiled)

    profile = get_node_profile(graph.nodes["model_step"].metadata)
    assert profile is not None
    assert profile.kind == "llm"
    assert profile.model == "gpt-class"
    assert graph.nodes["model_step"].input_schema is LowerableState


def test_route_profiles_preserve_bind_result_and_targets() -> None:
    graph = StateGraph(LowerableState)

    @host_node(writes=("items",), impl="seed")
    def seed(state: LowerableState) -> dict:
        return {"items": ["a", "b"]}

    @host_node(reads=("items",), writes=("scratch",), impl="worker")
    def worker(state: LowerableState) -> dict:
        return {"scratch": "done"}

    @fanout_route(
        source_key="items",
        bind="item",
        body_node="worker",
        join_node="join",
        result_name="results",
    )
    def route(state: LowerableState):
        return [Send("worker", item) for item in state["items"]]

    graph.add_node("seed", seed)
    graph.add_node("worker", worker)
    graph.add_conditional_edges("seed", route)

    branch = graph.branches["seed"]["route"]
    route_profile = get_route_profile(branch.metadata)
    assert route_profile is not None
    assert route_profile.kind == "fanout"
    assert route_profile.source_key == "items"
    assert route_profile.bind == "item"
    assert route_profile.body_node == "worker"
    assert route_profile.join_node == "join"
    assert route_profile.result_name == "results"
    assert branch.metadata is not None
    assert LOWERING_PROFILE_METADATA_KEY in branch.metadata


def test_branch_route_profiles_preserve_predicate_contract() -> None:
    graph = StateGraph(LowerableState)

    @host_node(impl="seed")
    def seed(state: LowerableState) -> dict:
        return {"items": ["x"]}

    @branch_route(source_key="items", predicate="seq_empty", true_case="finish")
    def route(state: LowerableState) -> str:
        return "finish" if not state["items"] else "continue"

    graph.add_node("seed", seed)
    graph.add_conditional_edges("seed", route, {"finish": "__end__", "continue": "seed"})

    branch = graph.branches["seed"]["route"]
    route_profile = get_route_profile(branch.metadata)
    assert route_profile is not None
    assert route_profile.kind == "branch"
    assert route_profile.source_key == "items"
    assert route_profile.predicate == "seq_empty"
    assert route_profile.true_case == "finish"


def test_state_profiles_are_recoverable_from_schema_annotations() -> None:
    profiles = get_state_profiles(LowerableState)

    assert profiles["history"].kind == "transcript"
    assert profiles["history"].prompt_hot_path is True

    objective = profiles["objective"]
    assert objective.kind == "state"
    assert objective.prompt_hot_path is True
    assert objective.schema == record_schema({"text": text_schema()})

    items = profiles["items"]
    assert items.kind == "sequence"
    assert items.replayable is True
    assert items.append_only is True
    assert items.immutable_items is True
    assert items.cohort_shared_fields == ("target_language",)
    assert "scratch" not in profiles


def test_route_profiles_survive_compile_builder_round_trip() -> None:
    graph = StateGraph(LowerableState)

    def start(state: LowerableState) -> dict:
        return {"items": ["x"]}

    @fanout_route(
        source_key="items",
        bind="item",
        body_node="worker",
        join_node="join",
        result_name="translations",
    )
    def route(state: LowerableState):
        return [Send("worker", item) for item in state["items"]]

    def worker(state: str) -> dict:
        return {"history": ["ok"]}

    graph.add_node("start", start)
    graph.add_node("worker", worker)
    graph.add_edge(START, "start")
    graph.add_conditional_edges("start", route)
    compiled = graph.compile()

    branch = compiled.builder.branches["start"]["route"]
    route_profile = get_route_profile(branch.metadata)
    assert route_profile is not None
    assert route_profile.kind == "fanout"
    assert route_profile.result_name == "translations"


def test_llm_node_rejects_missing_structured_prompt_spec() -> None:
    with pytest.raises(TypeError):

        @llm_node(reads=("history",), writes=("history",), model="demo")  # type: ignore[call-arg]
        def invalid(state: LowerableState) -> dict:
            return {"history": ["x"]}


def test_replay_route_rejects_missing_required_metadata() -> None:
    with pytest.raises(ValueError, match="fanout route requires non-empty body_node"):

        @fanout_route(  # type: ignore[arg-type]
            source_key="items",
            bind="item",
            body_node="",
            join_node="join",
        )
        def invalid(state: LowerableState):
            return [Send("worker", item) for item in state["items"]]


def test_state_profile_rejects_conflicting_markers() -> None:
    class BadState(TypedDict):
        scratch: Annotated[str, transcript_state(), opaque_state()]

    with pytest.raises(ValueError, match="multiple lowering StateProfile markers"):
        get_state_profiles(BadState)


def test_opaque_state_rejects_prompt_hot_path() -> None:
    with pytest.raises(ValueError, match="opaque_state may not declare prompt_hot_path=True"):
        opaque_state(prompt_hot_path=True)
