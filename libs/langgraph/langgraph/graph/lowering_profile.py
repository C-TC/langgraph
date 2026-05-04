from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Literal, TypeVar, get_type_hints

LOWERING_PROFILE_METADATA_KEY = "__langgraph_lowering_profile__"

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True, slots=True)
class PromptSourceSpec:
    kind: Literal["literal", "state", "transcript", "sequence", "binding", "replay_result", "op_output"]
    ref: str | None = None
    path: tuple[str | int, ...] = ()
    output_name: str | None = None
    value: Any = None

    def __post_init__(self) -> None:
        if self.kind == "literal":
            if self.ref is not None or self.output_name is not None or self.path:
                raise ValueError("literal prompt sources may not declare ref/output/path")
            return
        if self.kind == "op_output":
            if not self.ref:
                raise ValueError("op_output prompt source requires non-empty node ref")
            if not self.output_name:
                raise ValueError("op_output prompt source requires non-empty output_name")
            return
        if not self.ref:
            raise ValueError(f"{self.kind} prompt source requires non-empty ref")
        if self.output_name is not None:
            raise ValueError(f"{self.kind} prompt source may not declare output_name")
        for step in self.path:
            if not isinstance(step, str | int):
                raise ValueError("prompt source path steps must be str or int")
            if isinstance(step, int) and step < 0:
                raise ValueError("prompt source item path indices must be non-negative")


@dataclass(frozen=True, slots=True)
class PromptPartSpec:
    name: str
    source: PromptSourceSpec

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("prompt part name must be non-empty")


@dataclass(frozen=True, slots=True)
class PromptRoundSpec:
    name: str
    role: str
    renderer: str
    parts: tuple[PromptPartSpec, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("prompt round name must be non-empty")
        if not self.role:
            raise ValueError("prompt round role must be non-empty")
        if not self.renderer:
            raise ValueError("prompt round renderer must be non-empty")
        if not self.parts:
            raise ValueError("prompt round must declare at least one part")


@dataclass(frozen=True, slots=True)
class PromptSpec:
    template_id: str
    rounds: tuple[PromptRoundSpec, ...]

    def __post_init__(self) -> None:
        if not self.template_id:
            raise ValueError("prompt template id must be non-empty")
        if not self.rounds:
            raise ValueError("prompt spec must declare at least one round")


@dataclass(frozen=True, slots=True)
class InputBindingSpec:
    name: str
    source: PromptSourceSpec

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("input binding name must be non-empty")


@dataclass(frozen=True, slots=True)
class OutputFieldSpec:
    name: str
    schema: OutputSchemaSpec

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("output schema field name must be non-empty")


@dataclass(frozen=True, slots=True)
class OutputSchemaSpec:
    kind: Literal["text", "record", "seq", "optional"]
    fields: tuple[OutputFieldSpec, ...] = ()
    item: OutputSchemaSpec | None = None

    def __post_init__(self) -> None:
        if self.kind == "text":
            if self.fields or self.item is not None:
                raise ValueError("text output schema may not declare fields or item")
            return
        if self.kind == "record":
            if not self.fields:
                raise ValueError("record output schema requires at least one field")
            if self.item is not None:
                raise ValueError("record output schema may not declare item")
            names = [field.name for field in self.fields]
            if len(names) != len(set(names)):
                raise ValueError("record output schema fields must be unique")
            return
        if self.kind in {"seq", "optional"}:
            if self.fields:
                raise ValueError(f"{self.kind} output schema may not declare fields")
            if self.item is None:
                raise ValueError(f"{self.kind} output schema requires item")
            return
        raise ValueError(f"unsupported output schema kind {self.kind!r}")


@dataclass(frozen=True, slots=True)
class EmitSpec:
    name: str
    kind: Literal["seg", "val"] = "seg"
    schema: OutputSchemaSpec | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("emit name must be non-empty")


@dataclass(frozen=True, slots=True)
class OutputPhaseSpec:
    phase_name: str
    output_name: str
    optional: bool = False

    def __post_init__(self) -> None:
        if not self.phase_name:
            raise ValueError("output phase name must be non-empty")
        if not self.output_name:
            raise ValueError("output phase output_name must be non-empty")


@dataclass(frozen=True, slots=True)
class UpdateSpec:
    kind: Literal["set_state", "append_round", "append_round_part", "append_sequence"]
    target: str
    source: PromptSourceSpec | None = None
    round_spec: PromptRoundSpec | None = None
    target_round: Literal["last_round"] | None = None
    part_name: str | None = None
    phase_name: str | None = None

    def __post_init__(self) -> None:
        if not self.target:
            raise ValueError("update target must be non-empty")
        if self.kind == "set_state" and self.source is None:
            raise ValueError("set_state update requires a source")
        if self.kind == "append_sequence" and self.source is None:
            raise ValueError("append_sequence update requires a source")
        if self.kind == "append_round" and self.round_spec is None:
            raise ValueError("append_round update requires a round spec")
        if self.kind == "append_round_part":
            if self.source is None:
                raise ValueError("append_round_part update requires a source")
            if self.target_round != "last_round":
                raise ValueError("append_round_part update currently requires target_round='last_round'")
            if not self.part_name:
                raise ValueError("append_round_part update requires non-empty part_name")
        elif self.phase_name is not None:
            raise ValueError("phase_name is only valid for append_round_part updates")


@dataclass(frozen=True, slots=True)
class ResourceRefSpec:
    uri: str
    mode: Literal["read", "write", "read_write"] = "read"

    def __post_init__(self) -> None:
        if not self.uri:
            raise ValueError("resource ref uri must be non-empty")


@dataclass(frozen=True, slots=True)
class NodeProfile:
    kind: Literal["llm", "tool", "host"]
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)
    emits: tuple[EmitSpec, ...] = ()
    output_phases: tuple[OutputPhaseSpec, ...] = ()
    updates: tuple[UpdateSpec, ...] = ()
    resource_refs: tuple[ResourceRefSpec, ...] = ()
    extractor: str | None = None
    prompt_spec: PromptSpec | None = None
    inputs: tuple[InputBindingSpec, ...] = ()
    model: str | None = None
    tool_name: str | None = None
    impl: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "llm" and self.prompt_spec is None:
            raise ValueError("llm node requires structured prompt_spec")
        emit_names = {emit.name for emit in self.emits}
        for phase in self.output_phases:
            if phase.output_name not in emit_names:
                raise ValueError(
                    f"output phase {phase.phase_name!r} references unknown emit {phase.output_name!r}"
                )


@dataclass(frozen=True, slots=True)
class RouteProfile:
    kind: Literal["branch", "fanout", "foreach"]
    source_key: str | None = None
    predicate: Literal["seq_empty"] | None = None
    true_case: str | None = None
    bind: str | None = None
    result_name: str | None = None
    body_node: str | None = None
    join_node: str | None = None
    next_node: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "branch":
            if self.predicate is None:
                if self.source_key is not None or self.true_case is not None:
                    raise ValueError("plain branch routes may not declare source_key or true_case without predicate")
                return
            if self.predicate != "seq_empty":
                raise ValueError(f"unsupported branch predicate {self.predicate!r}")
            if not self.source_key:
                raise ValueError("predicate branch route requires non-empty source_key")
            if not self.true_case:
                raise ValueError("predicate branch route requires non-empty true_case")
            return
        if self.predicate is not None or self.true_case is not None:
            raise ValueError(f"{self.kind} route may not declare branch-only predicate fields")
        if not self.source_key:
            raise ValueError(f"{self.kind} route requires non-empty source_key")
        if not self.bind:
            raise ValueError(f"{self.kind} route requires non-empty bind")
        if not self.body_node:
            raise ValueError(f"{self.kind} route requires non-empty body_node")
        if self.kind == "fanout" and not self.join_node:
            raise ValueError("fanout route requires non-empty join_node")
        if self.kind == "foreach" and not self.next_node:
            raise ValueError("foreach route requires non-empty next_node")


@dataclass(frozen=True, slots=True)
class StateProfile:
    kind: Literal["state", "transcript", "sequence", "opaque"]
    prompt_hot_path: bool = False
    replayable: bool = False
    append_only: bool = False
    immutable_items: bool = False
    item_schema: OutputSchemaSpec | None = None
    schema: OutputSchemaSpec | None = None
    cohort_shared_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind == "opaque" and self.prompt_hot_path:
            raise ValueError("opaque_state may not declare prompt_hot_path=True")
        if self.kind != "sequence" and self.item_schema is not None:
            raise ValueError("item_schema is only valid for sequence_state")
        if self.kind != "state" and self.schema is not None:
            raise ValueError("schema is only valid for state_profile")
        if self.kind != "sequence" and self.cohort_shared_fields:
            raise ValueError("cohort_shared_fields is only valid for sequence_state")
        if len(self.cohort_shared_fields) != len(set(self.cohort_shared_fields)):
            raise ValueError("cohort_shared_fields must be unique")
        for field_name in self.cohort_shared_fields:
            if not field_name:
                raise ValueError("cohort_shared_fields entries must be non-empty")


def _tupled(values: Sequence[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    return tuple(values)


T = TypeVar("T")


def _tupled_objs(values: Sequence[T] | None) -> tuple[T, ...]:
    if values is None:
        return ()
    return tuple(values)


def _attach_profile(func: F, profile: NodeProfile | RouteProfile) -> F:
    wrapped = _wrap_callable(func)
    setattr(wrapped, LOWERING_PROFILE_METADATA_KEY, profile)
    return wrapped


def _wrap_callable(func: F) -> F:
    if inspect.isfunction(func) or inspect.ismethod(func):
        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapped(*args: Any, **kwargs: Any) -> Any:
                return await func(*args, **kwargs)

            return async_wrapped  # type: ignore[return-value]

        @wraps(func)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        return wrapped  # type: ignore[return-value]

    target = getattr(func, "__call__", func)
    annotations = getattr(target, "__annotations__", None) or {}
    signature = inspect.signature(target)
    name = getattr(func, "name", getattr(func, "__name__", func.__class__.__name__))

    if inspect.iscoroutinefunction(target):

        async def async_wrapped(*args: Any, **kwargs: Any) -> Any:
            return await func(*args, **kwargs)

        async_wrapped.__name__ = name
        async_wrapped.__qualname__ = name
        async_wrapped.__annotations__ = annotations
        async_wrapped.__signature__ = signature  # type: ignore[attr-defined]
        async_wrapped.__wrapped__ = func  # type: ignore[attr-defined]
        return async_wrapped  # type: ignore[return-value]

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    wrapped.__name__ = name
    wrapped.__qualname__ = name
    wrapped.__annotations__ = annotations
    wrapped.__signature__ = signature  # type: ignore[attr-defined]
    wrapped.__wrapped__ = func  # type: ignore[attr-defined]
    return wrapped  # type: ignore[return-value]


def prompt_template(template_id: str, *rounds: PromptRoundSpec) -> PromptSpec:
    return PromptSpec(template_id=template_id, rounds=tuple(rounds))


def prompt_round(
    name: str,
    *,
    role: str,
    renderer: str,
    parts: Sequence[PromptPartSpec],
) -> PromptRoundSpec:
    return PromptRoundSpec(name=name, role=role, renderer=renderer, parts=tuple(parts))


def prompt_part(name: str, source: PromptSourceSpec) -> PromptPartSpec:
    return PromptPartSpec(name=name, source=source)


def literal_source(value: Any) -> PromptSourceSpec:
    return PromptSourceSpec(kind="literal", value=value)


def state_source(key: str, *, path: Sequence[str | int] = ()) -> PromptSourceSpec:
    return PromptSourceSpec(kind="state", ref=key, path=tuple(path))


def transcript_source(key: str, *, path: Sequence[str | int] = ()) -> PromptSourceSpec:
    return PromptSourceSpec(kind="transcript", ref=key, path=tuple(path))


def sequence_source(key: str, *, path: Sequence[str | int] = ()) -> PromptSourceSpec:
    return PromptSourceSpec(kind="sequence", ref=key, path=tuple(path))


def binding_source(name: str, *, path: Sequence[str | int] = ()) -> PromptSourceSpec:
    return PromptSourceSpec(kind="binding", ref=name, path=tuple(path))


def replay_result_source(name: str, *, path: Sequence[str | int] = ()) -> PromptSourceSpec:
    return PromptSourceSpec(kind="replay_result", ref=name, path=tuple(path))


def op_output_source(node_id: str, output_name: str) -> PromptSourceSpec:
    return PromptSourceSpec(kind="op_output", ref=node_id, output_name=output_name)


def input_binding(name: str, source: PromptSourceSpec) -> InputBindingSpec:
    return InputBindingSpec(name=name, source=source)


def text_schema() -> OutputSchemaSpec:
    return OutputSchemaSpec(kind="text")


def record_schema(fields: dict[str, OutputSchemaSpec]) -> OutputSchemaSpec:
    return OutputSchemaSpec(
        kind="record",
        fields=tuple(OutputFieldSpec(name=name, schema=schema) for name, schema in fields.items()),
    )


def seq_schema(item: OutputSchemaSpec) -> OutputSchemaSpec:
    return OutputSchemaSpec(kind="seq", item=item)


def optional_schema(item: OutputSchemaSpec) -> OutputSchemaSpec:
    return OutputSchemaSpec(kind="optional", item=item)


def emit(name: str, *, kind: Literal["seg", "val"] = "seg", schema: OutputSchemaSpec | None = None) -> EmitSpec:
    return EmitSpec(name=name, kind=kind, schema=schema)


def output_phase(phase_name: str, output_name: str, *, optional: bool = False) -> OutputPhaseSpec:
    return OutputPhaseSpec(phase_name=phase_name, output_name=output_name, optional=optional)


def set_state_update(target: str, source: PromptSourceSpec) -> UpdateSpec:
    return UpdateSpec(kind="set_state", target=target, source=source)


def append_sequence_update(target: str, source: PromptSourceSpec) -> UpdateSpec:
    return UpdateSpec(kind="append_sequence", target=target, source=source)


def append_round_update(target: str, round_spec: PromptRoundSpec) -> UpdateSpec:
    return UpdateSpec(kind="append_round", target=target, round_spec=round_spec)


def append_round_part_update(
    target: str,
    part_name: str,
    source: PromptSourceSpec,
    *,
    phase_name: str | None = None,
) -> UpdateSpec:
    return UpdateSpec(
        kind="append_round_part",
        target=target,
        source=source,
        target_round="last_round",
        part_name=part_name,
        phase_name=phase_name,
    )


def resource_ref(uri: str, *, mode: Literal["read", "write", "read_write"] = "read") -> ResourceRefSpec:
    return ResourceRefSpec(uri=uri, mode=mode)


def llm_node(
    *,
    reads: Sequence[str] | None = None,
    writes: Sequence[str] | None = None,
    model: str | None = None,
    prompt_spec: PromptSpec,
    attrs: dict[str, Any] | None = None,
    emits: Sequence[EmitSpec] | None = None,
    output_phases: Sequence[OutputPhaseSpec] | None = None,
    updates: Sequence[UpdateSpec] | None = None,
    resource_refs: Sequence[ResourceRefSpec] | None = None,
    extractor: str | None = None,
    inputs: Sequence[InputBindingSpec] | None = None,
) -> Callable[[F], F]:
    profile = NodeProfile(
        kind="llm",
        reads=_tupled(reads),
        writes=_tupled(writes),
        attrs=dict(attrs or {}),
        emits=_tupled_objs(emits),
        output_phases=_tupled_objs(output_phases),
        updates=_tupled_objs(updates),
        resource_refs=_tupled_objs(resource_refs),
        extractor=extractor,
        prompt_spec=prompt_spec,
        inputs=_tupled_objs(inputs),
        model=model,
    )

    def decorator(func: F) -> F:
        return _attach_profile(func, profile)

    return decorator


def tool_node(
    *,
    reads: Sequence[str] | None = None,
    writes: Sequence[str] | None = None,
    tool_name: str,
    impl: str | None = None,
    attrs: dict[str, Any] | None = None,
    emits: Sequence[EmitSpec] | None = None,
    updates: Sequence[UpdateSpec] | None = None,
    resource_refs: Sequence[ResourceRefSpec] | None = None,
    extractor: str | None = None,
    inputs: Sequence[InputBindingSpec] | None = None,
) -> Callable[[F], F]:
    profile = NodeProfile(
        kind="tool",
        reads=_tupled(reads),
        writes=_tupled(writes),
        attrs=dict(attrs or {}),
        emits=_tupled_objs(emits),
        updates=_tupled_objs(updates),
        resource_refs=_tupled_objs(resource_refs),
        extractor=extractor,
        inputs=_tupled_objs(inputs),
        tool_name=tool_name,
        impl=impl,
    )

    def decorator(func: F) -> F:
        return _attach_profile(func, profile)

    return decorator


def host_node(
    *,
    reads: Sequence[str] | None = None,
    writes: Sequence[str] | None = None,
    impl: str | None = None,
    attrs: dict[str, Any] | None = None,
    emits: Sequence[EmitSpec] | None = None,
    updates: Sequence[UpdateSpec] | None = None,
    resource_refs: Sequence[ResourceRefSpec] | None = None,
    extractor: str | None = None,
    inputs: Sequence[InputBindingSpec] | None = None,
) -> Callable[[F], F]:
    profile = NodeProfile(
        kind="host",
        reads=_tupled(reads),
        writes=_tupled(writes),
        attrs=dict(attrs or {}),
        emits=_tupled_objs(emits),
        updates=_tupled_objs(updates),
        resource_refs=_tupled_objs(resource_refs),
        extractor=extractor,
        inputs=_tupled_objs(inputs),
        impl=impl,
    )

    def decorator(func: F) -> F:
        return _attach_profile(func, profile)

    return decorator


def branch_route(
    *,
    next_node: str | None = None,
    source_key: str | None = None,
    predicate: Literal["seq_empty"] | None = None,
    true_case: str | None = None,
) -> Callable[[F], F]:
    profile = RouteProfile(
        kind="branch",
        source_key=source_key,
        predicate=predicate,
        true_case=true_case,
        next_node=next_node,
    )

    def decorator(func: F) -> F:
        return _attach_profile(func, profile)

    return decorator


def fanout_route(
    *,
    source_key: str,
    bind: str,
    body_node: str,
    join_node: str,
    result_name: str | None = None,
) -> Callable[[F], F]:
    profile = RouteProfile(
        kind="fanout",
        source_key=source_key,
        bind=bind,
        body_node=body_node,
        join_node=join_node,
        result_name=result_name,
    )

    def decorator(func: F) -> F:
        return _attach_profile(func, profile)

    return decorator


def foreach_route(
    *,
    source_key: str,
    bind: str,
    body_node: str,
    next_node: str,
    result_name: str | None = None,
) -> Callable[[F], F]:
    profile = RouteProfile(
        kind="foreach",
        source_key=source_key,
        bind=bind,
        body_node=body_node,
        next_node=next_node,
        result_name=result_name,
    )

    def decorator(func: F) -> F:
        return _attach_profile(func, profile)

    return decorator


def transcript_state(*, prompt_hot_path: bool = True) -> StateProfile:
    return StateProfile(kind="transcript", prompt_hot_path=prompt_hot_path)


def state_profile(
    *,
    prompt_hot_path: bool = False,
    schema: OutputSchemaSpec | None = None,
) -> StateProfile:
    return StateProfile(kind="state", prompt_hot_path=prompt_hot_path, schema=schema)


def sequence_state(
    *,
    prompt_hot_path: bool = False,
    replayable: bool = True,
    append_only: bool = False,
    immutable_items: bool = False,
    item_schema: OutputSchemaSpec | None = None,
    cohort_shared_fields: Sequence[str] = (),
) -> StateProfile:
    return StateProfile(
        kind="sequence",
        prompt_hot_path=prompt_hot_path,
        replayable=replayable,
        append_only=append_only,
        immutable_items=immutable_items,
        item_schema=item_schema,
        cohort_shared_fields=tuple(cohort_shared_fields),
    )


def opaque_state(*, prompt_hot_path: bool = False) -> StateProfile:
    return StateProfile(kind="opaque", prompt_hot_path=prompt_hot_path)


def get_attached_profile(obj: Any) -> NodeProfile | RouteProfile | None:
    direct = getattr(obj, LOWERING_PROFILE_METADATA_KEY, None)
    if direct is not None:
        return direct
    for attr in ("func", "afunc", "__wrapped__"):
        inner = getattr(obj, attr, None)
        if inner is None:
            continue
        profile = getattr(inner, LOWERING_PROFILE_METADATA_KEY, None)
        if profile is not None:
            return profile
    return None


def merge_node_metadata(
    metadata: dict[str, Any] | None,
    profile: NodeProfile | None,
) -> dict[str, Any] | None:
    if profile is None:
        return metadata
    merged = dict(metadata or {})
    merged[LOWERING_PROFILE_METADATA_KEY] = profile
    return merged


def get_node_profile(metadata: dict[str, Any] | None) -> NodeProfile | None:
    if metadata is None:
        return None
    profile = metadata.get(LOWERING_PROFILE_METADATA_KEY)
    return profile if isinstance(profile, NodeProfile) else None


def get_route_profile(metadata: dict[str, Any] | None) -> RouteProfile | None:
    if metadata is None:
        return None
    profile = metadata.get(LOWERING_PROFILE_METADATA_KEY)
    return profile if isinstance(profile, RouteProfile) else None


def get_state_profiles(schema: type[Any]) -> dict[str, StateProfile]:
    profiles: dict[str, StateProfile] = {}
    for field_name, field_type in get_type_hints(schema, include_extras=True).items():
        profile = _extract_state_profile(field_type)
        if profile is not None:
            profiles[field_name] = profile
    return profiles


def _extract_state_profile(field_type: Any) -> StateProfile | None:
    metadata = getattr(field_type, "__metadata__", None)
    if not metadata:
        return None
    state_profiles = [item for item in metadata if isinstance(item, StateProfile)]
    if len(state_profiles) > 1:
        raise ValueError("state field may not declare multiple lowering StateProfile markers")
    return state_profiles[0] if state_profiles else None
