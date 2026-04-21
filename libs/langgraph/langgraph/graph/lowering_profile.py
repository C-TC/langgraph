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
    kind: Literal["literal", "state", "transcript", "sequence", "binding", "replay_result"]
    ref: str | None = None
    value: Any = None

    def __post_init__(self) -> None:
        if self.kind == "literal":
            if self.ref is not None:
                raise ValueError("literal prompt sources may not declare ref")
            return
        if not self.ref:
            raise ValueError(f"{self.kind} prompt source requires non-empty ref")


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
class EmitSpec:
    name: str
    kind: Literal["seg", "val"] = "seg"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("emit name must be non-empty")


@dataclass(frozen=True, slots=True)
class UpdateSpec:
    kind: Literal["set_state", "append_round"]
    target: str
    source: PromptSourceSpec | None = None
    round_spec: PromptRoundSpec | None = None

    def __post_init__(self) -> None:
        if not self.target:
            raise ValueError("update target must be non-empty")
        if self.kind == "set_state" and self.source is None:
            raise ValueError("set_state update requires a source")
        if self.kind == "append_round" and self.round_spec is None:
            raise ValueError("append_round update requires a round spec")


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


@dataclass(frozen=True, slots=True)
class RouteProfile:
    kind: Literal["branch", "fanout", "foreach"]
    source_key: str | None = None
    bind: str | None = None
    result_name: str | None = None
    body_node: str | None = None
    join_node: str | None = None
    next_node: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "branch":
            return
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
    kind: Literal["transcript", "sequence", "opaque"]
    prompt_hot_path: bool = False
    replayable: bool = False
    append_only: bool = False
    immutable_items: bool = False

    def __post_init__(self) -> None:
        if self.kind == "opaque" and self.prompt_hot_path:
            raise ValueError("opaque_state may not declare prompt_hot_path=True")


def _tupled(values: Sequence[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    return tuple(values)


def _tupled_objs[T](values: Sequence[T] | None) -> tuple[T, ...]:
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


def state_source(key: str) -> PromptSourceSpec:
    return PromptSourceSpec(kind="state", ref=key)


def transcript_source(key: str) -> PromptSourceSpec:
    return PromptSourceSpec(kind="transcript", ref=key)


def sequence_source(key: str) -> PromptSourceSpec:
    return PromptSourceSpec(kind="sequence", ref=key)


def binding_source(name: str) -> PromptSourceSpec:
    return PromptSourceSpec(kind="binding", ref=name)


def replay_result_source(name: str) -> PromptSourceSpec:
    return PromptSourceSpec(kind="replay_result", ref=name)


def input_binding(name: str, source: PromptSourceSpec) -> InputBindingSpec:
    return InputBindingSpec(name=name, source=source)


def emit(name: str, *, kind: Literal["seg", "val"] = "seg") -> EmitSpec:
    return EmitSpec(name=name, kind=kind)


def set_state_update(target: str, source: PromptSourceSpec) -> UpdateSpec:
    return UpdateSpec(kind="set_state", target=target, source=source)


def append_round_update(target: str, round_spec: PromptRoundSpec) -> UpdateSpec:
    return UpdateSpec(kind="append_round", target=target, round_spec=round_spec)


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


def branch_route(*, next_node: str | None = None) -> Callable[[F], F]:
    profile = RouteProfile(kind="branch", next_node=next_node)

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


def sequence_state(
    *,
    prompt_hot_path: bool = False,
    replayable: bool = True,
    append_only: bool = False,
    immutable_items: bool = False,
) -> StateProfile:
    return StateProfile(
        kind="sequence",
        prompt_hot_path=prompt_hot_path,
        replayable=replayable,
        append_only=append_only,
        immutable_items=immutable_items,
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
