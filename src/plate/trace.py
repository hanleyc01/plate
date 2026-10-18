"""Tracing an encoding into the graph of vector-symbols it is made of.

An encoded program is a single vector-symbol, but reading it back walks a
graph: a node's tag is recognised, its body is unbound into list cells, each
cell's head is cleaned up and its tail dereferenced. `Tracer` takes that walk
the way `Decoder` does, and records every vector-symbol it meets along with
how well it was recognised, so that the graph can be drawn and the places an
encoding degrades can be seen.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from . import syntax, vsa
from .decoder import DecodeError, Decoder
from .encoder import encoder as encoding
from .memory import VSAAssociative, noise_threshold

__all__ = ["Binding", "Definition", "Trace", "TraceEdge", "TraceNode", "Tracer"]

SUMMARY_LENGTH = 40
"""How many characters of a definition's value its summary shows."""


def _show(datum: syntax.Datum) -> str:
    """A datum in the syntax of the language."""
    match datum:
        # bool is a subclass of int, so it is tested first.
        case bool():
            return "#t" if datum else "#f"
        case int() | syntax.Symbol():
            return str(datum)
        case tuple():
            return "(" + " ".join(_show(item) for item in datum) + ")"


type Kind = Literal["node", "parameters", "cell", "nil", "atom", "lost"]
"""What a vector-symbol in a trace is.

-   `node`: an encoded node, recognised by its tag.
-   `parameters`: a lambda's parameter list, marked with `__parameters`.
-   `cell`: a list cell, untagged.
-   `nil`: the empty list, ending a walk down a list.
-   `atom`: an untagged name, such as a parameter or a primitive's `op`.
-   `lost`: something that should have been recovered but was not.
"""

type Role = Literal["body", "car", "cdr"]
"""How a vector-symbol was reached from its parent: as the body of a tagged
node with the tag taken off, as the head of a cell, or as its tail.
"""


@dataclass
class TraceNode:
    """One vector-symbol met while tracing.

    Args:
        id (int): Its index in `Trace.nodes`.
        kind (Kind): What it is.
        label (str): A short description, such as `Integer 42`.
        score (float | None): How well it was recognised, against the trace's
            `threshold`: the similarity to its tag for a `node`, to its value
            for an atom, or to `nil` for a `nil`. `None` where there is
            nothing to recognise, as for a cell.
        norm (float): Its Euclidean norm.
        detail (dict[str, Any]): Anything else worth showing.
    """

    id: int
    kind: Kind
    label: str
    score: float | None
    norm: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceEdge:
    """How one vector-symbol was reached from another.

    Args:
        source (int): The parent's id.
        target (int): The child's id.
        role (Role): How the child was reached.
        score (float | None): The activation it was recovered with, `None`
            where nothing was recovered, as for a body, which is exact.
    """

    source: int
    target: int
    role: Role
    score: float | None


type Scope = Literal["parameter", "program", "global", "unbound"]
"""Where a variable was found, innermost first: a parameter of an enclosing
lambda, a name defined earlier in the traced program, a definition in the
environment, or nowhere.
"""


@dataclass
class Binding:
    """What a variable in a trace refers to.

    Under dynamic scoping a variable is only resolved when its form runs, so
    this is where it would be found if it ran with no caller between it and
    the top level. A parameter is bound by whoever calls the lambda.

    Args:
        name (str): The variable's name.
        scope (Scope): Where it was found.
        target (int | None): The id of the node it was found at, for a
            `parameter` or `program` binding, or the index into
            `Trace.environment` for a `global` one.
        score (float | None): How well the name matched the one it was found
            under.
        runner_up (str | None): For a `global` binding, the next nearest
            definition's name, and `runner_up_score` how well it matched.
    """

    name: str
    scope: Scope
    target: int | None = None
    score: float | None = None
    runner_up: str | None = None
    runner_up_score: float | None = None


@dataclass
class Definition:
    """A definition in the environment, as the trace summarises it.

    Args:
        name (str): The name it is defined under, read back from its key.
        name_score (float | None): How well the key matched that name.
        summary (str): A short description of its value.
        score (float | None): The weakest score met in its value's trace.
        trace (Trace): The value's own trace.
    """

    name: str
    name_score: float | None
    summary: str
    score: float | None
    trace: Trace


def _clean(value: Any) -> Any:
    """`value` as plain JSON data, with floats rounded and non-finite ones
    made `None`.
    """
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, Binding):
        return _clean(value.__dict__)
    return value


@dataclass
class Trace:
    """The graph of an encoding, rooted at node `0`.

    Args:
        nodes (list[TraceNode]): Every vector-symbol met, by id. Empty for a
            trace of the environment alone.
        edges (list[TraceEdge]): How each was reached. Every node but the root
            has exactly one incoming edge, so the graph is a tree.
        threshold (float): The score a match must beat to be believed.
        settings (dict[str, Any]): The encoder's settings, for display.
        environment (list[Definition]): The definitions variables can refer
            to, if an environment was given.
        memory (dict[str, int]): How full the encoder's memories are.
    """

    nodes: list[TraceNode]
    edges: list[TraceEdge]
    threshold: float
    settings: dict[str, Any]
    environment: list[Definition] = field(default_factory=list)
    memory: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """The trace as plain data, ready for `json.dumps`."""
        return _clean(
            {
                "threshold": self.threshold,
                "settings": self.settings,
                "memory": self.memory,
                "nodes": [
                    {
                        "id": node.id,
                        "kind": node.kind,
                        "label": node.label,
                        "score": node.score,
                        "norm": node.norm,
                        "detail": node.detail,
                    }
                    for node in self.nodes
                ],
                "edges": [
                    {
                        "source": edge.source,
                        "target": edge.target,
                        "role": edge.role,
                        "score": edge.score,
                    }
                    for edge in self.edges
                ],
                "environment": [
                    {
                        "name": definition.name,
                        "name_score": definition.name_score,
                        "summary": definition.summary,
                        "score": definition.score,
                        "trace": definition.trace.to_json(),
                    }
                    for definition in self.environment
                ],
            }
        )


# The node classes whose body is a list of encoded nodes, every item alike.
_LISTS = (
    syntax.DefineBlock,
    syntax.If,
    syntax.Sequence,
    syntax.Application,
    syntax.Program,
    syntax.Quote,
    syntax.Quasiquote,
    syntax.Unquote,
    tuple,
)


@dataclass
class Tracer[V: vsa.VSA[Any]]:
    """Traces encodings made by `encoder`.

    Like `Decoder`, it holds the encoder whose codebook it reads against and
    never modifies it.

    Args:
        encoder (Encoder): The encoder whose encodings are traced.
        limit (int): Defaults to `200`, how many cells to walk down one list
            before giving up, so that a corrupted tail cannot loop forever.
    """

    encoder: encoding.Encoder[V]
    limit: int = 200

    _decoder: Decoder[V] = field(init=False, repr=False)
    _nodes: list[TraceNode] = field(init=False, repr=False, default_factory=list)
    _edges: list[TraceEdge] = field(init=False, repr=False, default_factory=list)
    # For resolving variables: the environment's keys and names, the
    # parameters of each enclosing lambda, innermost last, and the names the
    # traced program has defined so far, each with the node it was traced at.
    _globals: list[tuple[str, V]] = field(init=False, repr=False, default_factory=list)
    _scopes: list[list[tuple[V, int]]] = field(
        init=False, repr=False, default_factory=list
    )
    _defined: list[tuple[V, int]] = field(init=False, repr=False, default_factory=list)

    def __post_init__(self) -> None:
        self._decoder = Decoder(self.encoder)

    @property
    def threshold(self) -> float:
        """The score a match must beat to be believed."""
        return noise_threshold(self.encoder.dim)

    def trace(self, encoded: V, definitions: VSAAssociative[V] | None = None) -> Trace:
        """Trace an encoding, of a program, a form, or a runtime value.

        Args:
            encoded (VSA): The encoding to trace.
            definitions (VSAAssociative | None): Defaults to `None`, the
                global definitions its variables can refer to. With them, each
                variable is given a `Binding`, and each definition is traced
                into `Trace.environment`.

        Returns:
            Its graph, rooted at node `0`.
        """
        environment = self._environment(definitions)
        trace = self._run(encoded)
        trace.environment = environment
        trace.memory = self._memory(definitions)
        return trace

    def trace_environment(self, definitions: VSAAssociative[V]) -> Trace:
        """Trace the global definitions alone, with no expression.

        Returns:
            A trace with no nodes, whose `environment` holds every definition.
        """
        environment = self._environment(definitions)
        self._nodes, self._edges = [], []
        trace = self._graph()
        trace.environment = environment
        trace.memory = self._memory(definitions)
        return trace

    def _run(self, encoded: V) -> Trace:
        """Trace one encoding against the environment already loaded."""
        self._nodes, self._edges = [], []
        self._scopes, self._defined = [], []
        _ = self._node(encoded)
        self._summarise()
        return self._graph()

    def _graph(self) -> Trace:
        settings = {
            "vsa": self.encoder.vsa_type.__name__,
            "dim": self.encoder.dim,
            "integers": self.encoder.integer_encoding_scheme,
            "lists": self.encoder.list_encoding_scheme,
            "pointers": self.encoder.use_pointers,
        }
        return Trace(self._nodes, self._edges, self.threshold, settings)

    def _memory(self, definitions: VSAAssociative[V] | None) -> dict[str, int]:
        """How many vector-symbols each memory holds, against `dim`.

        Every vector-symbol stored is a candidate in every cleanup, so the
        more there are against the dimension, the nearer the runner-up comes
        to the right answer.
        """
        memory = {
            "dim": self.encoder.dim,
            "cleanup": len(self.encoder.cleanup_memory),
            "pointers": len(self.encoder.associative_memory),
        }
        if definitions is not None:
            memory["definitions"] = len(definitions)
        return memory

    # ================= The environment =================

    def _environment(self, definitions: VSAAssociative[V] | None) -> list[Definition]:
        """Load the environment for resolving variables, and trace each
        definition's value against it.
        """
        if definitions is None:
            self._globals = []
            return []

        entries = definitions.items()
        names: list[tuple[str, float | None]] = []
        for key, _value in entries:
            try:
                name = self._decoder.decode_name(key)
                names.append((name, key.sim(self.encoder.symbols[name])))
            except DecodeError:
                names.append(("?", None))
        self._globals = [(name, key) for (name, _), (key, _) in zip(names, entries)]

        environment = []
        for (name, name_score), (_key, value) in zip(names, entries):
            trace = self._run(value)
            root = trace.nodes[0]
            environment.append(
                Definition(
                    name=name,
                    name_score=name_score,
                    summary=self._summary(value),
                    score=root.detail.get("weakest", root.score),
                    trace=trace,
                )
            )
        return environment

    def _summary(self, value: V) -> str:
        """A value as the REPL would print it, cut to `SUMMARY_LENGTH`."""
        try:
            if self._decoder.node_class(value) is syntax.Lambda:
                form = self._decoder.decode_form(value)
                assert isinstance(form, syntax.Lambda)
                shown = f"#<lambda ({' '.join(form.params)})>"
            else:
                shown = _show(self._decoder.decode_datum(value))
        except DecodeError:
            return "?"

        if len(shown) > SUMMARY_LENGTH:
            shown = shown[: SUMMARY_LENGTH - 1] + "…"
        return shown

    def _bind(self, name: V, node: int) -> None:
        """Resolve a variable, innermost first, and record its `Binding`."""
        label = self._nodes[node].label.removeprefix("Variable ")

        def best(candidates: list[tuple[V, int]]) -> tuple[int, float] | None:
            scored = [(target, name.sim(key)) for key, target in candidates]
            scored = [(t, s) for t, s in scored if s > self.threshold]
            return max(scored, key=lambda ts: ts[1]) if scored else None

        binding: Binding | None = None
        for frame in reversed(self._scopes):
            if found := best(frame):
                binding = Binding(label, "parameter", *found)
                break

        if binding is None and (found := best(self._defined)):
            binding = Binding(label, "program", *found)

        if binding is None and self._globals:
            scored = sorted(
                (
                    (name.sim(key), index)
                    for index, (_, key) in enumerate(self._globals)
                ),
                reverse=True,
            )
            score, index = scored[0]
            if score > self.threshold:
                binding = Binding(label, "global", index, score)
                if len(scored) > 1:
                    binding.runner_up = self._globals[scored[1][1]][0]
                    binding.runner_up_score = scored[1][0]

        self._nodes[node].detail["binding"] = binding or Binding(label, "unbound")

    # ================= Recording =================

    def _add(
        self,
        kind: Kind,
        label: str,
        score: float | None,
        encoded: V | None,
        **detail: Any,
    ) -> int:
        norm = float("nan") if encoded is None else float(np.linalg.norm(encoded.data))
        node = TraceNode(len(self._nodes), kind, label, score, norm, detail)
        self._nodes.append(node)
        return node.id

    def _edge(self, source: int, target: int, role: Role, score: float | None) -> None:
        self._edges.append(TraceEdge(source, target, role, score))

    def _summarise(self) -> None:
        """Give every `node` and `parameters` the weakest score met in its own
        representation: its own score, and every score on the way to the
        nodes it contains, but not inside those. This is what a drawing that
        hides the cells can show in their place.
        """
        children: dict[int, list[TraceEdge]] = {}
        for edge in self._edges:
            children.setdefault(edge.source, []).append(edge)

        def weakest(start: int) -> float | None:
            node = self._nodes[start]
            scores = [node.score, node.detail.get("value_score")]
            stack = [start]
            while stack:
                for edge in children.get(stack.pop(), []):
                    child = self._nodes[edge.target]
                    scores.append(edge.score)
                    if child.kind in ("cell", "nil"):
                        scores.append(child.score)
                        stack.append(child.id)
                    elif child.kind in ("atom", "lost"):
                        scores.append(child.score)
            known = [s for s in scores if s is not None]
            return min(known) if known else None

        for node in self._nodes:
            if node.kind in ("node", "parameters"):
                node.detail["weakest"] = weakest(node.id)

    # ================= Tagged nodes =================

    def _node(self, encoded: V) -> int:
        """Trace an encoded node: recognise its tag, then its body."""
        tags = sorted(
            syntax.TAGS,
            key=lambda cls: encoded.sim(self.encoder.symbols[syntax.TAGS[cls]]),
            reverse=True,
        )
        cls, runner_up = tags[0], tags[1]
        score = encoded.sim(self.encoder.symbols[syntax.TAGS[cls]])
        runner_score = encoded.sim(self.encoder.symbols[syntax.TAGS[runner_up]])
        tag_detail = {
            "tag": syntax.TAGS[cls],
            "runner_up": syntax.TAGS[runner_up],
            "runner_up_score": runner_score,
            "margin": score - runner_score,
        }

        if score <= self.threshold:
            return self._add(
                "lost",
                f"no tag (nearest {syntax.TAGS[cls]})",
                score,
                encoded,
                **tag_detail,
            )

        body = self._decoder.untag(encoded, cls)
        name = "List" if cls is tuple else cls.__name__

        match cls:
            case syntax.Integer:
                return self._integer(body, score, encoded, tag_detail)
            case syntax.Boolean:
                return self._leaf(
                    name,
                    score,
                    encoded,
                    tag_detail,
                    body,
                    self._decoder.decode_boolean,
                    lambda b: self.encoder.symbols["#t" if b else "#f"],
                    lambda b: "#t" if b else "#f",
                )
            case syntax.Variable | syntax.Symbol:
                node = self._leaf(
                    name,
                    score,
                    encoded,
                    tag_detail,
                    body,
                    self._decoder.decode_name,
                    lambda n: self.encoder.symbols[n],
                    str,
                )
                # A symbol is quoted data, which refers to nothing.
                if cls is syntax.Variable and self._nodes[node].kind == "node":
                    self._bind(body, node)
                return node
            case syntax.Nil:
                value_score = body.sim(self.encoder.list.nil)
                return self._add(
                    "node", "Nil", score, encoded, value_score=value_score, **tag_detail
                )
            case syntax.Define:
                return self._compound(
                    name, score, encoded, tag_detail, body, self._define_item
                )
            case syntax.Lambda:
                # `_parameters` opens this lambda's scope; it closes here, once
                # the body has been traced inside it.
                depth = len(self._scopes)
                node = self._compound(
                    name, score, encoded, tag_detail, body, self._lambda_item
                )
                del self._scopes[depth:]
                return node
            case syntax.PrimitiveCall:
                return self._compound(
                    name, score, encoded, tag_detail, body, self._call_item
                )
            case _ if cls in _LISTS:
                return self._compound(
                    name, score, encoded, tag_detail, body, lambda _: self._node
                )
            case _:
                return self._add(
                    "lost", f"unexpected {name}", score, encoded, **tag_detail
                )

    def _compound(
        self,
        name: str,
        score: float,
        encoded: V,
        tag_detail: dict[str, Any],
        body: V,
        item: Callable[[int], Callable[[V], int]],
    ) -> int:
        """A node whose body is a list, item `i` traced by `item(i)`."""
        node = self._add("node", name, score, encoded, **tag_detail)
        self._edge(node, self._walk(body, item), "body", None)
        return node

    def _leaf[T](
        self,
        name: str,
        score: float,
        encoded: V,
        tag_detail: dict[str, Any],
        body: V,
        decode: Callable[[V], T],
        symbol: Callable[[T], V],
        show: Callable[[T], str],
    ) -> int:
        """A node whose body is a single symbol, read back by `decode`."""
        try:
            value = decode(body)
        except DecodeError:
            return self._add("lost", f"{name} ?", score, encoded, **tag_detail)

        return self._add(
            "node",
            f"{name} {show(value)}",
            score,
            encoded,
            value_score=body.sim(symbol(value)),
            **tag_detail,
        )

    def _integer(
        self, body: V, score: float, encoded: V, tag_detail: dict[str, Any]
    ) -> int:
        """An integer: a residue number, or a Peano chain of cells."""
        try:
            value: int | str = self._decoder.decode_integer(body)
        except DecodeError:
            value = "?"

        if self.encoder.integer_encoding_scheme == "residue":
            value_score = (
                None
                if value == "?"
                else body.sim(
                    self.encoder.vsa_type.from_array(
                        vsa.TRHC.number(
                            int(value), self.encoder.dim, self.encoder.integer_basis
                        ).data
                    )
                )
            )
            kind: Kind = "lost" if value_score is None else "node"
            return self._add(
                kind,
                f"Integer {value}",
                score,
                encoded,
                value_score=value_score,
                **tag_detail,
            )

        node = self._add("node", f"Integer {value}", score, encoded, **tag_detail)
        self._edge(node, self._walk(body, lambda _: self._peano), "body", None)
        return node

    # ================= Item tracers =================

    def _define_item(self, index: int) -> Callable[[V], int]:
        return self._defined_name if index == 0 else self._node

    def _defined_name(self, name: V) -> int:
        """The name a definition binds, recorded before its value is traced,
        so that a recursive reference inside the value resolves to it.
        """
        node = self._atom(name)
        if self._nodes[node].kind == "atom":
            self._defined.append((name, node))
        return node

    def _parameter(self, name: V) -> int:
        """A parameter's name, recorded in the innermost lambda's scope."""
        node = self._atom(name)
        if self._nodes[node].kind == "atom":
            self._scopes[-1].append((name, node))
        return node

    def _call_item(self, index: int) -> Callable[[V], int]:
        return self._atom if index == 0 else self._node

    def _lambda_item(self, index: int) -> Callable[[V], int]:
        return self._parameters if index == 0 else self._node

    def _peano(self, cell: V) -> int:
        """The head of a Peano cell, which is the cell of its predecessor."""
        return self._walk(cell, lambda _: self._peano)

    def _atom(self, name: V) -> int:
        """An untagged name, such as a primitive's `op`."""
        try:
            decoded = self._decoder.decode_name(name)
        except DecodeError:
            return self._add("lost", "name ?", None, name)

        return self._add("atom", decoded, name.sim(self.encoder.symbols[decoded]), name)

    def _parameters(self, marked: V) -> int:
        """A lambda's parameters, a list of names marked with `__parameters`."""
        marker = self.encoder.symbols["__parameters"]
        node = self._add("parameters", "parameters", marked.sim(marker), marked)
        names = self._decoder.strip(marked, marker)
        self._scopes.append([])
        self._edge(node, self._walk(names, lambda _: self._parameter), "body", None)
        return node

    # ================= Lists =================

    def _walk(self, cell: V, item: Callable[[int], Callable[[V], int]]) -> int:
        """Walk a list from `cell`, tracing item `i` with `item(i)`.

        Returns:
            The id of the first cell, or of the `nil` ending an empty list.
        """
        lists = self.encoder.list
        first: int | None = None
        parent: int | None = None
        score: float | None = None
        seen: set[bytes] = set()

        for index in range(self.limit):
            if lists.is_nil(cell):
                node = self._add("nil", "nil", cell.sim(lists.nil), cell)
            elif (key := cell.data.tobytes()) in seen:
                node = self._add("lost", "cycle", None, cell)
            else:
                seen.add(key)
                node = self._add(
                    "cell", "cell", None, cell, nil_score=cell.sim(lists.nil)
                )

            if parent is None:
                first = node
            else:
                self._edge(parent, node, "cdr", score)

            if self._nodes[node].kind != "cell":
                break

            # Without cleaning up, `car` and `cdr` always return their raw slot.
            raw_head, raw_tail = (
                lists.car(cell, clean=False),
                lists.cdr(cell, clean=False),
            )
            assert raw_head is not None and raw_tail is not None

            head, head_score = self._recover(raw_head, pointer=False)
            if head is None:
                self._edge(
                    node, self._add("lost", "head", head_score, None), "car", head_score
                )
            else:
                self._edge(node, item(index)(head), "car", head_score)

            tail, score = self._recover(raw_tail, pointer=True)
            if tail is None:
                self._edge(node, self._add("lost", "tail", score, None), "cdr", score)
                break

            parent, cell = node, tail
        else:
            assert parent is not None
            self._edge(
                parent,
                self._add("lost", f"over {self.limit} cells", None, None),
                "cdr",
                None,
            )

        assert first is not None
        return first

    def _recover(self, raw: V, pointer: bool) -> tuple[V | None, float | None]:
        """Recover what a cell held, as `car` or `cdr` would.

        A tail is a pointer when the list uses them, and is dereferenced
        through the associative memory; anything else is cleaned up.

        Returns:
            What was recovered, or `None` if it scored too low to believe, and
            the score either way.
        """
        lists = self.encoder.list
        if pointer and lists.associative is not None:
            found = lists.associative.nearest(raw)
        else:
            assert lists.cleanup is not None
            found = lists.cleanup.nearest(raw)

        if found is None:
            return None, None

        recovered, score = found
        return (recovered if score > self.threshold else None), score
