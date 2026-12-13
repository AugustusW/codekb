"""C#-specific flow analysis support methods."""

from typing import Dict, List, Optional, Tuple, Any


# Tree-sitter-c-sharp node types that represent a "type expression" we care
# about for type inference. We intentionally exclude `nullable_type` and
# `array_type` from this set and unwrap them below to keep the bare class name.
_TYPE_NODE_TYPES = (
    "identifier",
    "predefined_type",
    "qualified_name",
    "generic_name",
)

_FUNCTION_NODE_TYPES = (
    "method_declaration",
    "constructor_declaration",
    "destructor_declaration",
    "operator_declaration",
    "conversion_operator_declaration",
    "local_function_statement",
)


_TYPE_DECLARATION_KINDS = ("class", "interface", "enum")


def _normalize_type_name(type_name: Optional[str]) -> Optional[str]:
    """Bare type name for matching: no namespace, generic arguments, `?` or `[]`."""
    if not type_name:
        return None
    name = _strip_generics(type_name).rstrip("?").replace("[]", "").strip()
    return name.rsplit(".", 1)[-1] or None


class ExtensionMethodIndex:
    """C# extension methods by bare name, chosen by the receiver's type.

    An instance-style call `receiver.Method()` to an extension method binds
    neither through the receiver's type (the method lives on an unrelated
    static class) nor through its dotted name, so the call graph matches the
    bare name against verified extension methods and picks one by the type of
    the call's receiver against each candidate's `this` parameter.
    """

    def __init__(self, types: "CSharpTypeDeclarations") -> None:
        self._class_names = types.class_names
        self._enum_names = types.enum_names
        self._candidates: Dict[str, List[Tuple[Optional[str], str]]] = {}

    def is_type_name(self, name: str) -> bool:
        """True when `name` is a C# class, struct, record or enum the space declares."""
        return name in self._class_names or name in self._enum_names

    def add(self, name: str, receiver_type: Optional[str], component_id: str) -> None:
        """Register an extension method; receiver_type is its `this` parameter's type."""
        self._candidates.setdefault(name, []).append(
            (_normalize_type_name(receiver_type), component_id)
        )

    def resolve(self, call_name: str, receiver_type: Optional[str]) -> Optional[str]:
        """Component id the call `receiver.Name()` binds to, or None for no edge."""
        candidates = self._candidates.get(call_name.rsplit(".", 1)[-1])
        if not candidates:
            return None
        receiver = _normalize_type_name(receiver_type)
        if receiver is None:
            # Deliberate: when the receiver's type is unknown, keep the
            # first-indexed candidate, as before receiver matching. Most C#
            # receivers are still untyped (fields, method results, chained
            # calls, foreach and lambda variables, patterns, `out var`), so
            # adding no edge would drop more correct edges than wrong ones. The
            # edge can be wrong when several extension methods share the name.
            return candidates[0][1]
        exact = [cid for this_type, cid in candidates if this_type == receiver]
        if exact:
            return exact[0]
        # No exact match: keep the candidates that could still apply, such as an
        # interface, a generic parameter or a base class, and take the first.
        applicable = [cid for this_type, cid in candidates if self._may_apply(this_type, receiver)]
        return applicable[0] if applicable else None

    def _may_apply(self, this_type: Optional[str], receiver: str) -> bool:
        """False only when the `this` type provably can't accept the receiver."""
        if this_type is None:
            return True
        if this_type in self._enum_names:
            return False  # an enum only accepts itself, already ruled out
        if this_type in self._class_names:
            # Only a repository class can derive from a repository class, so
            # a framework type (`List<int>`) or a repository interface can't.
            return receiver in self._class_names
        return True


def extract_csharp_extension_receiver_type(
    node: Any, function_start_line: int, get_node_text_fn
) -> Optional[str]:
    """Type of a C# extension method's receiver, or None.

    The receiver is the `this` parameter, or for a member of a C# 14 extension
    block, the block's `receiver_parameter` (`extension(Order o)` or the
    static form `extension(Order)`).
    """
    function_node = _find_function_node_at_line(node, function_start_line)
    body = function_node.parent if function_node is not None else None
    if body is not None and body.type == "extension_body" and body.parent is not None:
        receiver = next((c for c in body.parent.children if c.type == "receiver_parameter"), None)
        type_node = receiver.child_by_field_name("type") if receiver is not None else None
        return _unwrap_type_node(type_node, get_node_text_fn) if type_node is not None else None
    param_list = _find_parameter_list(function_node) if function_node is not None else None
    if param_list is None:
        return None
    first = next((c for c in param_list.children if c.type == "parameter"), None)
    if first is None or not any(
        c.type == "modifier" and get_node_text_fn(c) == "this" for c in first.children
    ):
        return None
    type_node = first.child_by_field_name("type")
    return _unwrap_type_node(type_node, get_node_text_fn) if type_node is not None else None


class CSharpTypeDeclarations:
    """Unqualified names of the C# types a space declares, collected in one pass.

    Classes, structs and records are `class` components; interfaces and enums
    have their own kinds.
    """

    def __init__(self, components: Any) -> None:
        ids_by_name: Dict[str, set] = {}
        class_names: set = set()
        enum_names: set = set()
        for comp in components:
            if comp.language != "csharp" or comp.type.value not in _TYPE_DECLARATION_KINDS:
                continue
            name = comp.get_simple_name()
            ids_by_name.setdefault(name, set()).add(comp.id)
            if comp.type.value == "class":
                class_names.add(name)
            elif comp.type.value == "enum":
                enum_names.add(name)
        # Names more than one type declares. Type-based call resolution ignores
        # namespaces and `using` directives, so a receiver typed `Order` would
        # bind to whichever `Order` was indexed first. Callers drop these types
        # and add no edge rather than a possibly wrong one.
        self.ambiguous = frozenset(n for n, ids in ids_by_name.items() if len(ids) > 1)
        self.class_names = frozenset(class_names)
        self.enum_names = frozenset(enum_names)


def _strip_generics(name: str) -> str:
    """Strip generic type arguments from a name (`Foo<T>` -> `Foo`)."""
    if not name:
        return name
    idx = name.find("<")
    if idx == -1:
        return name
    return name[:idx]


def _unwrap_type_node(node: Any, get_node_text_fn) -> Optional[str]:
    """Return a bare type name from a type-bearing AST node.

    Handles nullable (`Foo?`), arrays (`Foo[]`), pointers (`Foo*`) and generics
    (`Foo<T>`) by recursing into the inner element type.
    """
    if node is None:
        return None

    node_type = node.type

    if node_type in _TYPE_NODE_TYPES:
        return _strip_generics(get_node_text_fn(node))

    if node_type in ("nullable_type", "array_type", "pointer_type", "ref_type"):
        # First child of a wrapper-style type node is the element type.
        for child in node.children:
            unwrapped = _unwrap_type_node(child, get_node_text_fn)
            if unwrapped:
                return unwrapped

    return None


def _find_function_node_at_line(node: Any, function_start_line: int) -> Optional[Any]:
    """Find a function-like declaration whose start line matches the target."""
    if node.type in _FUNCTION_NODE_TYPES and node.start_point[0] == function_start_line:
        return node
    for child in node.children:
        found = _find_function_node_at_line(child, function_start_line)
        if found is not None:
            return found
    return None


def _find_parameter_list(function_node: Any) -> Optional[Any]:
    """Return the `parameter_list` child of a function-like node."""
    for child in function_node.children:
        if child.type == "parameter_list":
            return child
    return None


def extract_csharp_parameter_types(
    node: Any, function_start_line: int, get_node_text_fn
) -> Dict[str, str]:
    """Extract parameter type annotations from a C# function-like declaration."""
    function_node = _find_function_node_at_line(node, function_start_line)
    if function_node is None:
        return {}

    param_list = _find_parameter_list(function_node)
    if param_list is None:
        return {}

    param_types: Dict[str, str] = {}
    for param_child in param_list.children:
        if param_child.type != "parameter":
            continue
        # Read the grammar's `type` and `name` fields: a class-named type
        # (`Order o`) is a plain identifier, just like the parameter name.
        type_node = param_child.child_by_field_name("type")
        name_node = param_child.child_by_field_name("name")
        if type_node is None or name_node is None:
            continue
        type_name = _unwrap_type_node(type_node, get_node_text_fn)
        if type_name:
            param_types[get_node_text_fn(name_node)] = type_name

    return param_types


def extract_csharp_assignment_type(
    node: Any, get_node_text_fn
) -> Tuple[Optional[str], Optional[str]]:
    """Extract (var_name, type_name) from a C# local variable declaration.

    Handles both the explicit and inferred forms:
        Foo foo = new Foo();
        var foo = new Foo();
    """
    # `node` is a `local_declaration_statement` which wraps a `variable_declaration`.
    var_decl = None
    if node.type == "variable_declaration":
        var_decl = node
    else:
        for child in node.children:
            if child.type == "variable_declaration":
                var_decl = child
                break

    if var_decl is None:
        return None, None

    declared_type: Optional[str] = None
    is_var = False
    for child in var_decl.children:
        if child.type == "implicit_type":
            is_var = True
        elif declared_type is None:
            unwrapped = _unwrap_type_node(child, get_node_text_fn)
            if unwrapped:
                declared_type = unwrapped

    var_name: Optional[str] = None
    init_type: Optional[str] = None

    for child in var_decl.children:
        if child.type != "variable_declarator":
            continue
        for subchild in child.children:
            if subchild.type == "identifier" and var_name is None:
                var_name = get_node_text_fn(subchild)
                continue
            # The initializer is a direct child of the declarator (`name = <expr>`);
            # some grammar versions wrap it in an `equals_value_clause`.
            initializers = (
                subchild.children if subchild.type == "equals_value_clause" else [subchild]
            )
            for vchild in initializers:
                # `new Foo(...)` or `new Foo<T>(...)`. `new(...)`
                # (implicit_object_creation_expression) has no type of its own.
                if vchild.type == "object_creation_expression":
                    for ochild in vchild.children:
                        if ochild.type in _TYPE_NODE_TYPES:
                            init_type = _strip_generics(get_node_text_fn(ochild))
                            break

    # Prefer the explicitly declared type; otherwise use the constructor type
    # we recovered from the RHS (covers the `var x = new Foo()` case).
    type_name = declared_type if (declared_type and not is_var) else init_type
    return var_name, type_name


def get_csharp_parameter_names(node: Any, function_start_line: int, get_node_text_fn) -> List[str]:
    """Extract C# parameter names in declaration order."""
    function_node = _find_function_node_at_line(node, function_start_line)
    if function_node is None:
        return []

    param_list = _find_parameter_list(function_node)
    if param_list is None:
        return []

    names: List[str] = []
    for param_child in param_list.children:
        if param_child.type != "parameter":
            continue
        # The parameter name is the last identifier child of the parameter node.
        last_identifier: Optional[str] = None
        for subchild in param_child.children:
            if subchild.type == "identifier":
                last_identifier = get_node_text_fn(subchild)
        if last_identifier:
            names.append(last_identifier)

    return names
