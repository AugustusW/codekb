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


def ambiguous_csharp_type_names(components: Any) -> frozenset:
    """Unqualified names that more than one C# type declares.

    Classes, structs, records, interfaces and enums count. Type-based call
    resolution ignores namespaces and `using` directives, so a receiver typed
    `Order` would bind to whichever `Order` was indexed first. Callers drop
    these types and add no edge rather than a possibly wrong one.
    """
    ids_by_name: Dict[str, set] = {}
    for comp in components:
        if comp.language == "csharp" and comp.type.value in _TYPE_DECLARATION_KINDS:
            ids_by_name.setdefault(comp.get_simple_name(), set()).add(comp.id)
    return frozenset(name for name, ids in ids_by_name.items() if len(ids) > 1)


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
