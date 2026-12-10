"""C# call-graph resolution: receiver types and extension methods.

Three problems, one test class each:
  1. Receiver type inference: a parameter typed with a class name (`Order o`)
     and `var o = new Order()` produce no type, so calls on them get no edge.
     A type name that two namespaces declare stays untyped rather than
     binding to the first-indexed class.
  2. Extension-method resolution: the extension index keeps one method per
     bare name, so a call binds to the first-indexed method with that name,
     whatever the receiver's type. With the receiver's type unknown, the
     first-indexed method is still kept, deliberately.
  3. C# 14 extension blocks (`extension(Order o) { ... }`): their members are
     not indexed as extension methods, so calls to them get no edge.
"""

import tempfile
from pathlib import Path

import pytest

from src.analysis.code_analyzer import CodeAnalyzer
from src.catalog.component_catalog import ComponentCatalog
from src.core.models import Component, IdScheme
from src.flow.csharp_flow_support import (
    extract_csharp_assignment_type,
    extract_csharp_parameter_types,
)
from src.flow.flow_analyzer import FlowAnalyzer

tscsharp = pytest.importorskip("tree_sitter_c_sharp")
from tree_sitter import Language, Parser  # noqa: E402


def _analyze(files: dict[str, str]):
    """Analyze C# files as a V2 space; return (components, call_graph)."""
    root = Path(tempfile.mkdtemp())
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    catalog = ComponentCatalog()
    CodeAnalyzer(catalog).analyze_directory(root, space_id="t", id_scheme=IdScheme.V2_PATH)
    components = catalog.get_all_components()
    return components, FlowAnalyzer(catalog).build_call_graph(components)


def _callees(call_graph, caller_suffix: str) -> list[str]:
    """Callee ids of the one caller whose id ends with caller_suffix."""
    matches = [calls for caller, calls in call_graph.items() if caller.endswith(caller_suffix)]
    assert len(matches) == 1, f"expected one caller ending in {caller_suffix!r}"
    return [c[0] if isinstance(c, (list, tuple)) else c for c in matches[0]]


def _ids_ending(ids, suffix: str) -> list[str]:
    return [i for i in ids if i.endswith(suffix)]


def _parse(src: str):
    return Parser(Language(tscsharp.language())).parse(src.encode()).root_node


def _first(node, node_type: str):
    if node.type == node_type:
        return node
    for child in node.children:
        found = _first(child, node_type)
        if found is not None:
            return found
    return None


def _text(node) -> str:
    return node.text.decode("utf-8")


# Two classes with a same-named method. Decoy is declared first, so a lookup by
# bare name alone picks it; only a known receiver type picks Order.Ping.
TYPES = (
    "namespace App {\n"
    "public class Decoy { public void Ping() {} }\n"
    "public class Order { public void Ping() {} }\n"
    "public class Customer {}\n"
    "public class OrderDto {} public class CustomerDto {}\n"
    "}\n"
)


class TestReceiverTypeInference:
    """Problem 1: the receiver's type is lost for typed parameters and `var x = new T()`."""

    def test_parameter_typed_with_a_class_name_is_typed(self):
        root = _parse("class S { void M(Order o, string name) {} }")
        method = _first(root, "method_declaration")
        types = extract_csharp_parameter_types(root, method.start_point[0], _text)
        assert types == {"o": "Order", "name": "string"}

    def test_var_with_new_is_typed(self):
        root = _parse("class S { void M() { var o = new Order(); } }")
        name, type_name = extract_csharp_assignment_type(
            _first(root, "local_declaration_statement"), _text
        )
        assert (name, type_name) == ("o", "Order")

    def test_call_on_a_typed_parameter_links_to_the_receivers_method(self):
        _, graph = _analyze(
            {
                "types.cs": TYPES,
                "svc.cs": "namespace App {\npublic class Svc {\n"
                "  public void M(Order o)\n  {\n    o.Ping();\n  }\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Ping") == ["t::App.Order.Ping"]

    def test_call_on_var_with_new_links_to_the_receivers_method(self):
        _, graph = _analyze(
            {
                "types.cs": TYPES,
                "svc.cs": "namespace App {\npublic class Svc {\n"
                "  public void M()\n  {\n    var o = new Order();\n    o.Ping();\n  }\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Ping") == ["t::App.Order.Ping"]

    @pytest.mark.parametrize(
        "body",
        [
            "  public void M(Order o)\n  {\n    o.Ping();\n  }\n",
            "  public void M()\n  {\n    var o = new Order();\n    o.Ping();\n  }\n",
            "  Order Load() { return null; }\n"
            "  public void M()\n  {\n    Order o = Load();\n    o.Ping();\n  }\n",
        ],
        ids=["typed-parameter", "var-new", "explicit-local"],
    )
    def test_a_type_name_declared_in_two_namespaces_adds_no_edge(self, body):
        """Without namespace resolution, `Order` could be either class: guessing
        the first-indexed one would link `Shipping` code to `Billing.Order.Ping`."""
        _, graph = _analyze(
            {
                "billing/Order.cs": "namespace Billing {\n"
                "public class Order { public void Ping() {} }\n}\n",
                "shipping/Order.cs": "namespace Shipping {\n"
                "public class Order { public void Ping() {} }\n}\n",
                "svc.cs": "using Shipping;\nnamespace App {\npublic class Svc {\n"
                + body
                + "}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Ping") == []

    def test_a_partial_class_split_across_files_is_not_ambiguous(self):
        _, graph = _analyze(
            {
                "a/Order.cs": "namespace App {\n"
                "public partial class Order { public void Ping() {} }\n}\n",
                "b/Order.cs": "namespace App {\n"
                "public partial class Order { public void Pong() {} }\n}\n",
                "svc.cs": "namespace App {\npublic class Svc {\n"
                "  public void M(Order o)\n  {\n    o.Ping();\n  }\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Ping") == ["t::App.Order.Ping"]

    def test_call_on_an_explicitly_typed_local_links_to_the_receivers_method(self):
        """Control: this form is typed today and must stay that way."""
        _, graph = _analyze(
            {
                "types.cs": TYPES,
                "svc.cs": "namespace App {\npublic class Svc {\n"
                "  Order Load() { return null; }\n"
                "  public void M()\n  {\n    Order o = Load();\n    o.Ping();\n  }\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Ping") == ["t::App.Order.Ping"]


ORDER_EXT = (
    "namespace App {\npublic static class OrderExtensions {\n"
    "  public static OrderDto ToDto(this Order o) { return new OrderDto(); }\n}\n}\n"
)
CUSTOMER_EXT = (
    "namespace App {\npublic static class CustomerExtensions {\n"
    "  public static CustomerDto ToDto(this Customer c) { return new CustomerDto(); }\n}\n}\n"
)
# Receivers are explicitly typed locals, the one form typed today, so these
# tests fail only on extension resolution, not on type inference.
SHIPPING = (
    "namespace App {\npublic class Shipping {\n"
    "  Order LoadOrder() { return null; }\n"
    "  Customer LoadCustomer() { return null; }\n"
    "  public void Ship()\n  {\n    Order order = LoadOrder();\n    order.ToDto();\n  }\n"
    "  public void Register()\n  {\n    Customer cust = LoadCustomer();\n    cust.ToDto();\n  }\n"
    "}\n}\n"
)


class TestExtensionMethodResolution:
    """Problem 2: an extension call binds by bare name to the first-indexed method."""

    @pytest.mark.parametrize(
        "files",
        [
            {"a/OrderExt.cs": ORDER_EXT, "b/CustomerExt.cs": CUSTOMER_EXT},
            {"a/CustomerExt.cs": CUSTOMER_EXT, "b/OrderExt.cs": ORDER_EXT},
        ],
        ids=["order-indexed-first", "customer-indexed-first"],
    )
    def test_same_named_extensions_resolve_by_receiver_type(self, files):
        _, graph = _analyze({**files, "types.cs": TYPES, "c/Shipping.cs": SHIPPING})
        assert _ids_ending(_callees(graph, "Shipping.Ship"), ".ToDto") == [
            "t::App.OrderExtensions.ToDto"
        ]
        assert _ids_ending(_callees(graph, "Shipping.Register"), ".ToDto") == [
            "t::App.CustomerExtensions.ToDto"
        ]

    def test_overloaded_extensions_in_one_class_resolve_by_receiver_type(self):
        components, graph = _analyze(
            {
                "types.cs": TYPES,
                "ext.cs": "namespace App {\npublic static class DtoExtensions {\n"
                "  public static OrderDto ToDto(this Order o) { return new OrderDto(); }\n"
                "  public static CustomerDto ToDto(this Customer c) { return new CustomerDto(); }\n"
                "}\n}\n",
                "c/Shipping.cs": SHIPPING,
            }
        )
        by_receiver = {
            ("Order" if "this Order" in c.attributes.signature else "Customer"): c.id
            for c in components
            if c.attributes.is_extension
        }

        # Overload ids carry a signature hash (`ToDto#590e`), so match the name anywhere.
        def to_dto(caller):
            return [i for i in _callees(graph, caller) if ".ToDto" in i]

        assert to_dto("Shipping.Ship") == [by_receiver["Order"]]
        assert to_dto("Shipping.Register") == [by_receiver["Customer"]]

    def test_a_call_on_a_non_repo_type_does_not_bind_to_a_same_named_extension(self):
        """`List<int>.Add` is a framework method; it must not link to `Bag.Add`."""
        _, graph = _analyze(
            {
                "bag.cs": "namespace App {\npublic class Bag {}\n"
                "public static class BagExtensions {\n"
                "  public static void Add(this Bag b, int x) { }\n}\n}\n",
                "cart.cs": "using System.Collections.Generic;\nnamespace App {\n"
                "public class Cart {\n"
                "  public void Fill(List<int> items)\n  {\n    items.Add(1);\n  }\n}\n}\n",
            }
        )
        assert _callees(graph, "Cart.Fill") == []

    def test_an_unknown_receiver_type_keeps_the_first_indexed_extension(self):
        """Deliberate: with the receiver's type unknown (here an injected field,
        which type inference doesn't cover), the first-indexed candidate is kept,
        as before receiver matching. Adding no edge would drop more correct edges
        than wrong ones while most receivers are untyped."""
        _, graph = _analyze(
            {
                "a/OrderExt.cs": ORDER_EXT,
                "b/CustomerExt.cs": CUSTOMER_EXT,
                "types.cs": TYPES,
                "c/Crm.cs": "namespace App {\npublic class Crm {\n"
                "  private readonly Customer _current;\n"
                "  public void Export()\n  {\n    _current.ToDto();\n  }\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Crm.Export"), ".ToDto") == [
            "t::App.OrderExtensions.ToDto"
        ]

    @pytest.mark.parametrize(
        "extension, caller",
        [
            (
                "public static int Total<T>(this IEnumerable<T> items) { return 0; }",
                "public void M(List<Order> orders)\n  {\n    orders.Total();\n  }",
            ),
            (
                "public static int Total<T>(this T item) { return 0; }",
                "public void M(Order order)\n  {\n    order.Total();\n  }",
            ),
            (
                "public static int Total(this IPriced item) { return 0; }",
                "public void M(Order order)\n  {\n    order.Total();\n  }",
            ),
            (
                "public static int Total(this Entity item) { return 0; }",
                "public void M(Order order)\n  {\n    order.Total();\n  }",
            ),
        ],
        ids=["interface-generic", "generic-parameter", "repo-interface", "base-class"],
    )
    def test_a_this_type_that_may_accept_the_receiver_still_links(self, extension, caller):
        """No exact match, but the `this` type can accept the receiver: an
        interface, a generic parameter or a base class. Inheritance isn't
        tracked, so these keep linking as before receiver matching."""
        _, graph = _analyze(
            {
                "model.cs": "using System.Collections.Generic;\nnamespace App {\n"
                "public interface IPriced {}\npublic class Entity {}\n"
                "public class Order : Entity, IPriced {}\n"
                "public static class Totals {\n  " + extension + "\n}\n"
                "public class Svc {\n  " + caller + "\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Total") == ["t::App.Totals.Total"]

    def test_components_loaded_from_a_stored_knowledge_base_resolve_the_same(self):
        """A refresh rebuilds the call graph from stored components, including ones
        saved by 1.2.0. The receiver type is read from the source, not stored, so
        they resolve like freshly parsed ones."""
        files = {
            "a/OrderExt.cs": ORDER_EXT,
            "b/CustomerExt.cs": CUSTOMER_EXT,
            "types.cs": TYPES,
            "c/Shipping.cs": SHIPPING,
        }
        root = Path(tempfile.mkdtemp())
        for rel, content in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(content)
        parsed = ComponentCatalog()
        CodeAnalyzer(parsed).analyze_directory(root, space_id="t", id_scheme=IdScheme.V2_PATH)
        stored = ComponentCatalog()
        for comp in parsed.get_all_components():
            stored.add_component(Component.from_dict(comp.to_dict()))
        graph = FlowAnalyzer(stored).build_call_graph(stored.get_all_components())
        assert _ids_ending(_callees(graph, "Shipping.Register"), ".ToDto") == [
            "t::App.CustomerExtensions.ToDto"
        ]

    def test_a_single_extension_with_that_name_still_links(self):
        """Control: the case the 1.2.0 fix covers must keep working."""
        _, graph = _analyze(
            {"a/OrderExt.cs": ORDER_EXT, "types.cs": TYPES, "c/Shipping.cs": SHIPPING}
        )
        assert _ids_ending(_callees(graph, "Shipping.Ship"), ".ToDto") == [
            "t::App.OrderExtensions.ToDto"
        ]


EXTENSION_BLOCK = (
    "namespace App {\npublic static class OrderExtensions {\n"
    "  extension(Order o)\n  {\n"
    "    public OrderDto ToDto() { return new OrderDto(); }\n"
    "    public bool IsBig => true;\n"
    "  }\n"
    "  extension(Order)\n  {\n"
    "    public static Order Create() { return new Order(); }\n"
    "  }\n"
    "}\n}\n"
)


class TestExtensionBlocks:
    """Problem 3: members of a C# 14 extension block are not indexed as extensions."""

    def test_extension_block_members_are_indexed(self):
        components, _ = _analyze({"types.cs": TYPES, "ext.cs": EXTENSION_BLOCK})
        ids = {c.id for c in components}
        assert "t::App.OrderExtensions.ToDto" in ids
        assert "t::App.OrderExtensions.Create" in ids
        assert "t::App.OrderExtensions.IsBig" in ids
        assert not [i for i in ids if ".extension" in i], "extension(...) indexed as a member"

    def test_extension_block_methods_are_marked_as_extensions(self):
        components, _ = _analyze({"types.cs": TYPES, "ext.cs": EXTENSION_BLOCK})
        marked = {c.id for c in components if c.attributes.is_extension}
        assert "t::App.OrderExtensions.ToDto" in marked
        assert "t::App.OrderExtensions.Create" in marked

    def test_call_to_an_extension_block_method_links(self):
        _, graph = _analyze(
            {
                "types.cs": TYPES,
                "ext.cs": EXTENSION_BLOCK,
                "c/Shipping.cs": "namespace App {\npublic class Shipping {\n"
                "  Order LoadOrder() { return null; }\n"
                "  public void Ship()\n  {\n    Order order = LoadOrder();\n    order.ToDto();\n  }\n"
                "}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Shipping.Ship"), ".ToDto") == [
            "t::App.OrderExtensions.ToDto"
        ]

    def test_an_extension_block_receiver_is_matched_like_a_this_parameter(self):
        """A block member for `Order` and a classic extension for `Customer`
        share a name; each call goes to the one for its receiver."""
        _, graph = _analyze(
            {
                "types.cs": TYPES,
                "a/CustomerExt.cs": CUSTOMER_EXT,
                "b/ext.cs": EXTENSION_BLOCK,
                "c/Shipping.cs": SHIPPING,
            }
        )
        assert _ids_ending(_callees(graph, "Shipping.Ship"), ".ToDto") == [
            "t::App.OrderExtensions.ToDto"
        ]
        assert _ids_ending(_callees(graph, "Shipping.Register"), ".ToDto") == [
            "t::App.CustomerExtensions.ToDto"
        ]

    def test_a_static_extension_member_resolves_by_the_named_type(self):
        """`Order.Create()` names the type itself; with a `Create` for
        `Customer` indexed first, the call still goes to the one for `Order`."""
        _, graph = _analyze(
            {
                "types.cs": TYPES,
                "a/CustomerExt.cs": "namespace App {\npublic static class CustomerExtensions {\n"
                "  extension(Customer)\n  {\n"
                "    public static Customer Create() { return new Customer(); }\n  }\n}\n}\n",
                "b/ext.cs": EXTENSION_BLOCK,
                "c/Svc.cs": "namespace App {\npublic class Svc {\n"
                "  public void M()\n  {\n    var order = Order.Create();\n  }\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Create") == ["t::App.OrderExtensions.Create"]

    def test_a_generic_extension_block_links(self):
        _, graph = _analyze(
            {
                "types.cs": TYPES,
                "ext.cs": "using System.Collections.Generic;\nnamespace App {\n"
                "public static class ListExtensions {\n"
                "  extension<T>(List<T> items) where T : class\n  {\n"
                "    public int Total() { return 0; }\n  }\n}\n}\n",
                "c/Svc.cs": "using System.Collections.Generic;\nnamespace App {\n"
                "public class Svc {\n"
                "  public void M(List<Order> orders)\n  {\n    orders.Total();\n  }\n}\n}\n",
            }
        )
        assert _ids_ending(_callees(graph, "Svc.M"), ".Total") == ["t::App.ListExtensions.Total"]
