from typing import Callable, Dict
import networkx as nx

# Operation registry
__graph_operations_registry__: Dict[str, Callable[[nx.Graph], nx.Graph]] = {}

def register_operation(name: str):
    """Decorator to register a graph operation by name."""
    def wrapper(func: Callable[[nx.Graph], nx.Graph]):
        __graph_operations_registry__[name] = func
        return func
    return wrapper


# ----------------------------
# Registered Operations
# ----------------------------

@register_operation("line_graph")
def line_graph(G: nx.Graph) -> nx.Graph:
    return nx.line_graph(G)

@register_operation("complement")
def complement(G: nx.Graph) -> nx.Graph:
    return nx.complement(G)

@register_operation("dual")
def dual(G: nx.Graph) -> nx.Graph:
    return nx.dual_graph(G) if hasattr(nx, "dual_graph") else G

@register_operation("reverse")
def reverse(G: nx.Graph) -> nx.Graph:
    if isinstance(G, nx.DiGraph):
        return G.reverse(copy=True)
    return G  # No-op for undirected

@register_operation("to_directed")
def to_directed(G: nx.Graph) -> nx.DiGraph:
    return G.to_directed()

@register_operation("to_undirected")
def to_undirected(G: nx.Graph) -> nx.Graph:
    return G.to_undirected()

@register_operation("remove_selfloops")
def remove_selfloops(G: nx.Graph) -> nx.Graph:
    G = G.copy()
    G.remove_edges_from(nx.selfloop_edges(G))
    return G

@register_operation("simplify")
def simplify(G: nx.Graph) -> nx.Graph:
    # Remove self-loops and parallel edges (if MultiGraph)
    G = G.copy()
    if isinstance(G, nx.MultiGraph) or isinstance(G, nx.MultiDiGraph):
        G = nx.Graph(G)  # Drops parallel edges
    G.remove_edges_from(nx.selfloop_edges(G))
    return G
