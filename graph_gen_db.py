from typing import Callable, Dict

# Registry of graph sources
__graph_source_registry__: Dict[str, Dict[str, Callable]] = {}

def register_source(source_key: str):
    def wrapper(generator_func: Callable[[], Dict[str, Callable]]):
        __graph_source_registry__[source_key] = generator_func()
        return generator_func  # ✅ good practice, safe, correct
    return wrapper

# ----------------------------
# NETWORKX Graph Generators
# ----------------------------
import networkx as nx

@register_source("algebraic")
def _():
    return {
        "petersen": nx.petersen_graph,
        "dodecahedral": nx.dodecahedral_graph,
        "heawood": nx.heawood_graph,
        "desargues": nx.desargues_graph,
        "frucht": nx.frucht_graph,
        "hoffman_singleton": nx.hoffman_singleton_graph
    }


@register_source("networkx")
def _():
    return {
        # Classic graphs
        "cycle_graph": nx.cycle_graph,
        "path_graph": nx.path_graph,
        "complete_graph": nx.complete_graph,
        "star_graph": nx.star_graph,
        "wheel_graph": nx.wheel_graph,
        "ladder_graph": nx.ladder_graph,
        "barbell_graph": nx.barbell_graph,
        "balanced_tree": nx.balanced_tree,
        "binomial_tree": nx.balanced_tree,  # Alias

        # Grids
        "grid_2d_graph": lambda m, n: nx.grid_2d_graph(m, n),

        # Random graphs
        "erdos_renyi_graph": nx.erdos_renyi_graph,
        "watts_strogatz_graph": nx.watts_strogatz_graph,
        "barabasi_albert_graph": nx.barabasi_albert_graph,

        # Trees
        "random_tree": lambda n: nx.random_tree(n),

        # Conditional lattice (safe fallback)
        "hexagonal_lattice_graph": (
            nx.hexagonal_lattice_graph if hasattr(nx, "hexagonal_lattice_graph") 
            else lambda m, n: NotImplemented
        ),
    }

@register_source("random_models")
def _():
    return {
        "erdos_renyi": nx.erdos_renyi_graph,
        "barabasi_albert": nx.barabasi_albert_graph,
        "watts_strogatz": nx.watts_strogatz_graph,
        "random_regular": nx.random_regular_graph,
        "random_geometric": nx.random_geometric_graph,
        "powerlaw_cluster": nx.powerlaw_cluster_graph
    }

@register_source("cycden")
def _():
    def cyclic_dendrimer(n: int, m: int) -> nx.Graph:
        if not isinstance(n, int) or not isinstance(m, int):
            raise TypeError("Both n and m must be integers.")
        if n < 3:
            raise ValueError("Cycle length n must be ≥ 3.")
        if m < 1:
            raise ValueError("Number of pendants m must be ≥ 1.")

        C_n = nx.cycle_graph(n)
        E_m = nx.empty_graph(m)
        G = nx.Graph()

        # Add cycle nodes and edges
        for v in C_n.nodes():
            G.add_node(v)
        for u, v in C_n.edges():
            G.add_edge(u, v)

        # Attach a disjoint E_m to each C_n node
        for v in range(n):
            offset = max(G.nodes()) + 1
            G = nx.disjoint_union(G, E_m)
            for i in range(offset, offset + m):
                G.add_edge(v, i)

        return G

    return {
        "cyclic_dendrimer": cyclic_dendrimer
    }

@register_source("ogb")
def _():
    # --- Monkeypatch torch.load to avoid UnpicklingError in PyTorch >= 2.6 ---
    import torch
    if not hasattr(torch.load, "_patched_for_ogb"):
        _original_load = torch.load
        def safe_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return _original_load(*args, **kwargs)
        safe_load._patched_for_ogb = True
        torch.load = safe_load

    import os
    import pickle
    import networkx as nx
    from ogb.graphproppred import GraphPropPredDataset

    CACHE_DIR = r"C:\Users\LENOVO\Desktop\topochem\cache\ogb"
    os.makedirs(CACHE_DIR, exist_ok=True)

    def convert_to_nx(data):
        G = nx.Graph()
        edge_index = data['edge_index']
        num_nodes = data['num_nodes']
        G.add_nodes_from(range(num_nodes))
        for u, v in zip(edge_index[0], edge_index[1]):
            G.add_edge(int(u), int(v))
        return G

    def get_cache_path(name: str, idx: int):
        safe_name = name.replace("-", "_")
        return os.path.join(CACHE_DIR, f"{safe_name}_{idx}.pkl")

    def load_ogb_dataset(name: str, idx: int = 0):
        cache_path = get_cache_path(name, idx)
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        dataset = GraphPropPredDataset(name=name)
        graph_data = dataset[idx][0]  # (graph dict, label)
        G = convert_to_nx(graph_data)

        with open(cache_path, "wb") as f:
            pickle.dump(G, f)

        return G

    return {
        "molhiv":   lambda idx=0: load_ogb_dataset("ogbg-molhiv", idx),
        "moltox21": lambda idx=0: load_ogb_dataset("ogbg-moltox21", idx),
        "molbace":  lambda idx=0: load_ogb_dataset("ogbg-molbace", idx),
        "proteins": lambda idx=0: load_ogb_dataset("ogbg-proteins", idx),
        "ppa":      lambda idx=0: load_ogb_dataset("ogbg-ppa", idx),
        "code2":    lambda idx=0: load_ogb_dataset("ogbg-code2", idx), 
    }

@register_source("pubchem")
def _():
    import pubchempy as pcp
    import networkx as nx
    import matplotlib.pyplot as plt
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw

    def fetch_pubchem_graph(name: str, visualize=False):
        compounds = pcp.get_compounds(name, namespace="name")
        if not compounds:
            raise ValueError(f"❌ No PubChem compound found for '{name}'")

        c = compounds[0]
        smiles = c.canonical_smiles or c.isomeric_smiles or Chem.MolToSmiles(Chem.MolFromInchi(c.inchi))
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"❌ RDKit could not parse SMILES for '{name}'")

        Chem.Kekulize(mol, clearAromaticFlags=True)
        AllChem.Compute2DCoords(mol)

        G = nx.Graph()
        for atom in mol.GetAtoms():
            idx = atom.GetIdx()
            symbol = atom.GetSymbol()
            if symbol != "H":
                pos = mol.GetConformer().GetAtomPosition(idx)
                G.add_node(idx, element=symbol, pos=(pos.x, pos.y))

        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            s1, s2 = mol.GetAtomWithIdx(a1).GetSymbol(), mol.GetAtomWithIdx(a2).GetSymbol()
            if s1 != "H" and s2 != "H":
                G.add_edge(a1, a2, order=int(bond.GetBondTypeAsDouble()))

        mapping = {old: new for new, old in enumerate(sorted(G.nodes()))}
        G = nx.relabel_nodes(G, mapping, copy=True)
        G.graph["label"] = f"PubChem({name})"

        def show_subplots():
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            fig.suptitle(f"Compound: {name}", fontsize=14)

            img = Draw.MolToImage(mol, kekulize=True, size=(300, 300))
            axes[0].imshow(img)
            axes[0].axis("off")
            axes[0].set_title("RDKit Kekulized")

            pos = {n: (d["pos"][0], d["pos"][1]) for n, d in G.nodes(data=True)}
            labels = nx.get_node_attributes(G, "element")
            nx.draw(G, pos, ax=axes[1], labels=labels,
                    node_color="lightblue", edge_color="gray", with_labels=True)
            axes[1].set_title("NetworkX Graph")
            axes[1].axis("off")

            plt.tight_layout()
            plt.show()

        G.graph["show"] = show_subplots

        if visualize:
            show_subplots()

        # 🚫 Prevent Jupyter from auto-rendering G
        G.__repr__ = lambda self=G: f"<MoleculeGraph: {G.graph.get('label', '')}>"
        return G

    class PubChemRegistry(dict):
        def __getitem__(self, name):
            return lambda: fetch_pubchem_graph(name, visualize=True)
        def __contains__(self, name):
            return True

    return PubChemRegistry()











