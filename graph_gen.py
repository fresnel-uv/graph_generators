import re
import itertools
import networkx as nx
import matplotlib.pyplot as plt

from graph_gen.graph_gen_db import __graph_source_registry__
from graph_gen.graph_operations_db import __graph_operations_registry__


class GraphConstruct:
    def __init__(self, graphs: str, generator: str, visualize: bool = False):
        self.generator_keys = self._parse_generators(generator)
        self.graph_specs = self._parse_graphs(graphs)

        if len(self.graph_specs) != len(self.generator_keys):
            raise ValueError(
                f"Mismatch: {len(self.graph_specs)} graph specs but {len(self.generator_keys)} generators."
            )

        self.generated_graphs = self._generate_all()
        if visualize:
            self.visualize_all()

    def _parse_graphs(self, graphs_str):
        specs = []
        for i, item in enumerate(graphs_str.split("|")):
            item = item.strip()
            generator = self.generator_keys[i]

            match = re.fullmatch(r"(\w+)\(([^)]*)\)", item)
            if match:
                name, args = match.groups()
                params = [self._parse_value(x) for x in args.split(",") if x.strip()]
                specs.append((name, params))
            elif generator == "pubchem":
                # Accept raw compound names like "caffeine"
                specs.append((item, []))
            else:
                raise ValueError(f"Invalid graph format: '{item}'")
        return specs

    def _parse_generators(self, gen_str):
        return [g.strip() for g in gen_str.split("|")]

    def _parse_value(self, x):
        x = x.strip()
        if x.isdigit():
            return int(x)
        try:
            return float(x)
        except ValueError:
            return x

    def _generate_all(self):
        graphs = []
        for (name, params), source in zip(self.graph_specs, self.generator_keys):
            if source not in __graph_source_registry__:
                raise ValueError(f"Unknown generator source: '{source}'")
            source_dict = __graph_source_registry__[source]
            if name not in source_dict:
                raise ValueError(f"Graph name '{name}' not found in source '{source}'")
            graph = source_dict[name](*params)
            label = f"{name}" if source == "pubchem" else f"{name}({', '.join(map(str, params))})"
            graph.graph["label"] = label
            graphs.append(graph)
        return graphs

    def visualize_all(self):
        for i, G in enumerate(self.generated_graphs):
            plt.figure(figsize=(3, 3))
            pos = nx.kamada_kawai_layout(G)
            nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=100)
            plt.title(f"Graph {i}")
            plt.axis('off')
            plt.show()

    def get_all(self):
        return self.generated_graphs

    def get(self, index=0):
        return self.generated_graphs[index]

    def get_labels(self):
        return [G.graph.get("label", f"Graph {i}") for i, G in enumerate(self.generated_graphs)]

class GraphBatch:
    def __init__(self, graphs: str, range: str, generator: str, visualize: bool = False):
        self.graph_specs = self._parse_graphs(graphs)
        self.range_specs = self._parse_ranges(range)
        self.generators = self._parse_generators(generator)

        if not (len(self.graph_specs) == len(self.range_specs) == len(self.generators)):
            raise ValueError("Mismatch in number of graph specs, ranges, and generators.")

        self.graph_groups = self._construct_all()
        self.generated_graphs = [g for group in self.graph_groups for g in group]

        if visualize:
            self.visualize_all()

    def _parse_graphs(self, graph_str):
        specs = []
        for part in graph_str.split("|"):
            part = part.strip()
            match = re.fullmatch(r"(\w+)\(([^)]*)\)", part)
            if not match:
                raise ValueError(f"Invalid graph specification: {part}")
            name, param_str = match.groups()
            param_vars = [x.strip() for x in param_str.split(",") if x.strip()]
            specs.append((name, param_vars))
        return specs

    def _parse_ranges(self, range_str):
        ranges = []
        for part in range_str.split("|"):
            part = part.strip()
            if "*" in part:
                subranges = [self._expand_single_range(r) for r in part.split("*")]
                product = list(itertools.product(*subranges))
                ranges.append(product)
            else:
                single = self._expand_single_range(part)
                ranges.append(single)
        return ranges

    def _expand_single_range(self, s):
        match = re.fullmatch(r"\((\d+),\s*(\d+)\)", s.strip())
        if not match:
            raise ValueError(f"Invalid range format: {s}")
        lo, hi = map(int, match.groups())
        return list(range(lo, hi + 1))

    def _parse_generators(self, gen_str):
        return [s.strip() for s in gen_str.split("|")]

    def _construct_all(self):
        all_groups = []
        for (name, vars_), param_set, source in zip(self.graph_specs, self.range_specs, self.generators):
            if source not in __graph_source_registry__:
                raise ValueError(f"Unknown generator source: '{source}'")
            source_dict = __graph_source_registry__[source]
            if name not in source_dict:
                raise ValueError(f"Graph type '{name}' not found in source '{source}'")

            graphs = []
            if isinstance(param_set[0], tuple):
                for values in param_set:
                    param_dict = dict(zip(vars_, values))
                    param_ordered = [param_dict[var] for var in vars_]
                    G = source_dict[name](*param_ordered)
                    G.graph["label"] = f"{name}({', '.join(map(str, param_ordered))})"
                    graphs.append(G)
            else:
                for val in param_set:
                    G = source_dict[name](val)
                    G.graph["label"] = f"{name}({val})"
                    graphs.append(G)
            all_groups.append(graphs)
        return all_groups

    def group_sizes(self):
        return [len(glist) for glist in self.graph_groups]

    def get_all(self):
        return self.generated_graphs

    def get(self, index=0):
        return self.generated_graphs[index]

    def get_labels(self):
        return [G.graph.get("label", f"Graph {i}") for i, G in enumerate(self.generated_graphs)]

    def visualize_all(self):
        for i, G in enumerate(self.generated_graphs):
            plt.figure(figsize=(3, 3))
            nx.draw(G, with_labels=True)
            plt.title(f"Graph {i}")
            plt.show()


class GraphOps:
    def __init__(self, graph: str, operations: str, generator: str, visualize: bool = False):
        self.graph_str = graph
        self.operations = [op.strip() for op in operations.split(">>")]
        self.generator = generator.strip()

        self.graph = self._construct_graph()
        self.result_graph = self._apply_operations()

        if visualize:
            self.visualize_all()

    def _construct_graph(self):
        construct = GraphConstruct(self.graph_str, self.generator)
        return construct.get()

    def _apply_operations(self):
        G = self.graph
        for op in self.operations:
            if op not in __graph_operations_registry__:
                raise ValueError(f"Operation '{op}' not registered.")
            G = __graph_operations_registry__[op](G)
        return G

    def visualize_all(self):
        plt.figure(figsize=(3, 3))
        nx.draw(self.result_graph, with_labels=True)
        plt.title("Graph after operations")
        plt.show()

    def get(self):
        return self.result_graph

    def get_all(self):
        return [self.result_graph]

    def get_labels(self):
        return ["Graph after operations"]
    
class GraphBatchOps:
    def __init__(self, graphs: object, operations: str, visualize: bool = False):
        if not hasattr(graphs, "get_all") or not hasattr(graphs, "group_sizes"):
            raise TypeError("Input must have 'get_all()' and 'group_sizes' methods.")

        self.graphs = graphs.get_all()
        group_sizes = graphs.group_sizes()

        raw_blocks = [op.strip() for op in operations.split("|")]
        if len(raw_blocks) != len(group_sizes):
            raise ValueError(
                f"Number of operation blocks ({len(raw_blocks)}) must match number of graph groups ({len(group_sizes)})."
            )

        self.op_blocks = []
        for op, size in zip(raw_blocks, group_sizes):
            self.op_blocks.extend([op] * size)

        if len(self.op_blocks) != len(self.graphs):
            raise RuntimeError("Mismatch between operations and graph count after expansion.")

        self.result_graphs = self._apply_all()
        if visualize:
            self.visualize_all()

    def _apply_all(self):
        results = []
        for i, (G, ops) in enumerate(zip(self.graphs, self.op_blocks)):
            base_label = G.graph.get("label", f"Graph {i}")
            original_type = base_label.split("(")[0].strip()

            for op in ops.split(">>"):
                op = op.strip()
                if op not in __graph_operations_registry__:
                    raise ValueError(f"Operation '{op}' not registered.")
                G = __graph_operations_registry__[op](G)

            G.graph["label"] = f"{base_label} after ops"
            results.append(G)
        return results

    def visualize_all(self):
        for i, G in enumerate(self.result_graphs):
            plt.figure(figsize=(3, 3))
            nx.draw(G, with_labels=True)
            plt.title(f"Graph {i} after ops")
            plt.show()

    def get_all(self):
        return self.result_graphs

    def get(self, index=0):
        return self.result_graphs[index]

    def get_labels(self):
        return [G.graph.get("label", f"Graph {i} after ops") for i, G in enumerate(self.result_graphs)]


