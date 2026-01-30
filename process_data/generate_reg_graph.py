# coding=utf-8
import operator
from tqdm import tqdm
import os, json, pickle, re
import numpy as np
import networkx as nx
import time
import json
import torch
import torch.nn as nn
import dgl
from dgl import from_networkx
import itertools


def collect_filenames(design_list_path):
    with open(design_list_path) as f:
        data = json.load(f)

    all_names = set()
    for key in data:
        if isinstance(data[key], list):
            all_names.update(data[key])
    return sorted(list(all_names))


# from rename file
def normalize_name(name):
    """
    Normalizes a variable name:
    1. If starts with '\', removes it for processing (but it's part of the original name).
    2. Replaces non-alphanumeric (excluding '_') characters with '_'.
    """
    processed_name = name
    if processed_name.startswith('\\'):
        processed_name = processed_name[1:]
    # Replace non-alphanumeric (excluding '_') with '_'
    processed_name = re.sub(r'[^a-zA-Z0-9_]', '_', processed_name)
    # Collapse multiple underscores
    processed_name = re.sub(r'_+', '_', processed_name)
    # # Remove leading/trailing underscores that might result
    # processed_name = processed_name.strip('_')

    # check grammar
    assert processed_name != ''
    assert not processed_name[0].isdigit()
    assert processed_name[0] != '$'

    return processed_name


def create_cdfg_rig(connect_dict, reg_list):
    valid_nodes = set(reg_list)

    G = nx.DiGraph()
    G.add_nodes_from(valid_nodes)

    for target_node, connections in connect_dict.items():
        if target_node not in valid_nodes:
            continue
        for source_node in connections.get('control', []):
            if source_node in valid_nodes:
                G.add_edge(source_node, target_node, type='control')
        for source_node in connections.get('data', []):
            if source_node in valid_nodes:
                G.add_edge(source_node, target_node, type='data')

    return G


def get_reg_level_scc(G_reg, edge_type='all'):
    if edge_type not in ['all', 'data', 'control']:
        raise ValueError("edge_type must be one of 'all', 'data', or 'control'")

    G_sub = G_reg.copy()

    if edge_type != 'all':
        edges_to_remove = [
            (u, v) for u, v, data in G_reg.edges(data=True)
            if data.get('type') != edge_type
        ]
        G_sub.remove_edges_from(edges_to_remove)

    loops = list(nx.selfloop_edges(G_sub))
    G_sub.remove_edges_from(loops)

    scc_list = list(nx.strongly_connected_components(G_sub))
    if not scc_list:
        return {}

    reg2comp = {r: i for i, comp in enumerate(scc_list) for r in comp}

    C = nx.condensation(G_sub, scc_list)

    level = {}
    for comp_id in nx.topological_sort(C):
        preds = list(C.predecessors(comp_id))
        level[comp_id] = 0 if not preds else max(level[p] for p in preds) + 1

    reg_level = {r: level[reg2comp[r]] for r in G_sub.nodes()}

    return reg_level


def get_custom_weight(u, v, edge_data):
    if 'Partselect' in v:
        return 0
    else:
        return 1


def construct_features(design_name, G_reg, reg_list):
    # Dictionaries to hold the feature values for each node
    feature_bit_width = {}
    feature_max_path = {}
    feature_min_path = {}
    feature_density = {}

    for reg in reg_list:
        # --- 1. Bit Width (Unchanged) ---
        try:
            bit_width = 1
            # Assuming data_dir is defined globally
            with open(f"{data_dir}/cone/{design_name}/{reg}.v") as f:
                verilog_code = f.read()
            pattern = re.compile(r'\boutput\b(?:\s+reg)?\s+(?:\[\s*(\d+)\s*:\s*(\d+)\s*\])?\s+' + reg + r'\b')
            match = pattern.search(verilog_code)
            if match and match.group(1) is not None:
                high, low = int(match.group(1)), int(match.group(2))
                bit_width = abs(high - low) + 1
            feature_bit_width[reg] = bit_width
        except FileNotFoundError:
            feature_bit_width[reg] = 1

        # print(f"Extract design: {design_name} -- {reg} -- {feature_bit_width[reg]}")

        # --- 2. Path Length (MODIFIED LOGIC) ---
        # try:
        with open(f"{data_dir}/graph/{design_name}/{reg}_ori.pkl", 'rb') as f:
            cone_graph = pickle.load(f)
        cone_g = nx.DiGraph(cone_graph)

        feature_density[reg] = nx.density(cone_g)

        edges_to_remove = list(cone_g.in_edges(reg))
        cone_g.remove_edges_from(edges_to_remove)

        assert nx.is_directed_acyclic_graph(cone_g), \
            f"ERROR: Cycle detected in cone graph for register '{reg}' after modification."

        # --- New logic starts here ---
        predecessors = set(G_reg.predecessors(reg))

        shortest_paths = nx.single_source_shortest_path_length(cone_g, source=reg)
        valid_shortest_paths = [length for length in shortest_paths.values() if length > 0]

        predecessor_path_lengths = sorted([length for target, length in shortest_paths.items() if target in predecessors])
        min_len = np.mean(predecessor_path_lengths[:3]) if predecessor_path_lengths else min(valid_shortest_paths)
        feature_min_path[reg] = min_len

        global_max_length = max(valid_shortest_paths)
        preprocess_max_length = predecessor_path_lengths[-3:]

        max_len = np.mean([global_max_length] + preprocess_max_length) if valid_shortest_paths else 1
        feature_max_path[reg] = max_len

    # --- 3. Attach features (Unchanged) ---
    in_degrees = dict(G_reg.in_degree())
    out_degrees = dict(G_reg.out_degree())
    nx.set_node_attributes(G_reg, feature_bit_width, 'bit_width')
    nx.set_node_attributes(G_reg, in_degrees, 'in_degree')
    nx.set_node_attributes(G_reg, out_degrees, 'out_degree')
    nx.set_node_attributes(G_reg, feature_max_path, 'max_path')
    nx.set_node_attributes(G_reg, feature_min_path, 'min_path')
    nx.set_node_attributes(G_reg, feature_density, 'density')

    return G_reg


def nx_to_dgl_with_ordered_nodes(nx_graph, ordered_node_list):
    """
    Converts a NetworkX graph to a DGL graph, ensuring DGL node IDs
    match the order of a given node list.

    Args:
        nx_graph (nx.DiGraph): The input NetworkX graph with node and edge features.
        ordered_node_list (list): A list of node names in the desired order.
                                  The index in this list will be the node's ID in the DGL graph.

    Returns:
        dgl.DGLGraph: The converted DGL graph.
        dict: A mapping from node name (str) to DGL ID (int).
    """
    # 1. Create the mapping from register name to the desired DGL integer ID
    node_to_dgl_id = {node_name: i for i, node_name in enumerate(ordered_node_list)}

    # 2. Get graph structure (edges) using the new integer IDs
    src_ids, dst_ids = [], []
    edge_features = {}  # To store edge features

    for u, v, data in nx_graph.edges(data=True):
        src_ids.append(node_to_dgl_id[u])
        dst_ids.append(node_to_dgl_id[v])

        # Store edge features, keyed by feature name
        for key, value in data.items():
            if key not in edge_features:
                edge_features[key] = []
            edge_features[key].append(value)

    # 3. Create the DGL graph
    # It's crucial to set num_nodes to handle registers that might be isolated (no edges)
    dgl_graph = dgl.graph((src_ids, dst_ids), num_nodes=len(ordered_node_list))

    # 4. Transfer node features from NetworkX to DGL
    # The features must be collected in the same order as ordered_node_list
    node_feature_keys = list(next(iter(nx_graph.nodes(data=True)))[1].keys())

    for key in node_feature_keys:
        # Create a list of features, ensuring the order matches the DGL IDs
        features = [nx_graph.nodes[node_name][key] for node_name in ordered_node_list]

        # Convert to a PyTorch tensor and attach to the DGL graph.
        # Use float32 for features, as this is standard for most ML models.
        dgl_graph.ndata[key] = torch.tensor(features, dtype=torch.float32).unsqueeze(1)

    # 5. Transfer edge features from NetworkX to DGL
    for key, values in edge_features.items():
        # A common practice is to map string types to integers
        if key == 'type':
            # 'data' -> 0, 'control' -> 1
            tensor_values = [0 if v == 'data' else 1 for v in values]
            dgl_graph.edata[key] = torch.tensor(tensor_values, dtype=torch.long)
        else:  # For any other potential numeric edge features
            dgl_graph.edata[key] = torch.tensor(values, dtype=torch.float32)

    return dgl_graph, node_to_dgl_id


def get_reg_graph(design_name, record_logfile=None):
    print(f'Processing... {design_name}', file=record_logfile)
    reg_list_path = f'{data_dir}/labels/{design_name}/registers.json'
    with open(reg_list_path, 'r') as f:
        reg_list = json.load(f)
    reg_list = sorted([normalize_name(reg) for reg in reg_list])

    connect_path = f'{data_dir}/connect/{design_name}.json'
    with open(connect_path, 'r') as f:
        connect_dict = json.load(f)

    start_time = time.time()
    # construct cdfg rig graph
    rig = create_cdfg_rig(connect_dict, reg_list)

    # get reg level and construct reg feature from graph topology
    reg_level = get_reg_level_scc(rig, 'all')
    nx.set_node_attributes(rig, reg_level, 'reg_level')

    rig = construct_features(design_name, rig, reg_list)

    # transfer nx.graph to dgl.graph
    # make dgl.graph node id equal to reg_list(ordered)
    dgl_graph, reg_to_dgl_id = nx_to_dgl_with_ordered_nodes(rig, reg_list)

    with open(f"{save_dir}/{design_name}_rig.pkl", 'wb') as f:
        pickle.dump(dgl_graph, f)
    with open(f"{save_dir}/{design_name}_rig_map_dgl.pkl", 'wb') as f:
        pickle.dump(reg_to_dgl_id, f)
    print(f'Successfully Saved! Total Costs:{time.time()-start_time}', file=record_logfile)


if __name__ == "__main__":
    global cmd, data_dir, save_dir
    cmd = "ori"
    data_dir = '../data'
    save_dir = f"{data_dir}/rig"
    os.makedirs(save_dir, exist_ok=True)

    design_list_path = f"../total_design_list_valid.json"
    design_list = collect_filenames(design_list_path)

    record_logfile = open(f"check_rig_time.log", "a", encoding="utf-8")
    for design in tqdm(design_list):
        if os.path.exists(f"{save_dir}/{design}_rig.pkl"):
            continue
        get_reg_graph(design, record_logfile=record_logfile)
    record_logfile.close()

