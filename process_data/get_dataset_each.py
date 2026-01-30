# coding=utf-8
import re
import random
import numpy as np
import pickle, json
import networkx as nx
from tqdm import tqdm
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import dgl
from dgl import from_networkx
from graph2dgl import node_feat_extra_word, edge_feat_extra_word
import os


def collect_filenames(design_list_path):
    with open(design_list_path) as f:
        data = json.load(f)

    if isinstance(data, dict):
        all_names = set()
        for key in data:
            if isinstance(data[key], list):
                all_names.update(data[key])
    else:
        all_names = set(data)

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


def load_graph(design_name, ep):
    with open(f"{data_dir}/graph/{design_name}/{ep}_ori.pkl", 'rb') as f:
        ori_graph = pickle.load(f)
    with open(f"{data_dir}/graph/{design_name}/{ep}_ori_node_dict.pkl", 'rb') as f:
        ori_node_dict = pickle.load(f)

    with open(f"{data_dir}/pos/graph/{design_name}/{ep}_pos.pkl", 'rb') as f:
        pos_graph = pickle.load(f)
    with open(f"{data_dir}/pos/graph/{design_name}/{ep}_pos_node_dict.pkl", 'rb') as f:
        pos_node_dict = pickle.load(f)

    return ori_graph, ori_node_dict, pos_graph, pos_node_dict


def construct_graph(graph, node_dict):
    g_nx = nx.DiGraph(graph)
    feat_matrix = []
    for node_name in g_nx.nodes():
        if node_name not in node_dict:
            feat_vec = np.array([0 for i in range(28)])
        else:
            node = node_dict[node_name]
            feat_vec = node_feat_extra_word(node_name, node, g_nx, node_dict)
        feat_matrix.append(feat_vec)
    feat_matrix = np.array(feat_matrix)
    feat_matrix = torch.FloatTensor(feat_matrix)

    feat_matrix_edge = []
    for edge_pair in g_nx.edges():
        edge_vec = edge_feat_extra_word(edge_pair, g_nx, node_dict)
        feat_matrix_edge.append(edge_vec)
    feat_matrix_edge = np.array(feat_matrix_edge)
    feat_matrix_edge = torch.FloatTensor(feat_matrix_edge)

    dgl_graph = from_networkx(g_nx)
    dgl_graph.ndata['feat'] = feat_matrix
    dgl_graph.edata['feat'] = feat_matrix_edge
    spd, path = dgl.shortest_dist(dgl_graph, root=None, return_paths=True)
    dgl_graph.ndata['spd'] = spd
    dgl_graph.ndata['path'] = path
    assert dgl_graph.num_nodes() != 0 and dgl_graph.num_edges() != 0
    return dgl_graph


# if num_node >= 3k, remove constant node
def construct_graph_short(graph, node_dict):
    g_nx = nx.DiGraph(graph)
    initial_node_count = g_nx.number_of_nodes()

    if initial_node_count > 3000:
        constant_nodes = [node for node in g_nx.nodes() if 'Constant' in str(node)]
        if constant_nodes:
            num_needed_to_drop = initial_node_count - 3000
            num_to_actually_drop = min(num_needed_to_drop, len(constant_nodes))
            nodes_to_remove = random.sample(constant_nodes, num_to_actually_drop)
            g_nx.remove_nodes_from(nodes_to_remove)

    feat_matrix = []
    for node_name in g_nx.nodes():
        if node_name not in node_dict:
            feat_vec = np.array([0 for i in range(28)])
        else:
            node = node_dict[node_name]
            feat_vec = node_feat_extra_word(node_name, node, g_nx, node_dict)
        feat_matrix.append(feat_vec)
    feat_matrix = np.array(feat_matrix)
    feat_matrix = torch.FloatTensor(feat_matrix)

    feat_matrix_edge = []
    for edge_pair in g_nx.edges():
        edge_vec = edge_feat_extra_word(edge_pair, g_nx, node_dict)
        feat_matrix_edge.append(edge_vec)
    feat_matrix_edge = np.array(feat_matrix_edge)
    feat_matrix_edge = torch.FloatTensor(feat_matrix_edge)

    dgl_graph = from_networkx(g_nx)
    dgl_graph.ndata['feat'] = feat_matrix
    dgl_graph.edata['feat'] = feat_matrix_edge
    spd, path = dgl.shortest_dist(dgl_graph, root=None, return_paths=True)
    dgl_graph.ndata['spd'] = spd
    dgl_graph.ndata['path'] = path
    assert dgl_graph.num_nodes() != 0 and dgl_graph.num_edges() != 0
    return dgl_graph


def run_one_ep(design_name, ep):

    ori_graph, ori_node_dict, pos_graph, pos_node_dict = load_graph(design_name, ep)

    ori_dgl_graph = construct_graph_short(ori_graph, ori_node_dict)
    pos_dgl_graph = construct_graph_short(pos_graph, pos_node_dict)

    return ori_dgl_graph, pos_dgl_graph


def process_summary(summary_path):
    with open(summary_path, 'r') as f:
        lines = f.readlines()
    documents = ""
    for line in lines:
        line = re.sub(r'\n', '', line)
        documents += line
    return documents


def save_dataset(design_list, dataset_type='pretrain'):
    data_dict = {}
    summary_data = {'ori': [], 'pos': []}

    os.makedirs(f"{data_dir}/processed/graph", exist_ok=True)
    os.makedirs(f"{data_dir}/processed/{split_ratio}/{dataset_type}", exist_ok=True)

    for design in design_list:
        with open(f"{data_dir}/labels/{design}/registers.json", 'r') as f:
            reg_list = json.load(f)

        for ep in tqdm(reg_list, desc=f"Design: {design}"):
            norm_ep = normalize_name(ep)
            # print(f"Processing... Design: {design} EP: {norm_ep}")

            if os.path.exists(f'{data_dir}/processed/graph/{design}_{norm_ep}.pkl'):
                pass
            else:
                ori_dgl_graph, pos_dgl_graph = run_one_ep(design, norm_ep)
                with open(f'{data_dir}/processed/graph/{design}_{norm_ep}.pkl', 'wb') as f:
                    pickle.dump((ori_dgl_graph, pos_dgl_graph), f)

            ori_summary_path = f"{data_dir}/summary/{design}/{norm_ep}.txt"
            pos_summary_path = f"{data_dir}/pos/summary/{design}/{norm_ep}.txt"
            ori_summary = process_summary(ori_summary_path)
            pos_summary = process_summary(pos_summary_path)
            summary_data['ori'].append(ori_summary)
            summary_data['pos'].append(pos_summary)

            data_dict[len(data_dict)] = [design, norm_ep]

    print(f"Total Circuits: {len(data_dict)}")

    with open(f'{data_dir}/processed/{split_ratio}/{dataset_type}/summary_dataset.json', 'w') as f:
        json.dump(summary_data, f)

    with open(f'{data_dir}/processed/{split_ratio}/{dataset_type}/data_dict_map.json', 'w') as f:
        json.dump(data_dict, f)


if __name__ == '__main__':
    global data_dir, split_ratio
    data_dir = "../data"
    split_ratio = '0.3-0.3-0.4'

    for dataset_type in ['train', 'valid', 'test']:
        design_list_path = f"{data_dir}/split/{split_ratio}/{dataset_type}.json"
        design_list = collect_filenames(design_list_path)
        if os.path.exists(f'{data_dir}/processed/{split_ratio}/{dataset_type}/data_dict_map.json'):
            continue
        save_dataset(design_list, dataset_type)
