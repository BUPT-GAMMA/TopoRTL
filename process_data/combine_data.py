# coding=utf-8
import torch
import pickle
import numpy as np
import os
import re
from tqdm import tqdm
import argparse
import json
from icecream import ic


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


def cal_graphs(data_dir):
    design_list = collect_filenames(f'{data_dir}/design_list.json')
    max_node_length = 0
    max_edge_length = 0
    max_level = 0
    for design in design_list:
        with open(f'{data_dir}/rtl_graph_only_ep/{design}_ep_graph.pkl', 'rb') as f:
            graph = pickle.load(f)
        max_node_length = max(max_node_length, graph.num_nodes())
        max_edge_length = max(max_edge_length, graph.num_edges())
        levels = graph.ndata['levels'].max()
        max_level = max(max_level, levels)

    print(f'Max Node Length: {max_node_length}')
    print(f'Max Edge Length: {max_edge_length}')
    print(f'Max Level: {max_level}')


def create_circuit_registry_mapping(original_dict):
    circuit_registry = {}
    for str_index, (circuit_name, reg_name) in original_dict.items():
        emb_row = int(str_index)
        if circuit_name not in circuit_registry:
            circuit_registry[circuit_name] = {}
        circuit_registry[circuit_name][reg_name] = emb_row
    return circuit_registry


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


def load_labels(opt, design_list, max_node_length):
    dataset_size = len(design_list)
    wns_labels = np.zeros(dataset_size, dtype=float)
    tns_labels = np.zeros(dataset_size, dtype=float)
    area_labels = np.zeros(dataset_size, dtype=float)
    power_labels = np.zeros(dataset_size, dtype=float)
    slack_labels = np.zeros((dataset_size, max_node_length), dtype=float)

    for index, design in enumerate(design_list):
        with open(f"{opt.data_dir}/labels/{design}/ppa.json") as f:
            ppa_labels = json.load(f)
        wns_labels[index] = ppa_labels['wns']
        tns_labels[index] = ppa_labels['tns']
        area_labels[index] = ppa_labels['area']
        power_labels[index] = ppa_labels['power']

        with open(f"{opt.data_dir}/labels/{design}/registers.json") as f:
            reg_list = json.load(f)
        with open(f"{opt.data_dir}/labels/{design}/slack_w.json") as f:
            reg_labels = json.load(f)
        with open(f'{opt.data_dir}/rig/{design}_rig_map_dgl.pkl', 'rb') as f:
            reg_to_dgl_id = pickle.load(f)
        for reg in reg_list:
            norm_reg = normalize_name(reg)
            slack_labels[index][reg_to_dgl_id[norm_reg]] = reg_labels[reg]

    return wns_labels, tns_labels, area_labels, power_labels, slack_labels


def generate(opt, split_file, output, load_label=False):
    max_node_length = 1500
    max_edge_length = 15000  # contain both data and control edges

    with open(f'{opt.data_dir}/processed/{opt.split_ratio}/{output}/graph_embs.pkl', 'rb') as f:
        graph_embs = pickle.load(f)
    with open(f'{opt.data_dir}/processed/{opt.split_ratio}/{output}/summary_embs.pkl', 'rb') as f:
        summary_embs = pickle.load(f)
    with open(f'{opt.data_dir}/processed/{opt.split_ratio}/{output}/data_dict_map.json', 'r') as f:
        circuit_map_old = json.load(f)
    circuits_map = create_circuit_registry_mapping(circuit_map_old)

    design_list = collect_filenames(split_file)

    dataset_size = len(design_list)

    # 0 [pad]; 1 [cls]
    data_index = np.ones((dataset_size, max_node_length), dtype=int) * -2
    graph_edge = np.zeros((dataset_size, max_edge_length, 2), dtype=int)
    graph_features = []
    summary_features = []

    if not load_label:
        wns_labels = np.zeros(dataset_size, dtype=float)
        tns_labels = np.zeros(dataset_size, dtype=float)
        area_labels = np.zeros(dataset_size, dtype=float)
        power_labels = np.zeros(dataset_size, dtype=float)
        slack_labels = np.zeros((dataset_size, max_node_length), dtype=float)
    else:
        # wns/tns/area/power labels are ordered by design_list
        # slack labels are ordered by design_list+dgl_ids
        wns_labels, tns_labels, area_labels, power_labels, slack_labels = load_labels(opt, design_list, max_node_length)

    bit_width = np.zeros((dataset_size, max_node_length), dtype=float)
    in_degree = np.zeros((dataset_size, max_node_length), dtype=float)
    out_degree = np.zeros((dataset_size, max_node_length), dtype=float)
    max_path = np.zeros((dataset_size, max_node_length), dtype=float)
    min_path = np.zeros((dataset_size, max_node_length), dtype=float)
    density = np.zeros((dataset_size, max_node_length), dtype=float)
    edge_type = np.ones((dataset_size, max_edge_length), dtype=int) * -1

    length_node = 0
    for index, design in enumerate(tqdm(design_list)):
        # print(f'Processing Circuit: {design}...')
        # map reg <-> graph/text emb row id
        circuit_map = circuits_map[design]

        with open(f'{opt.data_dir}/rig/{design}_rig.pkl', 'rb') as f:
            circuit = pickle.load(f)
        with open(f'{opt.data_dir}/rig/{design}_rig_map_dgl.pkl', 'rb') as f:
            reg_to_dgl_id = pickle.load(f)

        # construct graph & summary features
        dgl_id_to_reg = {v: k for k, v in reg_to_dgl_id.items()}
        for dgl_id in range(circuit.num_nodes()):
            reg_name = dgl_id_to_reg[dgl_id]
            graph_emb_row = circuit_map[reg_name]
            summary_emb_row = circuit_map[reg_name]

            graph_features.append(graph_embs[graph_emb_row])
            summary_features.append(summary_embs[summary_emb_row])

        # construct node sequence (graph & summary)
        levels = circuit.ndata['reg_level'].numpy().tolist()
        dgl_ids = list(range(circuit.num_nodes()))
        sorted_nodes = sorted(zip(levels, dgl_ids), key=lambda x: (x[0], x[1]))

        circuit_nodes = [-1]
        current_pos = 1
        edge_map_dict = {}  # map original dgl_id to sequence pos
        for level, dgl_id in sorted_nodes:
            circuit_nodes.append(dgl_id + length_node)
            edge_map_dict[dgl_id] = current_pos
            current_pos += 1

        if circuit.num_edges() > 0:
            # construct graph edges
            src_nodes, dst_nodes = circuit.edges()
            # map dgl_id in edge_index to sequence position
            src_nodes_list = src_nodes.tolist()
            dst_nodes_list = dst_nodes.tolist()
            edge_type_list = circuit.edata['type'].tolist()

            mapped_edges_with_types = [
                [edge_map_dict[src], edge_map_dict[dst], edge_type]
                for src, dst, edge_type in zip(src_nodes_list, dst_nodes_list, edge_type_list)
            ]
            edge_with_type_tensor = torch.tensor(mapped_edges_with_types, dtype=torch.long)
            edge_tensor = edge_with_type_tensor[:, :2]
            edge_type_tensor = edge_with_type_tensor[:, -1]
            graph_edge[index, 0:len(src_nodes), :] = edge_tensor
            edge_type[index, 0:len(src_nodes)] = edge_type_tensor

        # order dgl_id-type slack labels by position-type labels
        ordered_slack_labels = []
        for node_repr_in_seq in circuit_nodes:
            if node_repr_in_seq >= 0:  # valid rig node
                original_dgl_id = node_repr_in_seq - length_node
                ordered_slack_labels.append(slack_labels[index][original_dgl_id])
            else:
                ordered_slack_labels.append(0.0)
        slack_labels_ordered = np.array(ordered_slack_labels, dtype=float)
        slack_labels[index][:len(circuit_nodes)] = slack_labels_ordered

        data_index[index, 0:len(circuit_nodes)] = circuit_nodes

        # ------------- start: process node attribute feature
        node_attributes_map = {
            'bit_width': bit_width,
            'in_degree': in_degree,
            'out_degree': out_degree,
            'max_path': max_path,
            'min_path': min_path,
            'density': density
        }

        for attr_name, dest_array in node_attributes_map.items():
            attribute_data = circuit.ndata[attr_name].tolist()
            ordered_values = []
            for node_repr_in_seq in circuit_nodes:
                if node_repr_in_seq >= 0:  # It's a valid node
                    original_dgl_id = node_repr_in_seq - length_node
                    # Look up the value for the original DGL ID
                    ordered_values.append(attribute_data[original_dgl_id][-1])
                else:
                    # Append a default value (0.0) for placeholders like -1
                    ordered_values.append(0.0)
            attribute_data_ordered = np.array(ordered_values, dtype=float)
            dest_array[index][:len(ordered_values)] = attribute_data_ordered
        # ------------- end: process node attribute feature

        length_node += circuit.num_nodes()
        assert data_index.max().item() == length_node - 1

    assert len(graph_features) == len(summary_features)
    assert len(graph_features) == data_index.max().item() + 1, print(f"Feature: {len(graph_features)} , Node Index: {data_index.max().item() + 1}")

    data_index += 2
    directory = f'{opt.data_dir}/processed/{opt.split_ratio}/{output}/'
    os.makedirs(directory, exist_ok=True)
    file = open(f'{directory}/{output}.pkl', 'wb')
    pickle.dump({'data_index': data_index,
                 'graph_features': torch.stack(graph_features), 'summary_features': torch.stack(summary_features),
                 'graph_edges': graph_edge, 'edge_type': edge_type,
                 'wns': wns_labels, 'tns': tns_labels, 'area': area_labels, 'power': power_labels, 'slack': slack_labels,
                 'bit_width': bit_width, 'in_degree': in_degree, 'out_degree': out_degree,
                 'max_path': max_path, 'min_path': min_path, 'density': density,
                 'design_list': design_list}, file)
    file.close()


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='../data')
    parser.add_argument('--split_ratio', type=str, default='0.3-0.3-0.4')
    parser.add_argument('--task', default='pretrain', type=str,
                        choices=['pretrain', 'ppa'])
    opt, unknown = parser.parse_known_args()
    return opt


if __name__ == "__main__":
    opt = parse_opt()

    for dataset in ['train', 'valid', 'test']:
        generate(opt, f'{opt.data_dir}/split/{opt.split_ratio}/{dataset}.json', dataset, load_label=True)

