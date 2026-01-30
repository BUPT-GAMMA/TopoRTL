import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from datetime import datetime
import torch
from torch import nn
from torch.utils.data import DataLoader
from utils.utils import CircuitDataset
from models.TopoRTL import TopoRTL
import argparse
import json
import pickle
from tqdm import tqdm


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--opt', default='adam', type=str)
    parser.add_argument('--sigma', default=0.005, type=float)
    parser.add_argument('--dropout', default=0.2, type=float)
    parser.add_argument('--nhead', default=4, type=int)
    parser.add_argument('--nlayer', default=3, type=int)
    parser.add_argument('--device', default=3, type=int)
    parser.add_argument('--epoch', default=50, type=int)
    parser.add_argument('--batch_size', default=6, type=int)
    parser.add_argument('--embedding_size', default=768, type=int)
    parser.add_argument('--hidden_dim', default=384, type=int)
    parser.add_argument('--forward_dim', default=768, type=int)
    parser.add_argument('--split_ratio', type=str, default='0.3-0.3-0.4')
    parser.add_argument('--pretrain_dir', default='./save/0.3-0.3-0.4/0129_1341', type=str)

    parser.add_argument('--wo_bit_width', action='store_true')
    parser.add_argument('--wo_density', action='store_true')
    parser.add_argument('--wo_max_path', action='store_true')

    opt, unknown = parser.parse_known_args()
    return opt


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


def save_opt_settings(opt, log_dir):
    settings_path = os.path.join(log_dir, 'settings.json')

    settings_dict = {}
    for key, value in vars(opt).items():
        try:
            json.dumps(value)
            settings_dict[key] = value
        except TypeError:
            settings_dict[key] = str(value)

    with open(settings_path, 'w') as f:
        json.dump(settings_dict, f, indent=4)

    print(f"Saved settings to {settings_path}")


class PPAPredicter(nn.Module):
    def __init__(self, pre_param_path, opt):
        super(PPAPredicter, self).__init__()
        self.opt = opt
        self.pre_model = TopoRTL(
            graph_nhead=opt.nhead, graph_num_encoder_layers=opt.nlayer, graph_dropout=opt.dropout,
            graph_embedding_size=opt.embedding_size, graph_max_len=2000, graph_dim_feedforward=opt.forward_dim,
            summary_nhead=opt.nhead, summary_num_encoder_layers=opt.nlayer, summary_dropout=opt.dropout,
            summary_embedding_size=opt.embedding_size, summary_max_len=2000, summary_dim_feedforward=opt.forward_dim,
            nhid=opt.hidden_dim, predict=True, opt=opt)

        pre_param = torch.load(pre_param_path, map_location=f'cuda:{opt.device}')
        self.pre_model.load_state_dict(pre_param)
        del pre_param

    def forward_global(self, index, graph_edges, edge_types, bit_width, max_path, density):
        x_output, x, graph, graph_emb, summary, summary_emb = self.pre_model(index, graph_edges, edge_types, bit_width, max_path, density)

        return x_output[:, 0, :]

    def forward_local(self, index, graph_edges, edge_types, bit_width, max_path, density):
        x_output, x, graph, graph_emb, summary, summary_emb = self.pre_model(index, graph_edges, edge_types, bit_width, max_path, density)
        return x_output


def get_global_emb(model, dataloader, dataset, device, design_list):
    model.eval()
    collect_data = {}
    with torch.no_grad():
        model.pre_model.set_graph_features(dataset.graph_features.to(device))
        model.pre_model.set_summary_features(dataset.summary_features.to(device))
        for i, batch in enumerate(dataloader):
            design_name = design_list[i]
            index, graph_edges, edge_types, bit_width, density, max_path, label_dict = batch

            # Get embedding from the model
            emb_output = model.forward_global(index.to(device), graph_edges.to(device), edge_types.to(device),
                                              bit_width.to(device), max_path.to(device), density.to(device))
            emb_output = emb_output.squeeze(1).cpu().numpy()
            collect_data[design_name] = {'global_emb': emb_output,
                                         'wns': label_dict['wns'].float().item(), 'tns': label_dict['tns'].float().item(),
                                         'area': label_dict['area'].float().item(), 'power': label_dict['power'].float().item()}

    return collect_data


def get_local_emb(model, dataloader, dataset, device, design_list):
    model.eval()
    collect_data = {}
    with torch.no_grad():
        model.pre_model.set_graph_features(dataset.graph_features.to(device))
        model.pre_model.set_summary_features(dataset.summary_features.to(device))
        for i, batch in enumerate(dataloader):
            design_name = design_list[i]
            index, graph_edges, edge_types, bit_width, density, max_path, label_dict = batch
            node_mask = (index[:, :] > 1)
            output = model.forward_local(index.to(device), graph_edges.to(device), edge_types.to(device),
                                         bit_width.to(device), max_path.to(device), density.to(device)).squeeze(1)

            collect_data[design_name] = {'local_emb': output[node_mask].cpu().reshape(-1, output.size(-1)).numpy(),
                                         'slack': label_dict['slack'][node_mask].float().cpu().view(-1).numpy()}

    return collect_data


def process_and_save_embeddings(model, dataloader, dataset, design_list, epoch_save_dir, device, data_type='train'):
    print(f"\n--- Processing {data_type} set ---")

    global_data = get_global_emb(model, dataloader, dataset, device, design_list)
    local_data = get_local_emb(model, dataloader, dataset, device, design_list)

    print(f"Saving {data_type} embeddings to {epoch_save_dir}...")
    for design_name in tqdm(design_list, desc=f"Saving {data_type} Files"):
        if design_name not in global_data or design_name not in local_data:
            print(f"Warning: Missing data for design '{design_name}'. Skipping.")
            continue

        combined_data = {**global_data[design_name], **local_data[design_name]}

        output_filepath = os.path.join(epoch_save_dir, f"{design_name}.pkl")

        with open(output_filepath, 'wb') as f:
            pickle.dump(combined_data, f)

    print(f"--- Finished processing {data_type} set ---")


if __name__ == '__main__':
    opt = parse_opt()
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_dir = f"./embed/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    save_opt_settings(opt, save_dir)

    # --- Data and Feature Loading ---
    print("\n--- Loading datasets and features ---")
    train_design_list = collect_filenames(f"./data/split/{opt.split_ratio}/train.json")
    valid_design_list = collect_filenames(f"./data/split/{opt.split_ratio}/valid.json")
    test_design_list = collect_filenames(f"./data/split/{opt.split_ratio}/test.json")

    train_dataset = CircuitDataset(f'./data/processed/{opt.split_ratio}/train/train.pkl')
    valid_dataset = CircuitDataset(f'./data/processed/{opt.split_ratio}/valid/valid.pkl')
    test_dataset = CircuitDataset(f'./data/processed/{opt.split_ratio}/test/test.pkl')

    train_loader = DataLoader(dataset=train_dataset, batch_size=1, shuffle=False)
    valid_loader = DataLoader(dataset=valid_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False)

    device = torch.device(f"cuda:{opt.device}" if torch.cuda.is_available() and opt.device >= 0 else "cpu")
    print(f"Using device: {device}")

    for epoch in range(1, opt.epoch + 1):
        epoch_save_dir = f"{save_dir}/{epoch}"
        os.makedirs(epoch_save_dir, exist_ok=True)

        pretrain_weight_path = os.path.join(opt.pretrain_dir, f"epoch_{epoch}.pth")
        model = PPAPredicter(pretrain_weight_path, opt=opt).to(device)

        process_and_save_embeddings(model, train_loader, train_dataset, train_design_list, epoch_save_dir, device, 'train')
        process_and_save_embeddings(model, valid_loader, valid_dataset, valid_design_list, epoch_save_dir, device, 'valid')
        process_and_save_embeddings(model, test_loader, test_dataset, test_design_list, epoch_save_dir, device, 'test')
        del model
