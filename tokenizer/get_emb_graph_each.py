# coding=utf-8
import argparse
import json
import random
import os
import sys
import pickle
import numpy as np
from datetime import datetime
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.utils import set_seed
from ruamel.yaml import YAML
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.nn.utils.rnn import pad_sequence
from transformers.optimization import get_polynomial_decay_schedule_with_warmup
import dgl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.utils import TripletLoss
torch.autograd.set_detect_anomaly(True)
find_unused_parameters = True
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"
ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True, broadcast_buffers=False)
accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])


class TripletDataset(dgl.data.DGLDataset):
    def __init__(self, data_dir, graph_names):
        super().__init__(name='triplet_dataset')

        self.data_dir = data_dir
        self.graph_names = graph_names
        self.indices = list(range(len(self.graph_names)))

    def __len__(self):
        return len(self.graph_names)

    def __getitem__(self, idx):
        with open(f"{self.data_dir}/graph/{self.graph_names[idx]}", 'rb') as f:
            data = pickle.load(f)
            ori, pos = data

        while True:
            neg_idx = random.choice(self.indices)
            if neg_idx != idx:
                break

        with open(f"{self.data_dir}/graph/{self.graph_names[neg_idx]}", 'rb') as f:
            data = pickle.load(f)
            neg = data[0]
        del data
        return ori, pos, neg

    def process_graph_set(self, graphs):
        num_graphs = len(graphs)
        num_nodes = [g.num_nodes() for g in graphs]
        max_num_nodes = max(num_nodes)

        # Graphormer adds a virual node to the graph, which is connected to
        # all other nodes and supposed to represent the graph embedding. So
        # here +1 is for the virtual node.
        attn_mask = torch.zeros(num_graphs, max_num_nodes + 1, max_num_nodes + 1)

        node_feat = []
        in_degree, out_degree = [], []
        path_data = []
        # Since shortest_dist returns -1 for unreachable node pairs and padded
        # nodes are unreachable to others, distance relevant to padded nodes
        # use -1 padding as well.
        dist = -torch.ones((num_graphs, max_num_nodes, max_num_nodes), dtype=torch.long)

        for i in range(num_graphs):
            # A binary mask where invalid positions are indicated by True.
            attn_mask[i, :, num_nodes[i] + 1:] = 1

            # +1 to distinguish padded non-existing nodes from real nodes
            node_feat.append(graphs[i].ndata["feat"] + 1)

            in_degree.append(torch.clamp(graphs[i].in_degrees() + 1, min=0, max=512))
            out_degree.append(torch.clamp(graphs[i].out_degrees() + 1, min=0, max=512))

            # Path padding to make all paths to the same length "max_len".
            path = graphs[i].ndata["path"]
            path_len = path.size(dim=2)
            # shape of shortest_path: [n, n, max_len]
            max_len = 5
            if path_len >= max_len:
                shortest_path = path[:, :, :max_len]
            else:
                p1d = (0, max_len - path_len)
                # Use the same -1 padding as shortest_dist for
                # invalid edge IDs.
                shortest_path = F.pad(path, p1d, "constant", -1)
            pad_num_nodes = max_num_nodes - num_nodes[i]
            p3d = (0, 0, 0, pad_num_nodes, 0, pad_num_nodes)
            shortest_path = F.pad(shortest_path, p3d, "constant", -1)
            # +1 to distinguish padded non-existing edges from real edges
            edata = graphs[i].edata["feat"] + 1
            # shortest_dist pads non-existing edges (at the end of shortest
            # paths) with edge IDs -1, and th.zeros(1, edata.shape[1]) stands
            # for all padded edge features.
            edata = torch.cat((edata, torch.zeros(1, edata.shape[1]).to(edata.device)), dim=0)
            path_data.append(edata[shortest_path])

            dist[i, : num_nodes[i], : num_nodes[i]] = graphs[i].ndata["spd"]

        # node feat padding
        node_feat = pad_sequence(node_feat, batch_first=True)

        # degree padding
        in_degree = pad_sequence(in_degree, batch_first=True)
        out_degree = pad_sequence(out_degree, batch_first=True)
        path_data = torch.stack(path_data)

        return (attn_mask, node_feat, in_degree, out_degree, path_data, dist)

    def collate(self, samples):
        ori_graphs, pos_graphs, neg_graphs = zip(*samples)

        ori_data = self.process_graph_set(ori_graphs)
        pos_data = self.process_graph_set(pos_graphs)
        neg_data = self.process_graph_set(neg_graphs)

        return {'ori': ori_data, 'pos': pos_data, 'neg': neg_data}


def load_dataset(dataset_dir):
    with open(f"{dataset_dir}/data_dict_map.json", 'r') as f:
        graph_data = json.load(f)

    graph_names = []
    for data_index in graph_data:
        data_name = graph_data[data_index]
        graph_names.append(f"{data_name[0]}_{data_name[1]}.pkl")

    return graph_names


def average_results(loss_dict):
    loss_dict['total'] /= loss_dict['times']
    loss_dict['cl'] /= loss_dict['times']
    loss_dict['mlm'] /= loss_dict['times']
    return loss_dict


def train(args, config, model_save_path):
    set_seed(42)
    accelerator.print("Loading Dataset ...")
    ori_graphs, pos_graphs = load_dataset(args.dataset_dir)

    graph_dataset = TripletDataset(ori_graphs, pos_graphs)

    graph_dataloader = DataLoader(graph_dataset,
                                  batch_size=64,
                                  shuffle=False,
                                  collate_fn=graph_dataset.collate,
                                  drop_last=False
                                  )

    del ori_graphs, pos_graphs

    model = torch.load(model_save_path)
    accelerator.print(f'device {str(accelerator.device)} is used!')
    model, graph_dataloader = accelerator.prepare(model, graph_dataloader)

    cl_loss = TripletLoss(margin=1.0)
    valid_loss = {'total': 0, 'cl': 0, 'mlm': 0, 'times': 0}
    total_emb = []
    model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(graph_dataloader):
            # masked node modeling task
            loss_mlm = model.mlm_forward(batch['ori'])

            # contrastive learning task
            _, ori_embeds = model(batch['ori'])
            _, pos_embeds = model(batch['pos'])
            _, neg_embeds = model(batch['neg'])
            loss_cl = cl_loss(ori_embeds, pos_embeds, neg_embeds)
            total_emb.append(ori_embeds)

            # total loss
            total_loss = args.cl_weight * loss_cl + args.mlm_weight * loss_mlm

            valid_loss['total'] += total_loss.item()
            valid_loss['cl'] += loss_cl.item()
            valid_loss['mlm'] += loss_mlm.item()
            valid_loss['times'] += 1

        valid_loss = average_results(valid_loss)
        print(f"[Valid] Total: {valid_loss['total']:.4f} CL: {valid_loss['cl']:.4f} MLM: {valid_loss['mlm']:.4f}")

    # save emb to pickle
    total_emb = torch.cat(total_emb, dim=0).cpu()
    with open(f'{args.dataset_dir}/graph_embs.pkl', 'wb') as f:
        pickle.dump(total_emb, f)


def train_test(args, dataset_type='train'):
    set_seed(42)
    accelerator.print("Loading Dataset ...")

    valid_graphs = load_dataset(f"{args.dataset_dir}/{args.split_ratio}/{dataset_type}")
    graph_valid_dataset = TripletDataset(f"{args.dataset_dir}", valid_graphs)
    graph_valid_loader = DataLoader(graph_valid_dataset,
                                    batch_size=1,
                                    shuffle=False,
                                    collate_fn=graph_valid_dataset.collate
                                    )

    accelerator.print("Dataset Loaded!")

    model = torch.load(model_save_path)

    accelerator.print(f'device {str(accelerator.device)} is used!')  # Not the real GPU id
    model, graph_valid_loader = accelerator.prepare(model, graph_valid_loader)

    valid_loss = {'total': 0, 'cl': 0, 'mlm': 0, 'times': 0}
    model.eval()
    total_emb = []
    with torch.no_grad():
        for idx, batch in enumerate(graph_valid_loader):
            node_embs, graph_embs, loss_mlm, loss_cl = model(batch['ori'], batch['pos'], batch['neg'])
            total_loss = args.cl_weight * loss_cl + args.mlm_weight * loss_mlm

            total_emb.append(accelerator.gather(graph_embs))
            valid_loss['total'] += accelerator.gather_for_metrics(total_loss).detach().sum().item()
            valid_loss['cl'] += accelerator.gather_for_metrics(loss_cl).detach().sum().item()
            valid_loss['mlm'] += accelerator.gather_for_metrics(loss_mlm).detach().sum().item()
            valid_loss['times'] += 1

        valid_loss = average_results(valid_loss)
        print(f"[{dataset_type}] Total: {valid_loss['total']:.4f} CL: {valid_loss['cl']:.4f} MLM: {valid_loss['mlm']:.4f}")

    # save emb to pickle
    total_emb = torch.cat(total_emb, dim=0).cpu()
    with open(f'{args.dataset_dir}/{args.split_ratio}/{dataset_type}/graph_embs.pkl', 'wb') as f:
        pickle.dump(total_emb, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='../configs/Pretrain.yaml')
    parser.add_argument('--split_ratio', type=str, default='0.3-0.3-0.4')
    parser.add_argument('--dataset_dir', type=str, default='../data/processed')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--accumulation_steps', type=int, default=64)
    parser.add_argument('--cl_weight', type=float, default=1.0)
    parser.add_argument('--mlm_weight', type=float, default=0.1)
    parser.add_argument('--checkpoint_file', type=str, default='saved_0903_1857/graph_tokenizer.49.pt')
    args = parser.parse_args()

    model_save_path = f"./graph_saved/{args.split_ratio}/{args.checkpoint_file}"

    yaml = YAML(typ='rt')
    with open(args.config, 'r') as f:
        config = yaml.load(f)

    for dataset_type in ['train', 'valid', 'test']:
        if os.path.exists(f'{args.dataset_dir}/{args.split_ratio}/{dataset_type}/graph_embs.pkl'):
            print(f"Pass: {dataset_type}")
            continue
        train_test(args, dataset_type)

