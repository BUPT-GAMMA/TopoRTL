import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:1024"
import torch
from torch.utils.data import DataLoader
import argparse
from utils.utils import CircuitDataset
from models.TopoRTL import TopoRTL
import numpy as np
from utils.train import train
import random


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

    # model
    parser.add_argument('--wo_bit_width', action='store_true')
    parser.add_argument('--wo_density', action='store_true')
    parser.add_argument('--wo_max_path', action='store_true')

    opt, unknown = parser.parse_known_args()
    return opt


def set_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    set_seed(615)  # default seed
    opt = parse_opt()
    device = torch.device(f"cuda:{opt.device}" if opt.device >= 0 else "cpu")

    train_dataset = CircuitDataset(f'data/processed/{opt.split_ratio}/train/train.pkl')

    model = TopoRTL(graph_nhead=opt.nhead, graph_num_encoder_layers=opt.nlayer, graph_dropout=opt.dropout,
                      graph_embedding_size=opt.embedding_size, graph_max_len=2000,
                      graph_dim_feedforward=opt.forward_dim,
                      summary_nhead=opt.nhead, summary_num_encoder_layers=opt.nlayer, summary_dropout=opt.dropout,
                      summary_embedding_size=opt.embedding_size, summary_max_len=2000,
                      summary_dim_feedforward=opt.forward_dim,
                      nhid=opt.hidden_dim, opt=opt)

    model.to(device)
    train(model, train_dataset, device, opt.epoch, opt.lr, opt, use_wandb=False)
