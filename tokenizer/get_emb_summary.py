# coding=utf-8
import argparse
import json
import os
import sys
import random
import pickle
import numpy as np
from datetime import datetime
from ruamel.yaml import YAML
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.utils import set_seed
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.utils import TripletLoss
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)


class TextDataset(Dataset):
    def __init__(self, ori_samples, pos_samples):
        self.ori = ori_samples
        self.pos = pos_samples

        assert len(ori_samples) == len(pos_samples)
        assert len(ori_samples) >= 2

        self.indices = list(range(len(ori_samples)))

    def __len__(self):
        return len(self.ori)

    def __getitem__(self, idx):
        ori = self.ori[idx]
        pos = self.pos[idx]

        while True:
            neg_idx = random.choice(self.indices)
            if neg_idx != idx:
                break

        neg = self.ori[neg_idx]

        return {
            'ori': ori,
            'pos': pos,
            'neg': neg,
            'ori_index': idx,
            'neg_index': neg_idx
        }


def load_dataset(dataset_dir):
    with open(f"{dataset_dir}/summary_dataset.json", 'r') as f:
        summary_data = json.load(f)
    return [summary_data['ori'], summary_data['pos']]


def split_data(dataset, ratio=0.8):
    ori_data, pos_data = dataset
    assert len(ori_data) == len(pos_data)
    indices = np.random.permutation(len(ori_data))
    split_idx = int(len(indices) * ratio)
    train_indices = indices[:split_idx]
    valid_indices = indices[split_idx:]

    train_ori = [ori_data[i] for i in train_indices]
    train_pos = [pos_data[i] for i in train_indices]
    valid_ori = [ori_data[i] for i in valid_indices]
    valid_pos = [pos_data[i] for i in valid_indices]

    return (train_ori, train_pos), (valid_ori, valid_pos)


def average_results(loss_dict):
    loss_dict['total'] /= loss_dict['times']
    loss_dict['cl'] /= loss_dict['times']
    loss_dict['mlm'] /= loss_dict['times']
    return loss_dict


def train(args, config, model_save_path):
    set_seed(42)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    accelerator.print("Loading Dataset ...")

    ori_data, pos_data = load_dataset(args.sub_dataset_dir)
    summary_dataset = TextDataset(ori_data, pos_data)
    summary_loader = DataLoader(summary_dataset,
                                batch_size=64,
                                shuffle=False,
                                collate_fn=lambda batch: {
                                  'ori': [item['ori'] for item in batch],
                                  'pos': [item['pos'] for item in batch],
                                  'neg': [item['neg'] for item in batch]
                                },
                                drop_last=False
                                )

    del summary_dataset
    accelerator.print("Dataset Loaded!")

    model = torch.load(model_save_path)
    accelerator.print(f'device {str(accelerator.device)} is used!')
    model, summary_loader = accelerator.prepare(model, summary_loader)

    cl_loss = TripletLoss(margin=1.0)
    valid_loss = {'total': 0, 'cl': 0, 'mlm': 0, 'times': 0}
    total_emb = []
    model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(summary_loader):
            # masked language modeling task
            loss_mlm = model.mlm_forward(batch['ori'])

            # contrastive learning task
            ori_embeds, _, _ = model(batch['ori'])
            pos_embeds, _, _ = model(batch['pos'])
            neg_embeds, _, _ = model(batch['neg'])
            loss_cl = cl_loss(ori_embeds, pos_embeds, neg_embeds)
            total_emb.append(ori_embeds)
            # # obtain pos emb
            # total_emb.append(pos_embeds)

            # total loss
            total_loss = args.cl_weight * loss_cl + args.mlm_weight * loss_mlm

            valid_loss['total'] += total_loss.item()
            valid_loss['cl'] += loss_cl.item()
            valid_loss['mlm'] += loss_mlm.item()
            valid_loss['times'] += 1

    valid_loss = average_results(valid_loss)

    print(f"[Valid] Total: {valid_loss['total']:.4f} CL: {valid_loss['cl']:.4f} MLM: {valid_loss['mlm']:.4f}")

    total_emb = torch.cat(total_emb, dim=0).cpu()
    with open(f'{args.sub_dataset_dir}/summary_embs.pkl', 'wb') as f:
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
    parser.add_argument('--checkpoint_file', type=str, default='saved_0903_1858/text_tokenizer.49.pt')
    args = parser.parse_args()

    model_save_path = f"./text_saved/{args.split_ratio}/{args.checkpoint_file}"

    yaml = YAML(typ='rt')
    with open(args.config, 'r') as f:
        config = yaml.load(f)

    for dataset_type in ['train', 'valid', 'test']:
        args.sub_dataset_dir = f"{args.dataset_dir}/{args.split_ratio}/{dataset_type}"
        if os.path.exists(f'{args.sub_dataset_dir}/summary_embs.pkl'):
            print(f"Pass: {dataset_type}")
            continue
        train(args, config, model_save_path)
