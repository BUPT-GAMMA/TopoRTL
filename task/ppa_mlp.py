# coding=utf-8
import os
import sys
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import random
import pandas as pd
from datetime import datetime
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from utils.eval import regression_metrics2
import argparse
import json
import pickle


class PPADataset(Dataset):
    def __init__(self, design_dict_list):

        self.design_name_list = list(design_dict_list.keys())
        self.design_data_list = [design_dict_list[design_name] for design_name in self.design_name_list]

    def __len__(self):
        return len(self.design_name_list)

    def __getitem__(self, idx):
        design_data = self.design_data_list[idx]

        wns = torch.tensor([design_data["wns"]], dtype=torch.float)
        tns = torch.tensor([design_data["tns"]], dtype=torch.float)
        area = torch.tensor([design_data["area"]], dtype=torch.float)
        power = torch.tensor([design_data["power"]], dtype=torch.float)
        slack = torch.from_numpy(design_data["slack"]).float()

        global_emb = torch.from_numpy(design_data["global_emb"]).float().squeeze()
        local_emb = torch.from_numpy(design_data["local_emb"]).float()

        return global_emb, local_emb, wns, tns, area, power, slack


class RegressionModel(nn.Module):
    def __init__(self, design_dim, hidden_dim=512):
        super(RegressionModel, self).__init__()
        self.mlp = nn.Sequential(nn.Linear(design_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, 1)
                                 )
        self.loss_func = nn.MSELoss()

    def forward(self, design_input, labels):
        output = self.mlp(design_input)
        loss = self.loss_func(output, labels)
        return loss, output


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split_ratio', type=str, default='0.3-0.3-0.4')
    parser.add_argument('--embed_save_dir', default='../embed/0904_1906', type=str)
    parser.add_argument('--epoch', default=50, type=int)

    parser.add_argument('--finetune_epochs', type=int, default=100)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', default=3, type=int)

    parser.add_argument('--norm_func', type=str, default='log1p', choices=['', 'log1p'])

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


def set_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log_norm(x):
    """
    - x > 0: log(1+x)
    - x < 0: -log(1-x)
    - x = 0: 0
    """
    if isinstance(x, np.ndarray):
        res = np.zeros_like(x, dtype=float)
        pos_mask = x > 0
        neg_mask = x < 0
        res[pos_mask] = np.log1p(x[pos_mask])
        res[neg_mask] = -np.log1p(-x[neg_mask])
        return res
    elif isinstance(x, (float, int)):
        if x > 0:
            return np.log1p(x)
        elif x < 0:
            return -np.log1p(-x)
        else:
            return 0.0
    else:
        raise TypeError(f"Unsupported type {type(x)} for log_norm")


def collect_embedding_labels(opt, num_epoch, design_list):
    all_designs = {}
    for design_name in design_list:
        with open(f"{opt.embed_save_dir}/{num_epoch}/{design_name}.pkl", 'rb') as f:
            data = pickle.load(f)
        # data: global_emb: array [1, dim] local_emb: array [num_nodes, dim]
        # wns/tns/power/area: float slack: array [num_nodes]

        if opt.norm_func == 'log1p':
            data["slack"] = log_norm(data["slack"])
            data["wns"] = log_norm(data["wns"])
            data["tns"] = log_norm(data["tns"])
            data["power"] = log_norm(data["power"])
            data["area"] = log_norm(data["area"])

        all_designs[design_name] = data

    return all_designs


def ppa_collate_fn(batch):
    global_embs = torch.stack([item[0] for item in batch])
    local_embs = [item[1] for item in batch]
    wns_list = torch.stack([item[2] for item in batch])
    tns_list = torch.stack([item[3] for item in batch])
    area_list = torch.stack([item[4] for item in batch])
    power_list = torch.stack([item[5] for item in batch])
    slacks = [item[6] for item in batch]
    return global_embs, local_embs, wns_list, tns_list, area_list, power_list, slacks


def finetune_and_validate_regression(train_dataset, valid_dataset, epoch_save_dir, opt, task):
    device = torch.device(f"cuda:{opt.device}" if opt.device >= 0 and torch.cuda.is_available() else "cpu")

    g_sample, l_sample, _, _, _, _, _ = train_dataset[0]
    if task == 'slack':
        design_dim = l_sample.shape[1]
    elif task in ['wns', 'tns']:
        design_dim = l_sample.shape[1] * 2
    else:
        design_dim = g_sample.shape[0]

    model = RegressionModel(design_dim=design_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)

    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True, collate_fn=ppa_collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=opt.batch_size, shuffle=False, collate_fn=ppa_collate_fn)

    best_metrics = None
    best_score = -float('inf')
    history_metrics = []

    for e in range(opt.finetune_epochs):
        model.train()
        for batch in train_loader:
            global_embs, local_embs, wns, tns, area, power, slacks = batch

            if task == 'slack':
                design_input = torch.cat(local_embs, dim=0).to(device)
                labels = torch.cat(slacks, dim=0).to(device).unsqueeze(1)
            elif task in ['wns', 'tns']:
                processed_embs = []
                for emb in local_embs:
                    mean_vec = torch.mean(emb, dim=0)
                    max_vec = torch.max(emb, dim=0).values
                    processed_embs.append(torch.cat([mean_vec, max_vec], dim=0))
                design_input = torch.stack(processed_embs, dim=0).to(device)
                task_map = {'wns': wns, 'tns': tns}
                labels = task_map[task].to(device)
            else:
                design_input = global_embs.to(device)
                task_map = {'area': area, 'power': power}
                labels = task_map[task].to(device)

            optimizer.zero_grad()
            loss, _ = model(design_input, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in valid_loader:
                global_embs, local_embs, wns, tns, area, power, slacks = batch

                if task == 'slack':
                    design_input = torch.cat(local_embs, dim=0).to(device)
                    labels = torch.cat(slacks, dim=0).to(device).unsqueeze(1)
                elif task in ['wns', 'tns']:
                    processed_embs = []
                    for emb in local_embs:
                        mean_vec = torch.mean(emb, dim=0)
                        max_vec = torch.max(emb, dim=0).values
                        processed_embs.append(torch.cat([mean_vec, max_vec], dim=0))
                    design_input = torch.stack(processed_embs, dim=0).to(device)
                    task_map = {'wns': wns, 'tns': tns}
                    labels = task_map[task].to(device)
                else:
                    design_input = global_embs.to(device)
                    task_map = {'area': area, 'power': power}
                    labels = task_map[task].to(device)

                _, preds = model(design_input, labels)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        preds_np = np.concatenate(all_preds, axis=0).squeeze()
        labels_np = np.concatenate(all_labels, axis=0).squeeze()
        r, mape_val, rrse_val, mape2, mae, r2 = regression_metrics2(preds_np, labels_np)
        custom_score = abs(r) + 1 - (mape2 / 100.0)
        val_metrics = {"r": r, "mape": mape_val, "rrse": rrse_val, "mape_v2": mape2, "mae": mae, "r2": r2,
                       "custom_score": custom_score}

        for mkey in val_metrics.keys():
            if isinstance(val_metrics[mkey], np.number):
                val_metrics[mkey] = val_metrics[mkey].astype(float)

        record = {"finetune_epoch": e + 1, **val_metrics}
        history_metrics.append(record)

        if val_metrics["custom_score"] > best_score:
            best_score = val_metrics["custom_score"]
            best_metrics = val_metrics
            model_path = os.path.join(epoch_save_dir, "regression_model_state.pth")
            torch.save({"model_state": model.state_dict(), "design_dim": design_dim}, model_path)
    # print(history_metrics)
    metrics_path = os.path.join(epoch_save_dir, "val_metrics_history.json")
    with open(metrics_path, "w") as f:
        json.dump(history_metrics, f, indent=2)

    return best_metrics


def evaluate_regression_on_best_epoch(opt, save_dir, results_df, task):
    task_df = results_df[results_df['task'] == task]

    best_row = task_df.loc[task_df['custom_score'].idxmax()]
    best_epoch = int(best_row['epoch'])
    print(f"\nBest pre-train epoch for task '{task}': {best_epoch} (score={best_row['custom_score']:.4f})")

    model_ckpt_path = os.path.join(save_dir, f"model_save/{task}/epoch_{best_epoch}", "regression_model_state.pth")
    if not os.path.exists(model_ckpt_path):
        raise FileNotFoundError

    ckpt = torch.load(model_ckpt_path, map_location="cpu")
    device = torch.device(f"cuda:{opt.device}" if opt.device >= 0 and torch.cuda.is_available() else "cpu")
    model = RegressionModel(design_dim=ckpt["design_dim"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_design_list = collect_filenames(f"{sys.path[0]}/data/split/{opt.split_ratio}/test.json")
    test_features_labels = collect_embedding_labels(opt, best_epoch, test_design_list)
    test_dataset = PPADataset(test_features_labels)
    test_loader = DataLoader(test_dataset, batch_size=opt.batch_size, shuffle=False, collate_fn=ppa_collate_fn)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            global_embs, local_embs, wns, tns, area, power, slacks = batch

            if task == 'slack':
                design_input = torch.cat(local_embs, dim=0).to(device)
                labels = torch.cat(slacks, dim=0).to(device).unsqueeze(1)
            elif task in ['wns', 'tns']:
                processed_embs = []
                for emb in local_embs:
                    mean_vec = torch.mean(emb, dim=0)
                    max_vec = torch.max(emb, dim=0).values
                    processed_embs.append(torch.cat([mean_vec, max_vec], dim=0))
                design_input = torch.stack(processed_embs, dim=0).to(device)
                task_map = {'wns': wns, 'tns': tns}
                labels = task_map[task].to(device)
            else:
                design_input = global_embs.to(device)
                task_map = {'area': area, 'power': power}
                labels = task_map[task].to(device)

            _, preds = model(design_input, labels)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    preds_np = np.concatenate(all_preds, axis=0).squeeze()
    labels_np = np.concatenate(all_labels, axis=0).squeeze()
    r, mape_val, rrse_val, mape2, mae, r2 = regression_metrics2(preds_np, labels_np)
    test_metrics = {"r": r, "mape": mape_val, "rrse": rrse_val,
                    "mape_v2": mape2, "mae": mae, "r2": r2}

    for mkey in test_metrics.keys():
        if isinstance(test_metrics[mkey], np.number):
            test_metrics[mkey] = test_metrics[mkey].astype(float)

    log_file_path = os.path.join(save_dir, f"test_results_{task}.log")
    with open(log_file_path, 'w') as f:
        f.write(f"Test Results Summary for Task: {task}\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Split Ratio: {opt.split_ratio}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Best Pre-train Epoch: {best_epoch}\n")
        f.write(f"  R (Pearson)      : {test_metrics.get('r', float('nan')):.4f}\n")
        f.write(f"  R^2              : {test_metrics.get('r2', float('nan')):.4f}\n")
        f.write(f"  MAE              : {test_metrics.get('mae', float('nan')):.4f}\n")
        f.write(f"  MAPE (incl. 0)   : {test_metrics.get('mape', float('nan')):.4f}\n")
        f.write(f"  MAPE (no 0)      : {test_metrics.get('mape_v2', float('nan')):.4f}\n")
        f.write(f"  RRSE             : {test_metrics.get('rrse', float('nan')):.4f}\n")
        f.write("-" * 60 + "\n")

    print(f"Final test for task '{task}' complete. Results written to {log_file_path}")


if __name__ == '__main__':
    set_seed(615)
    opt = parse_opt()
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_dir = f"./save/ppa_mlp/{opt.split_ratio}/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    save_opt_settings(opt, save_dir)

    tasks = ['slack', 'wns', 'tns', 'power', 'area']
    all_results = []
    for epoch in range(1, opt.epoch + 1):
        pretrain_design_list = collect_filenames(f"{sys.path[0]}/data/split/{opt.split_ratio}/train.json")
        pretrain_features_labels = collect_embedding_labels(opt, epoch, pretrain_design_list)

        valid_design_list = collect_filenames(f"{sys.path[0]}/data/split/{opt.split_ratio}/valid.json")
        valid_features_labels = collect_embedding_labels(opt, epoch, valid_design_list)

        train_dataset = PPADataset(pretrain_features_labels)
        valid_dataset = PPADataset(valid_features_labels)

        for task in tasks:
            epoch_save_dir = os.path.join(save_dir, "model_save", task, f"epoch_{epoch}")
            os.makedirs(epoch_save_dir, exist_ok=True)

            val_metrics = finetune_and_validate_regression(train_dataset, valid_dataset, epoch_save_dir, opt, task)

            result_record = {'epoch': epoch, 'task': task, **val_metrics}
            all_results.append(result_record)
            print(f"[Epoch: {epoch} Task: {task}] Best Val Score: {val_metrics['custom_score']:.4f} (R: {val_metrics['r']:.4f}, MAPE_v2: {val_metrics['mape_v2']:.2f})")

    results_df = pd.DataFrame(all_results)
    cols = ['epoch', 'task', 'custom_score', 'r', 'r2', 'mae', 'mape', 'mape_v2', 'rrse']
    results_df = results_df.reindex(columns=cols).fillna(0.0)

    final_csv_path = os.path.join(save_dir, "summary_results.csv")
    results_df.to_csv(final_csv_path, index=False)
    print(f"\nFull results table saved to {final_csv_path}")
    print(results_df.to_string())

    # For each task, find the best epoch and evaluate on the test set
    for task in tasks:
        evaluate_regression_on_best_epoch(opt, save_dir, results_df, task)
