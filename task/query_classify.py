# coding=utf-8
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import random
import numpy as np
import pandas as pd
from datetime import datetime
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import argparse
import json
import pickle


class QueryDataset(Dataset):
    def __init__(self, design_path, query_path, design_list, num_neg=5):
        self.design_path = design_path
        self.query_path = query_path
        self.design_list = sorted(design_list)
        self.num_neg = num_neg

        self.design_embs = self.get_design_emb()
        self.query_embs = self.get_query_emb()
        self.samples = self.build_samples()

    def get_design_emb(self):
        total_emb = []
        for design in self.design_list:
            design_path = f"{self.design_path}/{design}.pkl"
            with open(design_path, 'rb') as f:
                feat = pickle.load(f)
            agg_feat = feat['global_emb'].reshape(-1)  # numpy
            total_emb.append(agg_feat)
        return total_emb

    def get_query_emb(self):
        total_emb = []
        for design in self.design_list:
            query_path = f"{self.query_path}/{design}.pkl"
            with open(query_path, 'rb') as f:
                feat = pickle.load(f)
            total_emb.append(feat.detach().reshape(-1).numpy())
        return total_emb

    def build_samples(self):
        samples = []
        n = len(self.design_list)

        for idx in range(n):
            query_vec = self.query_embs[idx]
            pos_design_vec = self.design_embs[idx]
            samples.append({"query": query_vec, "design": pos_design_vec, "label": 1})

            neg_indices = list(range(n))
            neg_indices.remove(idx)
            neg_selected = random.sample(neg_indices, self.num_neg)
            for neg_idx in neg_selected:
                samples.append({"query": query_vec, "design": self.design_embs[neg_idx], "label": 0})

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        query = torch.tensor(sample["query"], dtype=torch.float)
        design = torch.tensor(sample["design"], dtype=torch.float)
        label = torch.tensor(sample["label"], dtype=torch.long)
        return query, design, label


class ClassifyModel(nn.Module):
    def __init__(self, design_dim, query_dim, hidden_dim=512):
        super(ClassifyModel, self).__init__()
        self.mlp = nn.Sequential(nn.Linear(design_dim + query_dim, hidden_dim), nn.Tanh(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                                 nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.loss_func = nn.BCELoss()

    def forward(self, query_input, design_input, labels):
        logits = self.mlp(torch.cat((query_input, design_input), dim=1))
        loss = self.loss_func(logits, labels.float())
        predictions = (logits > 0.5).int()
        return loss, predictions, logits


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split_ratio', type=str, default='0.3-0.3-0.4')
    parser.add_argument('--embed_save_dir', default='../embed/0805_1216', type=str)
    parser.add_argument('--epoch', default=50, type=int)

    parser.add_argument('--finetune_epochs', type=int, default=100)
    parser.add_argument('--batch_size', default=8, type=int, help="Total number of epochs to process.")
    parser.add_argument('--num_neg', default=5, type=int)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', default=3, type=int)

    parser.add_argument('--query_path', type=str, default='../data/query')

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


def simple_accuracy(preds, labels):
    return (preds == labels).mean()


def acc_and_f1(preds, labels, logits):
    acc = simple_accuracy(preds, labels)
    f1 = f1_score(y_true=labels, y_pred=preds)
    prec = precision_score(y_true=labels, y_pred=preds, zero_division=0)
    reca = recall_score(y_true=labels, y_pred=preds)
    if len(np.unique(labels)) < 2:
        auc = 0.0
    else:
        auc = roc_auc_score(y_true=labels, y_score=logits)
    return {
        "acc": acc,
        "precision": prec,
        "recall": reca,
        "f1": f1,
        "auc": auc,
        "acc_and_f1": (acc + f1) / 2,
    }


def finetune_and_validate(train_dataset, valid_dataset, epoch_save_dir, opt):
    device = torch.device(f"cuda:{opt.device}" if opt.device >= 0 else "cpu")

    # infer dims from dataset (take first sample)
    q_sample, d_sample, l_sample = train_dataset[0]
    design_dim = d_sample.shape[0]
    query_dim = q_sample.shape[0]

    model = ClassifyModel(design_dim=design_dim, query_dim=query_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)

    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=opt.batch_size, shuffle=False)

    best_metrics = None
    best_score = -1.0
    history_metrics = []

    for e in range(opt.finetune_epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            q_batch, d_batch, labels = batch
            q_batch = q_batch.to(device)
            d_batch = d_batch.to(device)
            labels = labels.to(device).unsqueeze(1).float()

            optimizer.zero_grad()
            loss, _, _ = model(q_batch, d_batch, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * q_batch.size(0)

        model.eval()
        all_preds, all_labels, all_logits = [], [], []
        with torch.no_grad():
            for batch in valid_loader:
                q_batch, d_batch, labels = batch
                q_batch = q_batch.to(device)
                d_batch = d_batch.to(device)
                labels = labels.to(device).unsqueeze(1).float()
                _, preds, logits = model(q_batch, d_batch, labels)
                preds = preds.cpu().numpy().reshape(-1)
                logits = logits.cpu().numpy().reshape(-1)
                labs = labels.cpu().numpy().reshape(-1).astype(int)
                all_preds.append(preds)
                all_labels.append(labs)
                all_logits.append(logits)

        if len(all_preds) == 0:
            val_metrics = {"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "auc": 0.0, "acc_and_f1": 0.0}
        else:
            preds_np = np.concatenate(all_preds, axis=0)
            labels_np = np.concatenate(all_labels, axis=0)
            logits_np = np.concatenate(all_logits, axis=0)
            val_metrics = acc_and_f1(preds_np, labels_np, logits_np)

        record = {"epoch": e+1}
        record.update(val_metrics)
        history_metrics.append(record)

        if val_metrics["auc"] > best_score and val_metrics["f1"] > 0:
            best_score = val_metrics["auc"]
            best_metrics = val_metrics

            model_path = os.path.join(epoch_save_dir, "classify_model_state.pth")
            torch.save({
                "model_state": model.state_dict(),
                "design_dim": design_dim,
                "query_dim": query_dim
            }, model_path)

    metrics_path = os.path.join(epoch_save_dir, "val_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(history_metrics, f, indent=2)

    return best_metrics if best_metrics is not None else {
        "acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "acc_and_f1": 0.0, "auc": 0.0
    }


def evaluate_on_best_epoch(opt, save_dir, results_df):
    if results_df.empty:
        print("No epoch results found, skipping final test.")
        return

    best_row = results_df.loc[results_df['auc'].idxmax()]
    best_epoch = int(best_row['epoch'])
    print(f"\nBest epoch selected: {best_epoch} (auc={best_row['auc']:.4f})")

    best_epoch_dir = os.path.join(save_dir, f"model_save/epoch_{best_epoch}")
    model_ckpt_path = os.path.join(best_epoch_dir, "classify_model_state.pth")
    if not os.path.exists(model_ckpt_path):
        print(f"Warning: model checkpoint not found at {model_ckpt_path}. Cannot run final test.")
        return

    ckpt = torch.load(model_ckpt_path, map_location="cpu")
    design_dim = ckpt["design_dim"]
    query_dim = ckpt["query_dim"]

    device = torch.device(f"cuda:{opt.device}" if opt.device >= 0 else "cpu")
    model = ClassifyModel(design_dim=design_dim, query_dim=query_dim).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    final_test_list = collect_filenames(f"{sys.path[0]}/data/split/{opt.split_ratio}/test.json")
    embed_path = f"{opt.embed_save_dir}/{best_epoch}"

    test_dataset = QueryDataset(design_path=embed_path,
                                query_path=opt.query_path,
                                design_list=final_test_list,
                                num_neg=opt.num_neg)
    test_loader = DataLoader(test_dataset, batch_size=opt.batch_size, shuffle=False)

    all_preds = []
    all_labels = []
    all_logits = []
    with torch.no_grad():
        for batch in test_loader:
            q_batch, d_batch, labels = batch
            q_batch = q_batch.to(device)
            d_batch = d_batch.to(device)
            labels = labels.to(device).unsqueeze(1).float()
            _, preds, logits = model(q_batch, d_batch, labels)
            preds = preds.cpu().numpy().reshape(-1)
            logits = logits.cpu().numpy().reshape(-1)
            labs = labels.cpu().numpy().reshape(-1).astype(int)
            all_preds.append(preds)
            all_labels.append(labs)
            all_logits.append(logits)

    if len(all_preds) == 0:
        print("No test samples found.")
        return
    preds_np = np.concatenate(all_preds, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    test_metrics = acc_and_f1(preds_np, labels_np, logits_np)

    log_file_path = os.path.join(save_dir, "test_results_summary.log")
    with open(log_file_path, 'w') as f:
        f.write("Test Results Summary\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Split Ratio: {opt.split_ratio}\n")
        f.write("============================================================\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"  ACC        : {test_metrics['acc']:.4f}\n")
        f.write(f"  Precision  : {test_metrics['precision']:.4f}\n")
        f.write(f"  Recall     : {test_metrics['recall']:.4f}\n")
        f.write(f"  F1         : {test_metrics['f1']:.4f}\n")
        f.write(f"  AUC         : {test_metrics['auc']:.4f}\n")
        f.write(f"  ACC+F1 /2  : {test_metrics['acc_and_f1']:.4f}\n")
        f.write("------------------------------------------------------------\n")

    print("Final test evaluation complete. Results written to", log_file_path)


if __name__ == '__main__':
    set_seed(615)
    opt = parse_opt()
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_dir = f"./save/query/{opt.split_ratio}/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    save_opt_settings(opt, save_dir)

    all_results = []
    for epoch in range(1, opt.epoch + 1):
        print(f"Processing: Epoch: {epoch} ...")
        pretrain_design_list = collect_filenames(f"{sys.path[0]}/data/split/{opt.split_ratio}/train.json")
        valid_design_list = collect_filenames(f"{sys.path[0]}/data/split/{opt.split_ratio}/valid.json")

        epoch_embed_dir = f"{opt.embed_save_dir}/{epoch}"
        epoch_save_dir = f"{save_dir}/model_save/epoch_{epoch}"
        os.makedirs(epoch_save_dir, exist_ok=True)

        train_dataset = QueryDataset(design_path=epoch_embed_dir, query_path=opt.query_path,
                                     design_list=pretrain_design_list, num_neg=opt.num_neg)
        valid_dataset = QueryDataset(design_path=epoch_embed_dir, query_path=opt.query_path,
                                     design_list=valid_design_list, num_neg=opt.num_neg)

        if len(train_dataset) == 0:
            print(f" Warning: train dataset empty for epoch {epoch} (embed dir: {epoch_embed_dir}). Skipping.")
            continue

        val_metrics = finetune_and_validate(train_dataset, valid_dataset, epoch_save_dir, opt)
        val_metrics.update({'epoch': epoch, 'task': 'classification'})
        all_results.append(val_metrics)
        print(f"[Epoch: {epoch}] ACC: {val_metrics['acc']:.4f} F1: {val_metrics['f1']:.4f} AUC: {val_metrics['auc']:.4f}")

    results_df = pd.DataFrame(all_results)
    cols = ['epoch', 'task', 'acc', 'precision', 'recall', 'f1', 'auc', 'acc_and_f1']
    for c in cols:
        if c not in results_df.columns:
            results_df[c] = 0.0
    results_df = results_df[cols]
    final_csv_path = os.path.join(save_dir, "summary_results.csv")
    results_df.to_csv(final_csv_path, index=False)
    print(f"\nFull results table saved to {final_csv_path}")
    print(results_df.to_string())

    evaluate_on_best_epoch(opt, save_dir, results_df)
