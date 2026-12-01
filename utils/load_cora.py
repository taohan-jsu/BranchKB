# -*- coding: utf-8 -*-
import numpy as np
import torch
import random
import os
import csv
import pandas as pd
from collections import defaultdict
from torch_geometric.data import Data


def parse_cora():
    path = 'dataset/cora_orig/cora'
    idx_features_labels = np.genfromtxt("{}.content".format(path), dtype=np.dtype(str))
    data_X = idx_features_labels[:, 1:-1].astype(np.float32)
    labels = idx_features_labels[:, -1]
    class_map = {x: i for i, x in enumerate(['Case_Based', 'Genetic_Algorithms', 'Neural_Networks',
                                             'Probabilistic_Methods', 'Reinforcement_Learning',
                                             'Rule_Learning', 'Theory'])}
    data_Y = np.array([class_map[l] for l in labels])
    data_citeid = idx_features_labels[:, 0]
    idx = np.array(data_citeid, dtype=np.dtype(str))
    idx_map = {j: i for i, j in enumerate(idx)}
    edges_unordered = np.genfromtxt("{}.cites".format(path), dtype=np.dtype(str))
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten()))).reshape(edges_unordered.shape)
    data_edges = np.array(edges[~(edges == None).max(1)], dtype='int')
    data_edges = np.vstack((data_edges, np.fliplr(data_edges)))
    return data_X, data_Y, data_citeid, np.unique(data_edges, axis=0).transpose()


def get_cora_casestudy(SEED=42, train_ratio=0.8, test_ratio=0.2):
    assert abs(train_ratio + test_ratio - 1.0) < 1e-6, \
        "train_ratio + test_ratio == 1"

    data_X, data_Y, data_citeid, data_edges = parse_cora()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    data = Data(
        x=torch.tensor(data_X).float(),
        edge_index=torch.tensor(data_edges).long(),
        y=torch.tensor(data_Y).long()
    )
    data.num_nodes = len(data_Y)

    node_id = np.arange(data.num_nodes)
    np.random.shuffle(node_id)

    n_train = int(round(data.num_nodes * train_ratio))
    n_train = min(max(n_train, 0), data.num_nodes)

    data.train_id = np.sort(node_id[:n_train])
    data.val_id   = np.array([], dtype=int)
    data.test_id  = np.sort(node_id[n_train:])

    data.train_mask = torch.tensor([x in data.train_id for x in range(data.num_nodes)])
    data.val_mask   = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.test_mask  = torch.tensor([x in data.test_id  for x in range(data.num_nodes)])

    return data, data_citeid


def build_cora_text_with_references_by_mask(seed=42, train_ratio=0.8, test_ratio=0.2, max_ref_len=500, max_refs=3):
    data, data_citeid = get_cora_casestudy(seed, train_ratio, test_ratio,)

    class_map = ['Case_Based', 'Genetic_Algorithms', 'Neural_Networks',
                 'Probabilistic_Methods', 'Reinforcement_Learning',
                 'Rule_Learning', 'Theory']

    path_extr = 'dataset/cora_orig/mccallum/cora/extractions/'
    papers_file = 'dataset/cora_orig/mccallum/cora/papers'

    pid_filename = {}
    with open(papers_file) as f:
        for line in f:
            pid = line.split('\t')[0]
            fn = line.split('\t')[1]
            pid_filename[pid] = fn.replace(":", "_")

    pid_text = {}
    for pid in data_citeid:
        fn = pid_filename.get(pid, None)
        if fn is None or not os.path.exists(os.path.join(path_extr, fn)):
            pid_text[pid] = {"title": "", "abstract": ""}
            continue
        file_path = os.path.join(path_extr, fn)
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()
        ti, ab = "", ""
        for line in lines:
            if line.startswith("Title:"):
                ti = line.replace("Title:", "").strip()
            elif line.startswith("Abstract:"):
                ab = line.replace("Abstract:", "").strip()
        pid_text[pid] = {"title": ti, "abstract": ab}

    path_cora = 'dataset/cora_orig/cora'
    edges_unordered = np.genfromtxt(f"{path_cora}.cites", dtype=str)
    idx_map = {pid: i for i, pid in enumerate(data_citeid)}
    cite_dict = defaultdict(list)
    for src, dst in edges_unordered:
        if src in idx_map and dst in idx_map:
            cite_dict[src].append(dst)

    all_data = []
    for i, pid in enumerate(data_citeid):
        ti = pid_text.get(pid, {}).get("title", "").replace("\n", " ").replace("\r", " ").strip()
        ab = pid_text.get(pid, {}).get("abstract", "").replace("\n", " ").replace("\r", " ").strip()
        if ti and ab:
            raw_texts = f"{ti}: {ab}"
        else:
            raw_texts = ti or ab

        safe_ref_ids = list(cite_dict.get(pid, []))
        safe_ref_ids = [r for r in safe_ref_ids if r != pid]

        ref_text = []
        for rid in safe_ref_ids[:max_refs]:

            ref_title = pid_text.get(rid, {}).get("title", "").replace("\n", " ").strip()
            ref_abstract = pid_text.get(rid, {}).get("abstract", "").replace("\n", " ").strip()

            if not(ref_title or ref_abstract):
                continue

            ref_str = f"{ref_title}: {ref_abstract}"

            if max_ref_len is not None and len(ref_str) > max_ref_len:
                ref_str = ref_str[:max_ref_len] + "..."

            ref_text.append(ref_str)

        all_data.append({
            "raw_texts": raw_texts,
            "references": ref_text,
            "label": class_map[int(data.y[i])]
        })

    train_data = [all_data[i] for i in range(len(data_citeid)) if data.train_mask[i]]
    test_data  = [all_data[i] for i in range(len(data_citeid)) if data.test_mask[i]]

    return train_data, test_data



def save_to_csv(data_list, path, ref_sep=" ||| "):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    rows = []
    for item in data_list:
        refs = item.get("references", [])
        if isinstance(refs, (list, tuple)):
            refs_str = ref_sep.join(str(r) for r in refs)
        else:
            refs_str = "" if refs is None else str(refs)

        rows.append({
            "raw_texts": item.get("raw_texts", ""),
            "references": refs_str,
            "label": item.get("label", ""),
        })

    df = pd.DataFrame(rows, columns=["raw_texts", "references", "label"])
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)



if __name__ == "__main__":
    TRAIN_RATIO = 0.8
    TEST_RATIO  = 0.2
    SEED = 42

    train_set, test_set = build_cora_text_with_references_by_mask(
        seed=SEED, train_ratio=TRAIN_RATIO, test_ratio=TEST_RATIO
    )

    save_to_csv(train_set, "dataset/cora/train.csv")
    save_to_csv(test_set,  "dataset/cora/test.csv")

