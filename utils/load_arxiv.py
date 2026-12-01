# -*- coding: utf-8 -*-
import numpy as np
import torch
import random
import os
import csv
import pandas as pd
from collections import defaultdict


data = torch.load("dataset/arxiv_2023/graph.pt", weights_only=False)
paper_info = pd.read_csv("dataset/arxiv_2023/paper_info.csv", encoding="utf-8")

node_info = {}
for _, row in paper_info.iterrows():
    node_id = int(row['node_id'])
    node_info[node_id] = {
        'title': str(row['title']).replace("\n", " ").replace("\r", " ").strip(),
        'abstract': str(row['abstract']).replace("\n", " ").replace("\r", " ").strip(),
        'label': str(row['category']).strip()
    }


# =========================
# 2. 工具函数
# =========================
def safe_text(x):
    if x is None:
        return ""
    return str(x).replace("\n", " ").replace("\r", " ").strip()


def build_reference_map(edge_index, num_nodes, direction="src_to_dst"):
    ref_map = defaultdict(list)
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()

    if direction == "src_to_dst":
        for s, d in zip(src, dst):
            ref_map[s].append(d)
    elif direction == "dst_to_src":
        for s, d in zip(src, dst):
            ref_map[d].append(s)
    else:
        raise ValueError("direction must be 'src_to_dst' or 'dst_to_src'")

    for i in range(num_nodes):
        if i not in ref_map:
            ref_map[i] = []
    return ref_map


def get_arxiv_casestudy(data, num_nodes, seed=42, train_ratio=0.8, test_ratio=0.2):
    assert abs(train_ratio + test_ratio - 1.0) < 1e-6, \
        "train_ratio + test_ratio == 1"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    node_id = np.arange(num_nodes)
    np.random.shuffle(node_id)

    n_train = int(round(num_nodes * train_ratio))
    n_train = min(max(n_train, 0), num_nodes)

    train_id = np.sort(node_id[:n_train])
    test_id  = np.sort(node_id[n_train:])

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_id] = True
    test_mask[test_id]   = True

    data.train_mask = train_mask
    data.val_mask   = val_mask
    data.test_mask  = test_mask
    if hasattr(data, "train_masks"):
        data.train_masks = [train_mask]
    if hasattr(data, "val_masks"):
        data.val_masks = [val_mask]
    if hasattr(data, "test_masks"):
        data.test_masks = [test_mask]

    return train_mask, test_mask


def build_arxiv_text_with_references_by_mask(
    data, node_info,
    seed=42, train_ratio=0.8, test_ratio=0.2,
    max_ref_len=500, max_refs=3,
    ref_direction="src_to_dst",
):

    num_nodes = int(data.num_nodes) if hasattr(data, "num_nodes") else len(node_info)

    train_mask, test_mask = get_arxiv_casestudy(
        data, num_nodes, seed=seed, train_ratio=train_ratio, test_ratio=test_ratio
    )

    ref_map = build_reference_map(data.edge_index, num_nodes, direction=ref_direction)

    all_data = []
    for i in range(num_nodes):
        info = node_info.get(i, {})
        title    = safe_text(info.get('title', ''))
        abstract = safe_text(info.get('abstract', ''))
        if title and abstract:
            raw_texts = f"{title}: {abstract}"
        else:
            raw_texts = title or abstract
        label    = info.get('label', '')

        ref_ids = [rid for rid in ref_map.get(i, []) if rid != i]

        ref_texts = []
        for rid in ref_ids[:max_refs]:
            rinfo = node_info.get(rid, {})
            rtitle    = safe_text(rinfo.get('title', ''))
            rabstract = safe_text(rinfo.get('abstract', ''))
            if not (rtitle or rabstract):
                continue
            ref_str = f"{rtitle}: {rabstract}"
            if max_ref_len is not None and len(ref_str) > max_ref_len:
                ref_str = ref_str[:max_ref_len] + "..."
            ref_texts.append(ref_str)

        all_data.append({
            "raw_texts": raw_texts,
            "references": ref_texts,
            "label": label,
        })

    train_data = [all_data[i] for i in range(num_nodes) if train_mask[i]]
    test_data  = [all_data[i] for i in range(num_nodes) if test_mask[i]]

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
    SEED        = 42
    MAX_REF_LEN = 500
    MAX_REFS    = 3
    REF_DIRECTION = "src_to_dst"

    train_set, test_set = build_arxiv_text_with_references_by_mask(
        data, node_info,
        seed=SEED, train_ratio=TRAIN_RATIO, test_ratio=TEST_RATIO,
        max_ref_len=MAX_REF_LEN, max_refs=MAX_REFS,
        ref_direction=REF_DIRECTION,
    )


    save_to_csv(train_set, "dataset/arxiv_2023/train.csv")
    save_to_csv(test_set,  "dataset/arxiv_2023/test.csv")