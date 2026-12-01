# -*- coding: utf-8 -*-
import os
import json
import csv
import random
import pandas as pd
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
from openai import OpenAI

# =========================
# 配置
# =========================
CSV_PATH = "dataset/citeseer/train.csv"
TEST_FILE = "dataset/citeseer/test.csv"
FEW_SHOT = 5                # 每类聚类簇数
KNN_K = 5                    # 用于 LLM 的 KNN 示例数
TOP_CANDIDATES = 10          # 初筛候选类别数
MAX_PAPERS_PER_CLUSTER = 200
MODEL_NAME = "allenai/specter2_base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_FILE = "dataset/citeseer/descriptions_cache.json"

# API
client = OpenAI(
    api_key="",
    base_url=""
)

# =========================
# 数据读取
# =========================
df = pd.read_csv(CSV_PATH)
assert 'label' in df.columns

test_data = pd.read_csv(TEST_FILE)
if 'references' not in test_data.columns:
    test_data['references'] = ""

# =========================
# 模型初始化
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
model.to(DEVICE)
model.eval()

def encode_texts(texts, batch_size=8):
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            outputs = model(**enc)
            cls_emb = outputs.last_hidden_state[:, 0, :]
            embeddings.append(cls_emb.cpu().numpy())
    return np.vstack(embeddings)

def kmedoids_numpy(X, n_clusters, max_iter=100, random_state=42):
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]
    medoid_indices = rng.choice(n_samples, size=n_clusters, replace=False)
    medoids = X[medoid_indices]
    for _ in range(max_iter):
        D = pairwise_distances(X, medoids, metric='euclidean')
        labels = np.argmin(D, axis=1)
        changed = False
        for i in range(n_clusters):
            cluster_idx = np.where(labels == i)[0]
            if len(cluster_idx) == 0:
                continue
            cluster_distances = pairwise_distances(X[cluster_idx], X[cluster_idx], metric='euclidean')
            new_medoid_idx = cluster_idx[np.argmin(cluster_distances.sum(axis=1))]
            if medoid_indices[i] != new_medoid_idx:
                medoid_indices[i] = new_medoid_idx
                medoids[i] = X[new_medoid_idx]
                changed = True
        if not changed:
            break
    return medoid_indices, labels

def generate_cluster_description(cluster_texts, max_papers=200):
    random.seed(42)
    if len(cluster_texts) > max_papers:
        cluster_texts = random.sample(cluster_texts, max_papers)
        print(f"Sampled {max_papers} papers from cluster.")
    prompt = [
        {"role": "system",
         "content": "You are an AI assistant designed to generate descriptions for labels. "
                    "You will receive some documents' title and abstract. "
                    "Your task is to summarize the provided titles and abstracts into one concise sentence that captures: "
                    "1. The main research objects, "
                    "2. The common tasks or problems addressed, "
                    "3. The main research methods or techniques."},
        {"role": "user",
         "content": f"The documents' title and abstract: {cluster_texts}\n"}
    ]
    response = client.chat.completions.create(
        model="Pro/deepseek-ai/DeepSeek-V3.2",
        messages=prompt,
        temperature=0,
        max_tokens=300,
        stream=False,
        extra_body={"enable_thinking": False}
    )
    usage = response.usage
    if hasattr(usage, 'prompt_cache_hit_tokens'):
        print(f"缓存命中: {usage.prompt_cache_hit_tokens} tokens")
    if hasattr(usage, 'prompt_cache_miss_tokens'):
        print(f"缓存未命中: {usage.prompt_cache_miss_tokens} tokens")
    return response.choices[0].message.content

# =========================
# 训练集 embedding
# =========================
train_texts = df['raw_texts'].tolist()
train_embeddings = encode_texts(train_texts)

# =========================
# 聚类 + 簇描述
# =========================
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cluster_descriptions = json.load(f)
    print("Loaded cluster descriptions from cache.")
    need_llm = False
else:
    cluster_descriptions = {}
    need_llm = True
    print("No cache found. Will generate descriptions.")

labels_list = df['label'].unique()
medoid_indices_all = []

for label in labels_list:
    class_mask = df['label'] == label
    class_indices = np.where(class_mask)[0]
    class_embeddings = train_embeddings[class_indices]
    n_clusters = min(FEW_SHOT, len(class_indices))
    if n_clusters == 0:
        continue

    if n_clusters == len(class_indices):
        medoid_idx = class_indices.tolist()
        cluster_labels = np.zeros(len(class_indices), dtype=int)
    else:
        medoid_idx, cluster_labels = kmedoids_numpy(class_embeddings, n_clusters=n_clusters)
        medoid_idx = [class_indices[idx] for idx in medoid_idx]

    medoid_indices_all.extend(medoid_idx)

    if need_llm:
        cluster_descriptions[label] = {}
        for cluster_id in range(n_clusters):
            cluster_texts = df.loc[class_indices[cluster_labels == cluster_id], 'raw_texts'].tolist()
            text_out = generate_cluster_description(cluster_texts, max_papers=MAX_PAPERS_PER_CLUSTER)
            cluster_descriptions[label][str(cluster_id)] = text_out
    else:
        if label not in cluster_descriptions:
            print(f"Label '{label}' not in cache. Generating.")
            cluster_descriptions[label] = {}
            for cluster_id in range(n_clusters):
                cluster_texts = df.loc[class_indices[cluster_labels == cluster_id], 'raw_texts'].tolist()
                text_out = generate_cluster_description(cluster_texts, max_papers=MAX_PAPERS_PER_CLUSTER)
                cluster_descriptions[label][str(cluster_id)] = text_out
            need_llm = True
        elif len(cluster_descriptions[label]) != n_clusters:
            print(f"Cluster count mismatch for label '{label}'. Regenerating.")
            cluster_descriptions[label] = {}
            for cluster_id in range(n_clusters):
                cluster_texts = df.loc[class_indices[cluster_labels == cluster_id], 'raw_texts'].tolist()
                text_out = generate_cluster_description(cluster_texts, max_papers=MAX_PAPERS_PER_CLUSTER)
                cluster_descriptions[label][str(cluster_id)] = text_out
            need_llm = True

if need_llm:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cluster_descriptions, f, ensure_ascii=False, indent=2)
    print("Cluster descriptions saved to cache.")

few_shot_df = df.loc[medoid_indices_all].reset_index(drop=True)

# =========================
# 计算类别中心向量
# =========================
print("Computing category center vectors...")
label_centers = {}
for label in labels_list:
    mask = df['label'] == label
    label_embs = train_embeddings[mask]
    center = np.mean(label_embs, axis=0)
    label_centers[label] = center

all_labels = list(labels_list)
center_embs = np.array([label_centers[lab] for lab in all_labels])  # (num_labels, dim)


# =========================
# LLM 预测函数
# =========================
def predict(paper, knn_topk_examples, selected_labels, cluster_descriptions, few_shot_df):
    label_space = selected_labels
    prompt = []
    prompt.append({"role": "system",
                   "content": f"You are an AI trained to evaluate the relevance of a label for a given document.\n"
                              f"You will receive the document's title, abstract, references' title and abstract, and the labels' name, description.\n"
                              f"Your task is to read the provided title, abstract and references, then select the most likely label for this document.\n"
                              f"A label fits well if the document's main focus aligns with the area the label describes.\n"
                              f"Output requirement: You must choose 1 label ONLY from the following fixed label set: {label_space}, without adding numbers, explanations, or other text.\n"})

    prompt.append({"role": "user", "content": "For each label, the following describes its subsets:\n"})
    for label in selected_labels:
        if label in cluster_descriptions:
            for cluster_id, desc in cluster_descriptions[label].items():
                prompt.append({"role": "user", "content": f"{label} subset{cluster_id}: {desc}\n"})

    prompt.append({"role": "user", "content": "Below are representative examples from each sub-category:\n"})
    selected_few_shot = few_shot_df[few_shot_df['label'].isin(selected_labels)]
    for _, row in selected_few_shot.iterrows():
        prompt.append({"role": "user", "content": f"Title and abstract: {row['raw_texts']}\nReferences' title, abstract: {row.get('references', '')}\n\n"})
        prompt.append({"role": "assistant", "content": f"{row['label']}\n\n"})

    prompt.append({"role": "user", "content": "Below are similar examples to the document to be classified:\n"})
    for _, row in knn_topk_examples.iterrows():
        prompt.append({"role": "user", "content": f"Title and abstract: {row['raw_texts']}\nReferences' title, abstract: {row.get('references', '')}\n\n"})
        prompt.append({"role": "assistant", "content": f"{row['label']}\n\n"})

    prompt.append({"role": "user", "content": "The document to be classified:\n"})
    prompt.append({"role": "user", "content": f"Title and abstract: {paper['raw_texts']}\nReferences' title, abstract: {paper['references']}\n\n"})
    response = client.chat.completions.create(
        model="Pro/deepseek-ai/DeepSeek-V3.2",
        messages=prompt,
        temperature=0,
        max_tokens=20,
        stream=False,
        extra_body={"enable_thinking": False}
    )
    usage = response.usage
    if hasattr(usage, 'prompt_cache_hit_tokens'):
        print(f"缓存命中: {usage.prompt_cache_hit_tokens} tokens")
    if hasattr(usage, 'prompt_cache_miss_tokens'):
        print(f"缓存未命中: {usage.prompt_cache_miss_tokens} tokens")
    text_out = response.choices[0].message.content
    lines = [line.strip() for line in text_out.split("\n") if line.strip()]
    return lines[0] if lines else "UNKNOWN"

# =========================
# 主循环
# =========================
results = []
y_true = []
y_pred = []
for idx, row in tqdm(test_data.iterrows(), total=len(test_data), desc="Classifying"):

    paper_dict = {
        "raw_texts": row["raw_texts"],
        "references": row["references"],
        "true_label": row["label"]
    }

    # 测试样本 embedding
    test_emb = encode_texts([row['raw_texts']])

    # 类别数判断
    num_labels = len(all_labels)

    if num_labels > TOP_CANDIDATES:
        # center 初筛
        sim_centers = cosine_similarity(test_emb, center_embs)[0]
        top_center_indices = np.argsort(sim_centers)[::-1][:TOP_CANDIDATES]
        selected_labels = [all_labels[i] for i in top_center_indices]
    else:
        selected_labels = list(all_labels)


    # 3. KNN 示例
    sim_train = cosine_similarity(test_emb, train_embeddings)[0]
    top_train_indices = np.argsort(sim_train)[::-1][:KNN_K]
    reversed_positions = top_train_indices[::-1]
    knn_topk_examples = df.iloc[reversed_positions]

    # 调用 LLM 预测
    final_label = predict(paper_dict, knn_topk_examples, selected_labels,
                                            cluster_descriptions, few_shot_df)

    results.append({
        "raw_texts": paper_dict["raw_texts"],
        "references": paper_dict["references"],
        "true_label": paper_dict["true_label"],
        "pred_label": final_label
    })
    y_true.append(paper_dict["true_label"])
    y_pred.append(final_label)

# =========================
# 保存结果和指标
# =========================
OUTPUT_CSV = "results_citeseer/results.csv"
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["raw_texts", "references", "true_label", "pred_label"])
    writer.writeheader()
    writer.writerows(results)
print(f"Results saved to: {OUTPUT_CSV}")

METRICS_CSV = "results_citeseer/metrics.csv"
accuracy = accuracy_score(y_true, y_pred)
report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
with open(METRICS_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["Overall_accuracy", accuracy])
    writer.writerow([])
    writer.writerow(["Category", "Precision", "Recall", "F1-score", "Support"])
    for cat, metrics in report_dict.items():
        if cat not in ["accuracy", "macro avg", "weighted avg"]:
            writer.writerow([
                cat,
                metrics["precision"],
                metrics["recall"],
                metrics["f1-score"],
                metrics["support"]
            ])
print(f"Metrics saved to: {METRICS_CSV}")