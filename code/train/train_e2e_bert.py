#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端实体识别和关系抽取联合训练脚本
基于PubMedBERT实现共享编码器架构，同时进行实体识别和关系抽取任务
"""
import os
import sys
import json
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertModel, AdamW, get_linear_schedule_with_warmup
from sklearn.metrics import precision_score, recall_score, f1_score

# 设置中文字体
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 配置参数
class Config:
    # 基础配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BASE_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    OUTPUT_DIR = "./output/e2e_model"
    NER_DATA_PATH = "./data/ner_data_span.csv"
    RE_DATA_PATH = "./data/re_data_span.csv"
    DOCS_PATH = "./data/doc_texts.json"
    
    # 模型配置
    NER_MAX_LEN = 128
    RE_MAX_LEN = 256
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    EPOCHS = 10
    NER_WEIGHT = 0.6  # NER任务在联合损失中的权重
    RE_WEIGHT = 0.4   # RE任务在联合损失中的权重
    WEIGHT_DECAY = 0.01
    WARMUP_STEPS = 0
    
    # 创建输出目录
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

config = Config()

# 自定义数据集类
class E2EDataset(Dataset):
    """端到端实体识别和关系抽取数据集"""
    def __init__(self, ner_data, re_data, tokenizer, ner_max_len, re_max_len, docs):
        self.ner_data = ner_data
        self.re_data = re_data
        self.tokenizer = tokenizer
        self.ner_max_len = ner_max_len
        self.re_max_len = re_max_len
        self.docs = docs
        
        # 标签映射
        # NER标签映射
        self.ner_tag2id = {"O": 0, "PROBLEM": 1, "TREATMENT": 2, "TEST": 3}
        self.ner_id2tag = {v: k for k, v in self.ner_tag2id.items()}
        
        # RE标签映射
        self.re_tag2id = {"None": 0, "TrIP": 1, "TrWP": 2, "TeRP": 3, "TeCP": 4}
        self.re_id2tag = {v: k for k, v in self.re_tag2id.items()}
    
    def __len__(self):
        # 使用NER数据的长度作为数据集长度
        return len(self.ner_data)
    
    def __getitem__(self, idx):
        # 获取NER数据
        ner_item = self.ner_data.iloc[idx]
        file_name = ner_item["file_name"]
        entity_no = ner_item["entity_no"]
        start_pos = ner_item["start_pos"]
        end_pos = ner_item["end_pos"]
        label = ner_item["label"]
        
        # 获取文档文本
        doc_text = self.docs.get(file_name, "")
        
        # 提取实体周围的上下文
        context_start = max(0, start_pos - 30)
        context_end = min(len(doc_text), end_pos + 30)
        context_text = doc_text[context_start:context_end]
        
        # NER数据处理
        ner_encoding = self.tokenizer(
            context_text,
            add_special_tokens=True,
            max_length=self.ner_max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )
        
        # 构建NER标签序列
        ner_labels = torch.zeros(self.ner_max_len, dtype=torch.long) - 100  # 使用-100作为padding的标记
        token_start = 1  # 跳过[CLS]标记
        token_end = token_start + len(self.tokenizer.encode(context_text, add_special_tokens=False))
        token_end = min(token_end, self.ner_max_len - 1)  # 不包括[SEP]标记
        
        # 将实体标签赋值给对应的token
        ner_label_id = self.ner_tag2id.get(label, 0)
        if token_end > token_start:
            ner_labels[token_start] = ner_label_id  # 在BIO标记法中，我们只标记第一个token
            # 其余token标记为O
            for i in range(token_start + 1, token_end):
                ner_labels[i] = 0
        
        # 随机选择一个RE样本（或者使用与当前文档相关的RE样本）
        if len(self.re_data) > 0:
            re_idx = np.random.randint(0, len(self.re_data))
            re_item = self.re_data.iloc[re_idx]
            re_doc_id = re_item["doc_id"]
            relation_id = re_item["relation_id"]
            entity1_id = re_item["entity1_id"]
            entity1_text = re_item["entity1_text"]
            entity2_id = re_item["entity2_id"]
            entity2_text = re_item["entity2_text"]
            relation_label = re_item["relation_label"]
            
            # 构建RE输入文本
            re_text = f"[CLS] {entity1_text} [SEP] {entity2_text} [SEP] {doc_text[:300]} [SEP]"
            re_encoding = self.tokenizer(
                re_text,
                add_special_tokens=False,  # 已经手动添加了特殊标记
                max_length=self.re_max_len,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
                return_tensors="pt"
            )
            
            re_label_id = self.re_tag2id.get(relation_label, 0)
        else:
            # 如果没有RE数据，创建空的RE样本
            re_encoding = {
                "input_ids": torch.zeros(self.re_max_len, dtype=torch.long),
                "attention_mask": torch.zeros(self.re_max_len, dtype=torch.long)
            }
            re_label_id = 0
            re_doc_id = ""
            relation_id = ""
            entity1_id = ""
            entity1_text = ""
            entity2_id = ""
            entity2_text = ""
            relation_label = "None"
        
        return {
            # NER数据
            "ner_input_ids": ner_encoding["input_ids"].squeeze(),
            "ner_attention_mask": ner_encoding["attention_mask"].squeeze(),
            "ner_labels": ner_labels,
            "file_name": file_name,
            "entity_no": entity_no,
            "start_pos": start_pos,
            "end_pos": end_pos,
            "ner_label": label,
            
            # RE数据
            "re_input_ids": re_encoding["input_ids"].squeeze(),
            "re_attention_mask": re_encoding["attention_mask"].squeeze(),
            "re_labels": torch.tensor(re_label_id, dtype=torch.long),
            "re_doc_id": re_doc_id,
            "relation_id": relation_id,
            "entity1_id": entity1_id,
            "entity1_text": entity1_text,
            "entity2_id": entity2_id,
            "entity2_text": entity2_text,
            "relation_label": relation_label
        }

# 端到端模型定义
class E2EBertModel(torch.nn.Module):
    """端到端实体识别和关系抽取联合模型"""
    def __init__(self, base_model, ner_num_labels, re_num_labels):
        super(E2EBertModel, self).__init__()
        # 共享编码器
        self.bert = BertModel.from_pretrained(base_model)
        
        # NER任务头
        self.ner_classifier = torch.nn.Linear(self.bert.config.hidden_size, ner_num_labels)
        
        # RE任务头
        self.re_classifier = torch.nn.Linear(self.bert.config.hidden_size, re_num_labels)
        
        # 初始化权重
        torch.nn.init.xavier_normal_(self.ner_classifier.weight)
        torch.nn.init.xavier_normal_(self.re_classifier.weight)
    
    def forward(self, ner_input_ids=None, ner_attention_mask=None, re_input_ids=None, re_attention_mask=None):
        # NER任务前向传播
        ner_outputs = None
        if ner_input_ids is not None and ner_attention_mask is not None:
            ner_bert_outputs = self.bert(
                input_ids=ner_input_ids,
                attention_mask=ner_attention_mask
            )
            ner_sequence_output = ner_bert_outputs.last_hidden_state
            ner_outputs = self.ner_classifier(ner_sequence_output)
        
        # RE任务前向传播
        re_outputs = None
        if re_input_ids is not None and re_attention_mask is not None:
            re_bert_outputs = self.bert(
                input_ids=re_input_ids,
                attention_mask=re_attention_mask
            )
            re_pooled_output = re_bert_outputs.pooler_output
            re_outputs = self.re_classifier(re_pooled_output)
        
        return (
            ner_outputs,  # NER任务输出 (batch_size, seq_len, num_labels)
            re_outputs    # RE任务输出 (batch_size, num_labels)
        )

# 加载文档文本映射
def load_docs_mapping(docs_path):
    """加载文档ID到文本内容的映射"""
    try:
        with open(docs_path, 'r', encoding='utf-8') as f:
            docs = json.load(f)
        return docs
    except Exception as e:
        print(f"加载文档映射失败: {e}")
        # 返回空字典作为默认值
        return {}

# 加载数据
def load_data():
    """加载并预处理NER和RE数据"""
    print("开始加载数据...")
    
    # 加载文档文本映射
    docs = load_docs_mapping(config.DOCS_PATH)
    print(f"加载了 {len(docs)} 篇文档")
    
    # 加载NER数据
    try:
        ner_df = pd.read_csv(config.NER_DATA_PATH)
        print(f"加载了 {len(ner_df)} 条NER数据")
    except Exception as e:
        print(f"加载NER数据失败: {e}")
        ner_df = pd.DataFrame()
    
    # 加载RE数据
    try:
        re_df = pd.read_csv(config.RE_DATA_PATH)
        print(f"加载了 {len(re_df)} 条RE数据")
    except Exception as e:
        print(f"加载RE数据失败: {e}")
        re_df = pd.DataFrame()
    
    # 加载tokenizer
    tokenizer = BertTokenizer.from_pretrained(config.BASE_MODEL)
    
    # 创建数据集
    dataset = E2EDataset(
        ner_data=ner_df,
        re_data=re_df,
        tokenizer=tokenizer,
        ner_max_len=config.NER_MAX_LEN,
        re_max_len=config.RE_MAX_LEN,
        docs=docs
    )
    
    # 划分训练集、验证集和测试集
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    if len(dataset) > 0:
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size, test_size]
        )
    else:
        # 如果数据集为空，创建空数据集
        train_dataset = val_dataset = test_dataset = dataset
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # 为了稳定性，使用单进程
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"数据加载完成: 训练集 {len(train_dataset)} 条, 验证集 {len(val_dataset)} 条, 测试集 {len(test_dataset)} 条")
    
    return tokenizer, train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader

# 初始化模型、优化器和调度器
def init_model(dataset, train_loader):
    """初始化模型、优化器和学习率调度器"""
    print("开始初始化模型...")
    
    # 初始化模型
    model = E2EBertModel(
        base_model=config.BASE_MODEL,
        ner_num_labels=len(dataset.dataset.ner_tag2id),
        re_num_labels=len(dataset.dataset.re_tag2id)
    ).to(config.DEVICE)
    
    # 初始化优化器
    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # 初始化学习率调度器
    total_steps = len(train_loader) * config.EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.WARMUP_STEPS,
        num_training_steps=total_steps
    )
    
    print("模型初始化完成")
    return model, optimizer, scheduler

# 获取实体span
def get_span_entities(tag_sequence, id2tag):
    """从标签序列中提取实体span"""
    entities = []
    current_entity = None
    
    for i, tag_id in enumerate(tag_sequence):
        tag = id2tag.get(tag_id, "O")
        
        if tag != "O":
            # 开始一个新实体
            if current_entity is None:
                current_entity = (tag, i, i)
            else:
                # 扩展现有实体
                entity_type, start, _ = current_entity
                current_entity = (entity_type, start, i)
        else:
            # 实体结束
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None
    
    # 处理最后一个实体
    if current_entity is not None:
        entities.append(current_entity)
    
    return entities

# 训练一轮
def train_epoch(model, loader, optimizer, scheduler, device):
    """训练模型一轮"""
    model.train()
    total_loss = 0.0
    total_ner_loss = 0.0
    total_re_loss = 0.0
    
    # NER和RE的损失函数
    ner_criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    re_criterion = torch.nn.CrossEntropyLoss()
    
    for batch_idx, batch in enumerate(tqdm(loader, desc="训练中")):
        # 移动数据到设备
        ner_input_ids = batch["ner_input_ids"].to(device)
        ner_attention_mask = batch["ner_attention_mask"].to(device)
        ner_labels = batch["ner_labels"].to(device)
        
        re_input_ids = batch["re_input_ids"].to(device)
        re_attention_mask = batch["re_attention_mask"].to(device)
        re_labels = batch["re_labels"].to(device)
        
        # 梯度清零
        optimizer.zero_grad()
        
        # 前向传播
        ner_outputs, re_outputs = model(
            ner_input_ids=ner_input_ids,
            ner_attention_mask=ner_attention_mask,
            re_input_ids=re_input_ids,
            re_attention_mask=re_attention_mask
        )
        
        # 计算损失
        ner_loss = ner_criterion(ner_outputs.view(-1, ner_outputs.size(-1)), ner_labels.view(-1))
        re_loss = re_criterion(re_outputs, re_labels)
        
        # 联合损失
        loss = config.NER_WEIGHT * ner_loss + config.RE_WEIGHT * re_loss
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # 参数更新
        optimizer.step()
        scheduler.step()
        
        # 累计损失
        total_loss += loss.item()
        total_ner_loss += ner_loss.item()
        total_re_loss += re_loss.item()
        
        # 打印批次信息
        if (batch_idx + 1) % 10 == 0:
            avg_loss = total_loss / (batch_idx + 1)
            avg_ner_loss = total_ner_loss / (batch_idx + 1)
            avg_re_loss = total_re_loss / (batch_idx + 1)
            print(f"批次 {batch_idx + 1}/{len(loader)}, 平均损失: {avg_loss:.4f}, NER损失: {avg_ner_loss:.4f}, RE损失: {avg_re_loss:.4f}")
    
    # 计算平均损失
    avg_loss = total_loss / len(loader)
    avg_ner_loss = total_ner_loss / len(loader)
    avg_re_loss = total_re_loss / len(loader)
    
    return avg_loss, avg_ner_loss, avg_re_loss

# NER评估函数（严格匹配）
def evaluate_ner_strict(model, loader, dataset, device):
    """严格评估NER性能（实体级匹配：类型+token区间完全一致）"""
    model.eval()
    id2tag = dataset.dataset.ner_id2tag
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="NER严格评估"):
            ner_input_ids = batch["ner_input_ids"].to(device)
            ner_attention_mask = batch["ner_attention_mask"].to(device)
            ner_labels = batch["ner_labels"].to(device)
            
            # 前向传播
            ner_outputs, _ = model(
                ner_input_ids=ner_input_ids,
                ner_attention_mask=ner_attention_mask
            )
            
            # 获取预测结果
            preds = torch.argmax(ner_outputs, dim=2)
            
            # 处理每个样本
            for pred_seq, label_seq in zip(preds.cpu().numpy(), ner_labels.cpu().numpy()):
                # 过滤padding标签
                valid_mask = label_seq != -100
                filtered_pred = pred_seq[valid_mask]
                filtered_label = label_seq[valid_mask]
                
                # 提取真实实体和预测实体
                true_entities = get_span_entities(filtered_label, id2tag)
                pred_entities = get_span_entities(filtered_pred, id2tag)
                
                # 标记已匹配的预测实体
                matched_pred = [False] * len(pred_entities)
                matched_count = 0
                
                # 统计TP和FN
                for true_type, true_s, true_e in true_entities:
                    is_matched = False
                    for i, (pred_type, pred_s, pred_e) in enumerate(pred_entities):
                        # 严格匹配条件：类型一致 + 区间完全相同
                        if not matched_pred[i] and true_type == pred_type and true_s == pred_s and true_e == pred_e:
                            matched_pred[i] = True
                            is_matched = True
                            matched_count += 1
                            break
                    if not is_matched:
                        total_fn += 1  # 真实实体未被预测
                
                # 统计FP
                total_fp += len(pred_entities) - sum(matched_pred)
                total_tp += matched_count
    
    # 计算严格F1
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    strict_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # 打印严格评估结果
    print(f"\n=== NER实体级严格评估报告（类型+区间完全匹配）===")
    print(f"总TP: {total_tp}, 总FP: {total_fp}, 总FN: {total_fn}")
    print(f"严格Precision: {precision:.4f}")
    print(f"严格Recall: {recall:.4f}")
    print(f"严格micro-F1: {strict_f1:.4f}")
    
    return precision, recall, strict_f1

# RE评估函数
def evaluate_re(model, loader, dataset, device):
    """评估RE性能"""
    model.eval()
    id2tag = dataset.dataset.re_id2tag
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="RE评估"):
            re_input_ids = batch["re_input_ids"].to(device)
            re_attention_mask = batch["re_attention_mask"].to(device)
            re_labels = batch["re_labels"].to(device)
            
            # 前向传播
            _, re_outputs = model(
                re_input_ids=re_input_ids,
                re_attention_mask=re_attention_mask
            )
            
            # 获取预测结果
            preds = torch.argmax(re_outputs, dim=1)
            
            # 收集预测结果和真实标签
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(re_labels.cpu().numpy())
    
    # 计算加权F1
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # 打印RE评估结果
    print(f"\n=== RE评估报告 ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Weighted F1: {f1:.4f}")
    
    return precision, recall, f1

# 在测试集上评估模型
def test_model(model, test_loader, test_dataset, device):
    """在测试集上评估模型性能"""
    print(f"\n=== 在测试集上评估模型性能 ===")
    
    # 评估NER性能
    ner_precision, ner_recall, ner_f1 = evaluate_ner_strict(
        model=model,
        loader=test_loader,
        dataset=test_dataset,
        device=device
    )
    
    # 评估RE性能
    re_precision, re_recall, re_f1 = evaluate_re(
        model=model,
        loader=test_loader,
        dataset=test_dataset,
        device=device
    )
    
    print(f"\n测试集评估结果:")
    print(f"NER实体级严格F1: {ner_f1:.4f}")
    print(f"RE Weighted F1: {re_f1:.4f}")
    
    return ner_precision, ner_recall, ner_f1, re_precision, re_recall, re_f1

# 预测并保存结果
def predict_and_save_results(model, test_loader, test_dataset, tokenizer, device):
    """在测试集上进行预测并保存详细的预测结果"""
    model.eval()
    ner_id2tag = test_dataset.dataset.ner_id2tag
    re_id2tag = test_dataset.dataset.re_id2tag
    predictions = []
    
    print(f"\n=== 开始在测试集上进行预测并保存结果 ===")
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="测试集预测"):
            # 移动数据到设备
            ner_input_ids = batch["ner_input_ids"].to(device)
            ner_attention_mask = batch["ner_attention_mask"].to(device)
            ner_labels = batch["ner_labels"].to(device)
            
            re_input_ids = batch["re_input_ids"].to(device)
            re_attention_mask = batch["re_attention_mask"].to(device)
            re_labels = batch["re_labels"].to(device)
            
            # 获取元数据
            file_names = batch["file_name"]
            entity_nos = batch["entity_no"]
            start_positions = batch["start_pos"]
            end_positions = batch["end_pos"]
            ner_labels_text = batch["ner_label"]
            
            re_doc_ids = batch["re_doc_id"]
            relation_ids = batch["relation_id"]
            entity1_ids = batch["entity1_id"]
            entity1_texts = batch["entity1_text"]
            entity2_ids = batch["entity2_id"]
            entity2_texts = batch["entity2_text"]
            relation_labels = batch["relation_label"]
            
            # 前向传播
            ner_outputs, re_outputs = model(
                ner_input_ids=ner_input_ids,
                ner_attention_mask=ner_attention_mask,
                re_input_ids=re_input_ids,
                re_attention_mask=re_attention_mask
            )
            
            # 获取预测结果
            ner_preds = torch.argmax(ner_outputs, dim=2)
            re_preds = torch.argmax(re_outputs, dim=1)
            
            # 处理每个样本
            for i in range(len(ner_preds)):
                # NER预测处理
                ner_pred_seq = ner_preds[i].cpu().numpy()
                ner_label_seq = ner_labels[i].cpu().numpy()
                
                # 过滤padding标签
                valid_mask = ner_label_seq != -100
                filtered_ner_pred = ner_pred_seq[valid_mask]
                
                # 获取预测的NER标签
                pred_ner_label = "O"
                for tag_id in filtered_ner_pred:
                    if tag_id != 0:  # 非O标签
                        pred_ner_label = ner_id2tag[tag_id]
                        break
                
                # RE预测处理
                pred_re_label_id = re_preds[i].item()
                pred_re_label = re_id2tag[pred_re_label_id]
                
                # 保存预测结果
                result = {
                    # NER结果
                    "doc_id": file_names[i],
                    "entity_id": entity_nos[i],
                    "true_ner_label": ner_labels_text[i],
                    "predicted_ner_label": pred_ner_label,
                    "ner_start_pos": start_positions[i].item(),
                    "ner_end_pos": end_positions[i].item(),
                    "ner_is_correct": ner_labels_text[i] == pred_ner_label,
                    
                    # RE结果
                    "re_doc_id": re_doc_ids[i],
                    "relation_id": relation_ids[i],
                    "entity1_id": entity1_ids[i],
                    "entity1_text": entity1_texts[i],
                    "entity2_id": entity2_ids[i],
                    "entity2_text": entity2_texts[i],
                    "true_re_label": relation_labels[i],
                    "predicted_re_label": pred_re_label,
                    "re_is_correct": relation_labels[i] == pred_re_label
                }
                predictions.append(result)
    
    # 保存预测结果到JSON文件
    predictions_file = os.path.join(config.OUTPUT_DIR, "test_predictions_e2e.json")
    with open(predictions_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    
    # 保存简洁版本的预测结果到CSV文件
    csv_file = os.path.join(config.OUTPUT_DIR, "test_predictions_e2e.csv")
    csv_data = []
    for pred in predictions:
        csv_data.append({
            "doc_id": pred["doc_id"],
            "entity_id": pred["entity_id"],
            "true_ner_label": pred["true_ner_label"],
            "predicted_ner_label": pred["predicted_ner_label"],
            "re_doc_id": pred["re_doc_id"],
            "entity1_text": pred["entity1_text"],
            "entity2_text": pred["entity2_text"],
            "true_re_label": pred["true_re_label"],
            "predicted_re_label": pred["predicted_re_label"],
            "ner_is_correct": pred["ner_is_correct"],
            "re_is_correct": pred["re_is_correct"]
        })
    
    # 转换为DataFrame并保存
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_file, index=False, encoding="utf-8")
    
    print(f"\n✅ 预测结果已保存到：")
    print(f"  - 详细JSON格式: {predictions_file}")
    print(f"  - 简洁CSV格式: {csv_file}")
    print(f"  - 共保存 {len(predictions)} 条预测结果")
    
    return predictions_file, csv_file

# 绘制训练曲线
def plot_training_curves(train_losses, ner_losses, re_losses, save_path):
    """绘制训练曲线"""
    plt.figure(figsize=(12, 8))
    
    # 绘制总损失曲线
    plt.subplot(3, 1, 1)
    plt.plot(train_losses, label='总损失')
    plt.title('训练总损失曲线')
    plt.xlabel('轮次')
    plt.ylabel('损失值')
    plt.legend()
    
    # 绘制NER损失曲线
    plt.subplot(3, 1, 2)
    plt.plot(ner_losses, label='NER损失', color='green')
    plt.title('NER损失曲线')
    plt.xlabel('轮次')
    plt.ylabel('损失值')
    plt.legend()
    
    # 绘制RE损失曲线
    plt.subplot(3, 1, 3)
    plt.plot(re_losses, label='RE损失', color='red')
    plt.title('RE损失曲线')
    plt.xlabel('轮次')
    plt.ylabel('损失值')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ 训练曲线已保存到 {save_path}")

# 主函数
if __name__ == "__main__":
    try:
        # 加载数据
        tokenizer, train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = load_data()
        
        # 初始化模型、优化器和调度器
        model, optimizer, scheduler = init_model(train_dataset, train_loader)
        
        # 初始化最佳指标
        best_combined_score = 0.0
        best_epoch = 0
        
        # 用于记录训练曲线
        train_losses = []
        ner_losses = []
        re_losses = []
        
        print(f"\n开始训练端到端模型（共{config.EPOCHS}轮）...")
        
        # 训练循环
        for epoch in range(config.EPOCHS):
            print(f"\n=== Epoch {epoch + 1}/{config.EPOCHS} ===")
            
            # 训练一轮
            train_loss, avg_ner_loss, avg_re_loss = train_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=config.DEVICE
            )
            
            # 记录损失值，用于绘制曲线
            train_losses.append(train_loss)
            ner_losses.append(avg_ner_loss)
            re_losses.append(avg_re_loss)
            
            print(f"训练损失: {train_loss:.4f}, NER损失: {avg_ner_loss:.4f}, RE损失: {avg_re_loss:.4f}")
            
            # 在验证集上评估
            print(f"\n在验证集上评估模型...")
            
            # 评估NER性能
            ner_precision, ner_recall, ner_f1 = evaluate_ner_strict(
                model=model,
                loader=val_loader,
                dataset=val_dataset,
                device=config.DEVICE
            )
            
            # 评估RE性能
            re_precision, re_recall, re_f1 = evaluate_re(
                model=model,
                loader=val_loader,
                dataset=val_dataset,
                device=config.DEVICE
            )
            
            # 计算组合评分（加权平均）
            combined_score = config.NER_WEIGHT * ner_f1 + config.RE_WEIGHT * re_f1
            
            # 打印当前轮次结果
            print(f"\nEpoch {epoch + 1} 关键指标:")
            print(f"NER F1: {ner_f1:.4f}")
            print(f"RE F1: {re_f1:.4f}")
            print(f"组合评分: {combined_score:.4f}（最佳: {best_combined_score:.4f}）")
            
            # 保存最佳模型
            if combined_score > best_combined_score:
                best_combined_score = combined_score
                best_epoch = epoch + 1
                
                # 保存模型
                model_save_path = os.path.join(config.OUTPUT_DIR, "best_e2e_model.pt")
                # 单独保存分词器
                tokenizer.save_pretrained(os.path.join(config.OUTPUT_DIR, "tokenizer"))
                torch.save(
                    obj={
                        "model_state_dict": model.state_dict(),
                        "ner_tag2id": train_dataset.dataset.ner_tag2id,
                        "ner_id2tag": train_dataset.dataset.ner_id2tag,
                        "re_tag2id": train_dataset.dataset.re_tag2id,
                        "re_id2tag": train_dataset.dataset.re_id2tag,
                        "ner_max_len": config.NER_MAX_LEN,
                        "re_max_len": config.RE_MAX_LEN,
                        "epoch": epoch + 1,
                        "ner_precision": ner_precision,
                        "ner_recall": ner_recall,
                        "ner_f1": ner_f1,
                        "re_precision": re_precision,
                        "re_recall": re_recall,
                        "re_f1": re_f1,
                        "combined_score": combined_score
                    },
                    f=model_save_path
                )
                print(f"✅ 保存最优模型到 {model_save_path}（组合评分: {best_combined_score:.4f}）")
        
        # 绘制并保存训练曲线
        plot_path = os.path.join(config.OUTPUT_DIR, "training_curves.png")
        plot_training_curves(train_losses, ner_losses, re_losses, plot_path)
        
        # 训练完成总结
        print(f"\n=== 训练完全结束 ===")
        print(f"最终最佳组合评分: {best_combined_score:.4f}（在第{best_epoch}轮）")
        
        # 加载最佳模型并在测试集上评估
        print(f"\n加载最佳模型并在测试集上评估...")
        best_model_path = os.path.join(config.OUTPUT_DIR, "best_e2e_model.pt")
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        
        # 在测试集上评估
        test_ner_precision, test_ner_recall, test_ner_f1, test_re_precision, test_re_recall, test_re_f1 = test_model(
            model=model,
            test_loader=test_loader,
            test_dataset=test_dataset,
            device=config.DEVICE
        )
        
        # 计算测试集组合评分
        test_combined_score = config.NER_WEIGHT * test_ner_f1 + config.RE_WEIGHT * test_re_f1
        
        # 记录测试结果
        with open(os.path.join(config.OUTPUT_DIR, "test_results_e2e.txt"), "w") as f:
            f.write(f"测试集评估结果:\n")
            f.write(f"NER - Precision: {test_ner_precision:.4f}, Recall: {test_ner_recall:.4f}, F1: {test_ner_f1:.4f}\n")
            f.write(f"RE - Precision: {test_re_precision:.4f}, Recall: {test_re_recall:.4f}, F1: {test_re_f1:.4f}\n")
            f.write(f"组合评分: {test_combined_score:.4f}\n")
            f.write(f"最佳模型路径: {best_model_path}\n")
            f.write(f"最佳模型训练轮数: {checkpoint['epoch']}\n")
        
        print(f"\n测试结果已保存到 {os.path.join(config.OUTPUT_DIR, 'test_results_e2e.txt')}")
        
        # 在测试集上进行预测并保存详细结果
        print(f"\n在测试集上进行预测并保存详细结果...")
        json_file, csv_file = predict_and_save_results(
            model=model,
            test_loader=test_loader,
            test_dataset=test_dataset,
            tokenizer=tokenizer,
            device=config.DEVICE
        )
        
        print(f"\n端到端实体识别和关系抽取模型训练完成！")
        
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)