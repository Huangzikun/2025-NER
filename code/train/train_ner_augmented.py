#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于augmented_original数据集的BERT NER训练脚本
支持中英文混合数据集训练（包含英文数据+增强中文数据）
适用于augmented_original数据集，该数据集包含：
  - 原始英文NER数据（过滤后只保留Drug, Reason, Frequency, Route, Duration, ADE）
  - 增强中文NER数据（Drug, Reason, Frequency, Route, Duration, ADE, 剂量）

使用方法：
    python train_ner_augmented.py
    或
    python train_ner_augmented.py --batch_size 32 --epochs 30
"""

# ----------------------
# 1. 导入依赖与基础配置
# ----------------------
import os
import json
import argparse
import torch
import tqdm
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertTokenizerFast,
    BertForTokenClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW  # 使用PyTorch原生AdamW
from seqeval.metrics import f1_score, classification_report  # 实体级严格评估


# ----------------------
# 2. 命令行参数解析
# ----------------------
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='基于augmented_original数据集的BERT NER训练脚本',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 必需参数（设置默认值为augmented_original）
    parser.add_argument(
        '--experiment_name',
        type=str,
        default='augmented_original',
        help='实验名称，默认为augmented_original'
    )

    # 路径参数
    parser.add_argument(
        '--data_base_dir',
        type=str,
        default='/home/huangzikun/projects/NER-2025/dataset/used',
        help='数据基础目录'
    )
    parser.add_argument(
        '--output_base_dir',
        type=str,
        default='/home/huangzikun/projects/NER-2025/model_output_augmented',
        help='输出基础目录'
    )
    parser.add_argument(
        '--model_name',
        type=str,
        default='/home/huangzikun/model/NeuML/pubmedbert-base-embeddings',
        help='预训练模型路径'
    )

    # 训练参数
    parser.add_argument(
        '--max_len',
        type=int,
        default=256,
        help='文本最大长度'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=64,
        help='批次大小'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='训练轮数'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=2e-5,
        help='学习率'
    )

    return parser.parse_args()


# ----------------------
# 3. 定义辅助函数加载文档文本映射
# ----------------------
def load_doc_text_mapping(file_path):
    """
    加载文档ID到完整文本的映射

    Args:
        file_path: 文档文本映射文件路径

    Returns:
        dict: 文档ID到完整文本的映射字典
    """
    doc_text_mapping = {}
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    doc_text_mapping[data['doc_id']] = data['text']
                except json.JSONDecodeError:
                    continue
        print(f"已加载 {len(doc_text_mapping)} 个文档的完整文本映射")
    else:
        print(f"警告: 文档文本映射文件 {file_path} 不存在")
    return doc_text_mapping


# ----------------------
# 4. 自定义collate函数
# ----------------------
def collate_fn(batch):
    """自定义collate函数，处理包含字符串的batch"""
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    start_pos = torch.stack([item["start_pos"] for item in batch])
    end_pos = torch.stack([item["end_pos"] for item in batch])
    file_names = [item["file_name"] for item in batch]
    entity_nos = [item["entity_no"] for item in batch]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "start_pos": start_pos,
        "end_pos": end_pos,
        "file_name": file_names,
        "entity_no": entity_nos
    }


# ----------------------
# 5. 定义SpanNERDataset类
# ----------------------
class SpanNERDataset(Dataset):
    """基于span的NER任务数据集（适配start/end/full_text字段）"""
    def __init__(self, df, tokenizer, max_len=256, label_col="label", doc_text_mapping=None):
        self.df = df
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label_col = label_col
        self.doc_text_mapping = doc_text_mapping or {}

        # 构建标签映射（0为非实体标签'O'，其他为实体标签）
        all_labels = df[label_col].unique().tolist()
        self.tag2id = {tag: i+1 for i, tag in enumerate(sorted(all_labels))}  # 实体标签从1开始
        self.tag2id["O"] = 0  # 非实体标签固定为0
        self.id2tag = {i: tag for tag, i in self.tag2id.items()}  # 反向映射

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # 从数据集提取核心字段
        doc_id = str(row["doc_id"])
        entity_label = row[self.label_col]  # 实体标签（type列）
        entity_no = row["entity_id"]  # 实体编号
        start = row["start_pos"]  # 实体在文档中的起始位置
        end = row["end_pos"]  # 实体在文档中的结束位置
        entity_text = row["text"]  # 实体文本

        # 优先使用context_text字段（如果存在）
        if hasattr(row, 'context_text') and pd.notna(row['context_text']):
            full_text = row['context_text']
            # 注意：在预处理阶段已经调整了start和end位置
        else:
            # 尝试从文档映射中获取完整文本
            if doc_id in self.doc_text_mapping:
                full_text = self.doc_text_mapping[doc_id]
            else:
                # 如果没有完整文档文本，则使用实体文本作为回退
                print(f"警告: 未找到文档 {doc_id} 的完整文本，使用实体文本作为回退")
                full_text = entity_text
                start = 0
                end = len(full_text)

        # 数据有效性检查
        if not isinstance(full_text, str) or len(full_text) == 0:
            raise ValueError(f"样本{idx}的full_text为空或非字符串: {full_text}")
        if start is None or end is None:
            raise ValueError(f"样本{idx}的start/end为None（file_name: {doc_id}）")
        if start < 0 or end > len(full_text) or start >= end:
            # 调整无效的位置
            print(f"警告: 样本{idx}的span位置无效，进行调整（file_name: {doc_id}）: "
                 f"start={start}, end={end}, 文本长度={len(full_text)}")
            start = max(0, min(start, len(full_text)-1))
            end = max(start+1, min(end, len(full_text)))

        # 分词与Span映射（核心：将字符级span转为token级标签）
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_offsets_mapping=True,
            return_tensors=None
        )

        # 生成标签序列（初始化所有token为非实体'O'，即0）
        labels = [0] * self.max_len
        offset_mapping = encoding["offset_mapping"]

        # 遍历每个token，判断是否在实体span内
        entity_tag_id = self.tag2id[entity_label]
        entity_start_tag_id = self.tag2id.get(f"B-{entity_label}", entity_tag_id)  # 尝试获取B-标签，没有则使用原始标签
        entity_inside_tag_id = self.tag2id.get(f"I-{entity_label}", entity_tag_id)  # 尝试获取I-标签，没有则使用原始标签

        # 记录实体span内的token位置
        entity_tokens = []
        for token_idx, (token_start, token_end) in enumerate(offset_mapping):
            # 忽略padding token
            if token_start == 0 and token_end == 0:
                labels[token_idx] = -100  # PyTorch会自动忽略-100的标签
                continue

            # 记录实体span内的token索引
            if token_start >= start and token_end <= end:
                entity_tokens.append(token_idx)

        # 设置实体标签
        if entity_tokens:
            # 实体的第一个token使用B-标签（如果有）或原始标签
            labels[entity_tokens[0]] = entity_start_tag_id
            # 实体的其他token使用I-标签（如果有）或原始标签
            for token_idx in entity_tokens[1:]:
                labels[token_idx] = entity_inside_tag_id

        # 整理返回数据
        return {
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "start_pos": torch.tensor(start, dtype=torch.long),
            "end_pos": torch.tensor(end, dtype=torch.long),
            "file_name": doc_id,
            "entity_no": str(entity_no)  # 确保是字符串
        }


# ----------------------
# 5. 加载数据
# ----------------------
def load_data(args):
    """加载训练、验证和测试数据"""
    # 构建路径
    train_data_path = os.path.join(args.data_base_dir, args.experiment_name, 'train', 'ner_data_span.csv')
    val_data_path = os.path.join(args.data_base_dir, args.experiment_name, 'val', 'ner_data_span.csv')
    test_data_path = os.path.join(args.data_base_dir, args.experiment_name, 'test', 'ner_data_span.csv')
    train_doc_mapping = os.path.join(args.data_base_dir, args.experiment_name, 'train', 'doc_text_mapping.jsonl')
    val_doc_mapping = os.path.join(args.data_base_dir, args.experiment_name, 'val', 'doc_text_mapping.jsonl')
    test_doc_mapping = os.path.join(args.data_base_dir, args.experiment_name, 'test', 'doc_text_mapping.jsonl')
    output_dir = os.path.join(args.output_base_dir, f"{args.experiment_name}_experiment")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载CSV数据
    train_df = pd.read_csv(train_data_path)
    val_df = pd.read_csv(val_data_path)
    test_df = pd.read_csv(test_data_path)

    print(f"数据加载完成：训练集{len(train_df)}条，验证集{len(val_df)}条，测试集{len(test_df)}条")

    # 初始化分词器
    tokenizer = BertTokenizerFast.from_pretrained(args.model_name)

    # 加载各个数据集对应的文档文本映射
    train_doc_mapping_dict = load_doc_text_mapping(train_doc_mapping)
    val_doc_mapping_dict = load_doc_text_mapping(val_doc_mapping)
    test_doc_mapping_dict = load_doc_text_mapping(test_doc_mapping)

    # 创建数据集
    train_dataset = SpanNERDataset(
        df=train_df,
        tokenizer=tokenizer,
        max_len=args.max_len,
        label_col="type",
        doc_text_mapping=train_doc_mapping_dict
    )

    val_dataset = SpanNERDataset(
        df=val_df,
        tokenizer=tokenizer,
        max_len=args.max_len,
        label_col="type",
        doc_text_mapping=val_doc_mapping_dict
    )

    test_dataset = SpanNERDataset(
        df=test_df,
        tokenizer=tokenizer,
        max_len=args.max_len,
        label_col="type",
        doc_text_mapping=test_doc_mapping_dict
    )

    # 构建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn
    )

    return (tokenizer, train_dataset, val_dataset, test_dataset,
            train_loader, val_loader, test_loader, output_dir)


# ----------------------
# 6. 初始化模型与优化器
# ----------------------
def init_model(args, train_dataset, train_loader):
    """初始化模型、优化器和调度器"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化BERT用于token分类（NER任务）
    model = BertForTokenClassification.from_pretrained(
        pretrained_model_name_or_path=args.model_name,
        num_labels=len(train_dataset.tag2id)
    ).to(device)

    # 优化器
    optimizer = AdamW(
        params=model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01
    )

    # 学习率调度器
    total_training_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=0,  # 小数据集可设为0
        num_training_steps=total_training_steps
    )

    return model, optimizer, scheduler, device


# ----------------------
# 7. 训练函数
# ----------------------
def train_ner_epoch(model, loader, optimizer, scheduler, device):
    """训练一轮模型"""
    model.train()
    total_loss = 0.0
    step = 0

    for batch in tqdm.tqdm(loader, desc="训练轮次"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # 前向传播
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss  # 不使用梯度累积，无需缩放损失
        total_loss += loss.item()

        # 反向传播
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # 参数更新
        optimizer.step()
        scheduler.step()
        # 梯度清零
        optimizer.zero_grad()

        step += 1

    # 返回平均训练损失
    avg_loss = total_loss / len(loader)
    return avg_loss


# ----------------------
# 8. 评估辅助函数
# ----------------------
def get_span_entities(tag_sequence, id2tag):
    """从标签序列中提取实体（同时支持BIO格式和单标签格式）"""
    entities = []
    current_entity_type = None
    current_start_idx = None
    current_entity_length = 0

    for token_idx, tag_id in enumerate(tag_sequence):
        tag = id2tag[tag_id]

        if tag == "O":
            # 非实体：若有未结束的实体，先保存
            if current_entity_type is not None and current_start_idx is not None:
                entities.append((current_entity_type, current_start_idx, token_idx - 1))
                current_entity_type = None
                current_start_idx = None
                current_entity_length = 0
        else:
            # 处理BIO格式标签
            if tag.startswith("B-"):
                # 新实体开始
                # 先保存之前可能未结束的实体
                if current_entity_type is not None and current_start_idx is not None:
                    entities.append((current_entity_type, current_start_idx, token_idx - 1))
                # 开始新实体
                current_entity_type = tag[2:]  # 去掉"B-"前缀
                current_start_idx = token_idx
                current_entity_length = 1
            elif tag.startswith("I-"):
                # 实体内部
                entity_type = tag[2:]  # 去掉"I-"前缀
                # 如果当前没有活跃实体，或者类型不匹配，视为新实体开始
                if current_entity_type is None or current_entity_type != entity_type:
                    # 先保存之前可能未结束的实体
                    if current_entity_type is not None and current_start_idx is not None:
                        entities.append((current_entity_type, current_start_idx, token_idx - 1))
                    # 开始新实体
                    current_entity_type = entity_type
                    current_start_idx = token_idx
                    current_entity_length = 1
                else:
                    # 继续当前实体
                    current_entity_length += 1
            else:
                # 处理非BIO格式的标签
                # 如果当前标签与前一个标签相同且不为O，则视为同一实体的延续
                if current_entity_type == tag and current_start_idx is not None:
                    current_entity_length += 1
                else:
                    # 先保存之前可能未结束的实体
                    if current_entity_type is not None and current_start_idx is not None:
                        entities.append((current_entity_type, current_start_idx, token_idx - 1))
                    # 开始新实体
                    current_entity_type = tag
                    current_start_idx = token_idx
                    current_entity_length = 1

    # 保存序列末尾的实体
    if current_entity_type is not None and current_start_idx is not None:
        entities.append((current_entity_type, current_start_idx, len(tag_sequence) - 1))

    return entities


# ----------------------
# 9. 严格评估函数
# ----------------------
def evaluate_ner_strict(model, loader, dataset, device):
    """严格评估（实体级匹配：类型+token区间完全一致）"""
    model.eval()
    id2tag = dataset.id2tag
    total_tp = 0
    total_fp = 0
    total_fn = 0

    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc="严格评估"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=2)

            # 处理每个样本
            for pred_seq, label_seq in zip(preds.cpu().numpy(), labels.cpu().numpy()):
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
    print("\n=== 实体级严格评估报告（类型+区间完全匹配）===")
    print(f"总TP: {total_tp}, 总FP: {total_fp}, 总FN: {total_fn}")
    print(f"严格Precision: {precision:.4f}")
    print(f"严格Recall: {recall:.4f}")
    print(f"严格micro-F1: {strict_f1:.4f}")

    return strict_f1


# ----------------------
# 10. 宽松评估函数
# ----------------------
def evaluate_ner_lenient(model, loader, dataset, device):
    """宽松评估（实体级匹配：类型一致+token区间有重叠即算匹配）"""
    model.eval()
    id2tag = dataset.id2tag
    total_tp = 0
    total_fp = 0
    total_fn = 0

    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc="宽松评估"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=2)

            # 处理每个样本
            for pred_seq, label_seq in zip(preds.cpu().numpy(), labels.cpu().numpy()):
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
                        # 匹配条件：类型一致 + 区间有重叠
                        if not matched_pred[i] and true_type == pred_type:
                            if not (pred_e < true_s or pred_s > true_e):
                                matched_pred[i] = True
                                is_matched = True
                                matched_count += 1
                                break
                    if not is_matched:
                        total_fn += 1  # 真实实体未被预测

                # 统计FP
                total_fp += len(pred_entities) - sum(matched_pred)
                total_tp += matched_count

    # 计算宽松F1
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    lenient_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # 打印宽松评估结果
    print("\n=== 宽松评估报告（类型一致+区间重叠即匹配）===")
    print(f"总TP: {total_tp}, 总FP: {total_fp}, 总FN: {total_fn}")
    print(f"宽松Precision: {precision:.4f}")
    print(f"宽松Recall: {recall:.4f}")
    print(f"宽松micro-F1: {lenient_f1:.4f}")

    return lenient_f1


# ----------------------
# 11. 测试函数
# ----------------------
def test_model(model, test_loader, test_dataset, device):
    """在测试集上评估模型性能"""
    print("\n=== 在测试集上评估模型性能 ===")

    # 严格F1评估
    test_strict_f1 = evaluate_ner_strict(
        model=model,
        loader=test_loader,
        dataset=test_dataset,
        device=device
    )

    # 宽松F1评估
    test_lenient_f1 = evaluate_ner_lenient(
        model=model,
        loader=test_loader,
        dataset=test_dataset,
        device=device
    )

    print(f"\n测试集评估结果:")
    print(f"实体级严格F1: {test_strict_f1:.4f}")
    print(f"宽松micro-F1: {test_lenient_f1:.4f}")

    return test_strict_f1, test_lenient_f1


# ----------------------
# 12. 预测并保存详细结果
# ----------------------
def predict_and_save_results(model, test_loader, test_dataset, tokenizer, device, output_dir):
    """在测试集上进行预测并保存详细的预测结果"""
    model.eval()
    id2tag = test_dataset.id2tag
    predictions = []

    print("\n=== 开始在测试集上进行预测并保存结果 ===")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm.tqdm(test_loader, desc="测试集预测")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            file_names = batch["file_name"]
            entity_nos = batch["entity_no"]
            start_positions = batch["start_pos"]
            end_positions = batch["end_pos"]

            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=2)

            # 处理每个样本
            for i in range(len(preds)):
                pred_seq = preds[i].cpu().numpy()
                label_seq = labels[i].cpu().numpy()
                file_name = file_names[i]
                entity_no = entity_nos[i]
                start_pos = start_positions[i].item()
                end_pos = end_positions[i].item()

                # 过滤padding标签
                valid_mask = label_seq != -100
                filtered_pred = pred_seq[valid_mask]
                filtered_label = label_seq[valid_mask]

                # 提取原始文本（通过input_ids解码）
                original_text = tokenizer.decode(
                    input_ids[i][valid_mask],
                    skip_special_tokens=True
                )

                # 提取真实实体和预测实体
                true_entities = get_span_entities(filtered_label, id2tag)
                pred_entities = get_span_entities(filtered_pred, id2tag)

                # 对于每个样本，保存详细信息
                # 在span-based NER中，每个样本对应一个实体
                # 获取真实标签（如果有）
                true_label = "O"
                for tag_id in filtered_label:
                    if tag_id != 0:  # 非O标签
                        true_label = id2tag[tag_id]
                        break

                # 获取预测标签
                pred_label = "O"
                for tag_id in filtered_pred:
                    if tag_id != 0:  # 非O标签
                        pred_label = id2tag[tag_id]
                        break

                # 保存预测结果
                result = {
                    "doc_id": file_name,
                    "entity_id": entity_no,
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "start_pos": start_pos,
                    "end_pos": end_pos,
                    "text": original_text,
                    "all_true_entities": true_entities,
                    "all_predicted_entities": pred_entities,
                    "is_correct": true_label == pred_label
                }
                predictions.append(result)

    # 保存预测结果到JSON文件
    predictions_file = os.path.join(output_dir, "test_predictions.json")
    with open(predictions_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    # 保存简洁版本的预测结果到CSV文件，方便人工分析
    csv_file = os.path.join(output_dir, "test_predictions.csv")
    # 创建CSV数据
    csv_data = []
    for pred in predictions:
        csv_data.append({
            "doc_id": pred["doc_id"],
            "entity_id": pred["entity_id"],
            "true_label": pred["true_label"],
            "predicted_label": pred["predicted_label"],
            "start_pos": pred["start_pos"],
            "end_pos": pred["end_pos"],
            "is_correct": pred["is_correct"],
            "text_preview": pred["text"][:100] + ("..." if len(pred["text"]) > 100 else "")
        })

    # 转换为DataFrame并保存
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_file, index=False, encoding="utf-8")

    print(f"\n✅ 预测结果已保存到：")
    print(f"  - 详细JSON格式: {predictions_file}")
    print(f"  - 简洁CSV格式: {csv_file}")
    print(f"  - 共保存 {len(predictions)} 条预测结果")

    return predictions_file, csv_file


# ----------------------
# 13. 主函数
# ----------------------
def main():
    # 解析命令行参数
    args = parse_args()

    # 构建输出目录
    output_dir = os.path.join(args.output_base_dir, f"{args.experiment_name}_experiment")
    os.makedirs(output_dir, exist_ok=True)

    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("="*60)
    print(f"实验配置")
    print("="*60)
    print(f"实验名称: {args.experiment_name}")
    print(f"使用设备: {device}")
    print(f"使用模型: {args.model_name}")
    print(f"输出目录: {output_dir}")
    print(f"最大长度: {args.max_len}")
    print(f"批次大小: {args.batch_size}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.learning_rate}")

    # 加载数据
    print("\n开始加载数据...")
    tokenizer, train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader, _ = load_data(args)
    print(f"标签映射：{train_dataset.tag2id}")

    # 初始化模型、优化器和调度器
    print("\n初始化模型...")
    model, optimizer, scheduler, device = init_model(args, train_dataset, train_loader)

    # 初始化最佳指标
    best_strict_f1 = 0.0
    best_lenient_f1 = 0.0
    best_epoch = 0

    print(f"\n开始训练模型（共{args.epochs}轮）...")

    # 训练循环
    for epoch in range(args.epochs):
        print(f"\n=== Epoch {epoch + 1}/{args.epochs} ===")

        # 训练一轮
        train_loss = train_ner_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device
        )
        print(f"训练损失: {train_loss:.4f}")

        # 验证（同时计算严格F1和宽松F1）
        strict_f1 = evaluate_ner_strict(
            model=model,
            loader=val_loader,
            dataset=val_dataset,
            device=device
        )
        lenient_f1 = evaluate_ner_lenient(
            model=model,
            loader=val_loader,
            dataset=val_dataset,
            device=device
        )

        # 打印当前轮次结果
        print(f"\nEpoch {epoch + 1} 关键指标:")
        print(f"实体级严格F1: {strict_f1:.4f}（最佳: {best_strict_f1:.4f}）")
        print(f"宽松micro-F1: {lenient_f1:.4f}（最佳: {best_lenient_f1:.4f}）")

        # 保存最佳模型（基于严格F1）
        if strict_f1 > best_strict_f1:
            best_strict_f1 = strict_f1
            best_epoch = epoch + 1

            # 保存模型
            model_save_path = os.path.join(output_dir, "best_strict_span_ner_model.pt")
            # 单独保存分词器
            tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))
            torch.save(
                obj={
                    "model_state_dict": model.state_dict(),
                    "tag2id": train_dataset.tag2id,
                    "id2tag": train_dataset.id2tag,
                    "max_len": args.max_len,
                    "epoch": epoch + 1,
                    "strict_f1": strict_f1,
                    "lenient_f1": lenient_f1
                },
                f=model_save_path
            )
            print(f"✅ 保存严格F1最优模型到 {model_save_path}（F1: {best_strict_f1:.4f}）")

        # 也保存宽松F1最优模型
        if lenient_f1 > best_lenient_f1:
            best_lenient_f1 = lenient_f1

            # 保存模型
            model_save_path = os.path.join(output_dir, "best_lenient_span_ner_model.pt")
            # 单独保存分词器
            tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))
            torch.save(
                obj={
                    "model_state_dict": model.state_dict(),
                    "tag2id": train_dataset.tag2id,
                    "id2tag": train_dataset.id2tag,
                    "max_len": args.max_len,
                    "epoch": epoch + 1,
                    "strict_f1": strict_f1,
                    "lenient_f1": lenient_f1
                },
                f=model_save_path
            )
            print(f"✅ 保存宽松F1最优模型到 {model_save_path}（F1: {best_lenient_f1:.4f}）")

    # 训练完成总结
    print(f"\n=== 训练完全结束 ===")
    print(f"最终最佳实体级严格F1: {best_strict_f1:.4f}（在第{best_epoch}轮）")
    print(f"最终最佳宽松micro-F1: {best_lenient_f1:.4f}")

    # 加载最佳模型并在测试集上评估
    print(f"\n加载最佳模型并在测试集上评估...")
    best_model_path = os.path.join(output_dir, "best_strict_span_ner_model.pt")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint["model_state_dict"])

    # 在测试集上评估
    test_strict_f1, test_lenient_f1 = test_model(
        model=model,
        test_loader=test_loader,
        test_dataset=test_dataset,
        device=device
    )

    # 记录测试结果
    with open(os.path.join(output_dir, "test_results.txt"), "w") as f:
        f.write(f"实验名称: {args.experiment_name}\n")
        f.write(f"数据集描述: 中英文混合NER数据集（augmented_original）\n")
        f.write(f"测试集评估结果:\n")
        f.write(f"实体级严格F1: {test_strict_f1:.4f}\n")
        f.write(f"宽松micro-F1: {test_lenient_f1:.4f}\n")
        f.write(f"最佳模型路径: {best_model_path}\n")
        f.write(f"最佳模型训练轮数: {checkpoint['epoch']}\n")

    print(f"\n测试结果已保存到 {os.path.join(output_dir, 'test_results.txt')}")

    # 在测试集上进行预测并保存详细结果
    print(f"\n在测试集上进行预测并保存详细结果...")
    json_file, csv_file = predict_and_save_results(
        model=model,
        test_loader=test_loader,
        test_dataset=test_dataset,
        tokenizer=tokenizer,
        device=device,
        output_dir=output_dir
    )

    print(f"\n{'='*60}")
    print(f"NER模型训练完成！")
    print(f"{'='*60}")
    print(f"\n输出文件位置：{output_dir}")
    print(f"- 最佳严格F1模型: best_strict_span_ner_model.pt")
    print(f"- 最佳宽松F1模型: best_lenient_span_ner_model.pt")
    print(f"- 测试结果: test_results.txt")
    print(f"- 预测结果: test_predictions.json, test_predictions.csv")


if __name__ == "__main__":
    main()
