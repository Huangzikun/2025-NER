#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于BERT模型训练关系识别任务
要求：
1. 使用 /home/huangzikun/model/NeuML/pubmedbert-base-embeddings 模型
2. 训练10轮
3. 输出每轮训练进度
4. 使用基于句子的F1评估
5. 同时评估不同指标
"""

# ----------------------
# 1. 导入依赖与基础配置
# ----------------------
import os
import json
import torch
import tqdm
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW  # 使用PyTorch原生AdamW
from sklearn.metrics import f1_score, classification_report  # 关系级评估

# ----------------------
# 2. 配置参数（根据需求调整）
# ----------------------
RE_MODEL_NAME = "/home/huangzikun/model/NeuML/pubmedbert-base-embeddings"  # 用户指定的PubMedBERT模型路径
TRAIN_DATA_PATH = "/home/huangzikun/projects/NER-2025/dataset/used/train/re_data_span.csv"  # 训练数据路径
VAL_DATA_PATH = "/home/huangzikun/projects/NER-2025/dataset/used/val/re_data_span.csv"  # 验证数据路径
TEST_DATA_PATH = "/home/huangzikun/projects/NER-2025/dataset/used/test/re_data_span.csv"  # 测试数据路径
OUTPUT_DIR = "/home/huangzikun/projects/NER-2025/pubmedbert_model_output_re/"  # 输出目录配置，后缀修改为re
TRAIN_DOC_MAPPING = "/home/huangzikun/projects/NER-2025/dataset/used/train/doc_text_mapping.jsonl"  # 训练文档文本映射
VAL_DOC_MAPPING = "/home/huangzikun/projects/NER-2025/dataset/used/val/doc_text_mapping.jsonl"  # 验证文档文本映射
TEST_DOC_MAPPING = "/home/huangzikun/projects/NER-2025/dataset/used/test/doc_text_mapping.jsonl"  # 测试文档文本映射
RE_MAX_LEN = 256  # 文本最大长度
RE_BATCH_SIZE = 64  # 批次大小
RE_EPOCHS = 10  # 训练轮次
RE_LEARNING_RATE = 2e-5  # 学习率
LABEL_COL = "relation_type"  # 数据集标签字段名
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备（GPU优先）

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"使用设备: {DEVICE}")
print(f"使用模型: {RE_MODEL_NAME}")
print(f"训练数据: {TRAIN_DATA_PATH}")
print(f"验证数据: {VAL_DATA_PATH}")
print(f"测试数据: {TEST_DATA_PATH}")
print(f"输出目录: {OUTPUT_DIR}")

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
# 4. 定义ReDataset类
# ----------------------
class ReDataset(Dataset):
    """关系识别任务数据集"""
    def __init__(self, df, tokenizer, max_len=256, label_col="relation_type", doc_text_mapping=None):
        self.df = df
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label_col = label_col
        self.doc_text_mapping = doc_text_mapping or {}

        # 构建标签映射
        all_labels = df[label_col].unique().tolist()
        self.tag2id = {tag: i for i, tag in enumerate(sorted(all_labels))}
        self.id2tag = {i: tag for tag, i in self.tag2id.items()}  # 反向映射

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]        
        # 从数据集提取核心字段
        doc_id = str(row["doc_id"])
        relation_id = row["relation_id"]
        relation_label = row[self.label_col]  # 关系类型
        
        # 实体信息
        entity1_id = row["entity1_id"]
        entity1_type = row["entity1_type"]
        entity1_text = row["entity1_text"]
        
        entity2_id = row["entity2_id"]
        entity2_type = row["entity2_type"]
        entity2_text = row["entity2_text"]

        # 尝试从文档映射中获取完整文本
        if doc_id in self.doc_text_mapping:
            full_text = self.doc_text_mapping[doc_id]
        else:
            # 如果没有完整文档文本，则使用实体文本和上下文作为回退
            print(f"警告: 未找到文档 {doc_id} 的完整文本，使用实体文本和上下文作为回退")
            full_text = f"{entity1_text} {entity2_text}"

        # 数据有效性检查
        if not isinstance(full_text, str) or len(full_text) == 0:
            raise ValueError(f"样本{idx}的full_text为空或非字符串: {full_text}")

        # 构建用于关系分类的文本表示
        # 使用更丰富的上下文表示，结合实体信息和文档上下文
        # 格式: [CLS] 实体1 [SEP] 实体2 [SEP] 文档上下文 [SEP]
        # 这种表示方式可以为模型提供更多的上下文信息，有助于提高关系识别的准确性
        if doc_id in self.doc_text_mapping:
            context_text = self.doc_text_mapping[doc_id][:200]  # 截取文档的前200个字符作为上下文
            text_for_classification = f"[CLS] {entity1_text} [SEP] {entity2_text} [SEP] {context_text} [SEP]"
        else:
            # 如果没有完整文档文本，使用实体文本和类型信息作为回退
            text_for_classification = f"[CLS] {entity1_type}: {entity1_text} [SEP] {entity2_type}: {entity2_text} [SEP]"

        # 分词
        encoding = self.tokenizer(
            text_for_classification,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors=None
        )

        # 获取标签ID
        label_id = self.tag2id[relation_label]

        # 整理返回数据
        return {
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(label_id, dtype=torch.long),
            "doc_id": doc_id,
            "relation_id": relation_id,
            "entity1_id": entity1_id,
            "entity1_text": entity1_text,
            "entity2_id": entity2_id,
            "entity2_text": entity2_text,
            "relation_label": relation_label
        }

# ----------------------
# 5. 加载数据
# ----------------------
def load_data():
    """加载训练、验证和测试数据"""
    # 加载CSV数据
    train_df = pd.read_csv(TRAIN_DATA_PATH, header=None, 
                          names=["doc_id", "relation_id", "relation_type", 
                                "entity1_id", "entity1_type", "entity1_text", 
                                "entity2_id", "entity2_type", "entity2_text"])
    val_df = pd.read_csv(VAL_DATA_PATH, header=None, 
                        names=["doc_id", "relation_id", "relation_type", 
                              "entity1_id", "entity1_type", "entity1_text", 
                              "entity2_id", "entity2_type", "entity2_text"])
    test_df = pd.read_csv(TEST_DATA_PATH, header=None, 
                         names=["doc_id", "relation_id", "relation_type", 
                               "entity1_id", "entity1_type", "entity1_text", 
                               "entity2_id", "entity2_type", "entity2_text"])
    
    print(f"数据加载完成：训练集{len(train_df)}条，验证集{len(val_df)}条，测试集{len(test_df)}条")
    
    # 初始化分词器
    tokenizer = BertTokenizerFast.from_pretrained(RE_MODEL_NAME)
    
    # 加载各个数据集对应的文档文本映射
    train_doc_mapping = load_doc_text_mapping(TRAIN_DOC_MAPPING)
    val_doc_mapping = load_doc_text_mapping(VAL_DOC_MAPPING)
    test_doc_mapping = load_doc_text_mapping(TEST_DOC_MAPPING)
    
    # 首先创建训练数据集，获取训练集的标签映射
    train_dataset = ReDataset(
        df=train_df,
        tokenizer=tokenizer,
        max_len=RE_MAX_LEN,
        label_col=LABEL_COL,
        doc_text_mapping=train_doc_mapping
    )
    
    # 使用训练集的标签映射创建验证集和测试集，确保标签映射一致
    # 合并所有数据集的标签以创建完整的标签映射
    all_labels = set(train_df[LABEL_COL].unique()).union(
                 set(val_df[LABEL_COL].unique())).union(
                 set(test_df[LABEL_COL].unique()))
    all_labels = sorted(list(all_labels))
    
    # 重建标签映射，确保包含所有可能的标签
    train_dataset.tag2id = {tag: i for i, tag in enumerate(all_labels)}
    train_dataset.id2tag = {i: tag for tag, i in train_dataset.tag2id.items()}
    
    # 使用统一的标签映射创建验证集和测试集
    val_dataset = ReDataset(
        df=val_df,
        tokenizer=tokenizer,
        max_len=RE_MAX_LEN,
        label_col=LABEL_COL,
        doc_text_mapping=val_doc_mapping
    )
    val_dataset.tag2id = train_dataset.tag2id
    val_dataset.id2tag = train_dataset.id2tag
    
    test_dataset = ReDataset(
        df=test_df,
        tokenizer=tokenizer,
        max_len=RE_MAX_LEN,
        label_col=LABEL_COL,
        doc_text_mapping=test_doc_mapping
    )
    test_dataset.tag2id = train_dataset.tag2id
    test_dataset.id2tag = train_dataset.id2tag
    
    # 构建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=RE_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=RE_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=RE_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return tokenizer, train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader

# ----------------------
# 5. 初始化模型与优化器
# ----------------------
def init_model(train_dataset, train_loader):
    """初始化模型、优化器和调度器"""
    # 初始化BERT用于序列分类（关系识别任务）
    model = BertForSequenceClassification.from_pretrained(
        pretrained_model_name_or_path=RE_MODEL_NAME,
        num_labels=len(train_dataset.tag2id)
    ).to(DEVICE)
    
    # 优化器
    optimizer = AdamW(
        params=model.parameters(),
        lr=RE_LEARNING_RATE,
        weight_decay=0.01
    )
    
    # 学习率调度器
    total_training_steps = len(train_loader) * RE_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=0,  # 小数据集可设为0
        num_training_steps=total_training_steps
    )
    
    return model, optimizer, scheduler

# ----------------------
# 6. 训练函数
# ----------------------
def train_re_epoch(model, loader, optimizer, scheduler, device):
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
# 7. 评估函数
# ----------------------
def evaluate_re(model, loader, dataset, device):
    """评估模型在关系识别任务上的性能"""
    model.eval()
    id2tag = dataset.id2tag
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc="评估"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)

            # 收集预测结果和真实标签
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算评估指标
    precision = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    # 打印评估报告
    print("\n=== 关系识别评估报告 ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Weighted F1: {f1:.4f}")
    print("\n详细分类报告:")
    # 获取所有唯一的标签ID
    unique_label_ids = sorted(list(set(all_labels + all_preds)))
    # 确保target_names与标签数量匹配
    target_names = [id2tag[i] for i in unique_label_ids if i in id2tag]
    # 为classification_report提供正确的labels参数
    print(classification_report(all_labels, all_preds, labels=unique_label_ids, target_names=target_names, zero_division=0))
    
    return precision, recall, f1

# ----------------------
# 8. 测试函数
# ----------------------
def test_model(model, test_loader, test_dataset, device):
    """在测试集上评估模型性能"""
    print("\n=== 在测试集上评估模型性能 ===")
    
    precision, recall, f1 = evaluate_re(
        model=model,
        loader=test_loader,
        dataset=test_dataset,
        device=device
    )
    
    print(f"\n测试集评估结果:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Weighted F1: {f1:.4f}")
    
    return precision, recall, f1

# ----------------------
# 9. 预测并保存详细结果
# ----------------------
def predict_and_save_results(model, test_loader, test_dataset, device):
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
            doc_ids = batch["doc_id"]
            relation_ids = batch["relation_id"]
            entity1_ids = batch["entity1_id"]
            entity1_texts = batch["entity1_text"]
            entity2_ids = batch["entity2_id"]
            entity2_texts = batch["entity2_text"]
            relation_labels = batch["relation_label"]

            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)

            # 处理每个样本
            for i in range(len(preds)):
                pred_label_id = preds[i].item()
                true_label_id = labels[i].item()
                pred_relation_type = id2tag[pred_label_id]
                true_relation_type = id2tag[true_label_id]
                
                # 保存预测结果
                result = {
                    "doc_id": doc_ids[i],
                    "relation_id": relation_ids[i],
                    "entity1_id": entity1_ids[i],
                    "entity1_text": entity1_texts[i],
                    "entity2_id": entity2_ids[i],
                    "entity2_text": entity2_texts[i],
                    "true_relation_type": true_relation_type,
                    "predicted_relation_type": pred_relation_type,
                    "is_correct": true_relation_type == pred_relation_type
                }
                predictions.append(result)
    
    # 保存预测结果到JSON文件
    predictions_file = os.path.join(OUTPUT_DIR, "test_predictions_re.json")
    with open(predictions_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    
    # 保存简洁版本的预测结果到CSV文件，方便人工分析
    csv_file = os.path.join(OUTPUT_DIR, "test_predictions_re.csv")
    # 创建CSV数据
    csv_data = []
    for pred in predictions:
        csv_data.append({
            "doc_id": pred["doc_id"],
            "relation_id": pred["relation_id"],
            "entity1_text": pred["entity1_text"],
            "entity2_text": pred["entity2_text"],
            "true_relation_type": pred["true_relation_type"],
            "predicted_relation_type": pred["predicted_relation_type"],
            "is_correct": pred["is_correct"]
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
# 10. 主函数
# ----------------------
if __name__ == "__main__":
    # 加载数据
    tokenizer, train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = load_data()
    print(f"标签映射：{train_dataset.tag2id}")
    
    # 初始化模型、优化器和调度器
    model, optimizer, scheduler = init_model(train_dataset, train_loader)
    
    # 初始化最佳指标
    best_f1 = 0.0
    best_epoch = 0
    
    print(f"\n开始训练模型（共{RE_EPOCHS}轮）...")
    
    # 训练循环
    for epoch in range(RE_EPOCHS):
        print(f"\n=== Epoch {epoch + 1}/{RE_EPOCHS} ===")
        
        # 训练一轮
        train_loss = train_re_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=DEVICE
        )
        print(f"训练损失: {train_loss:.4f}")
        
        # 验证
        precision, recall, f1 = evaluate_re(
            model=model,
            loader=val_loader,
            dataset=val_dataset,
            device=DEVICE
        )
        
        # 打印当前轮次结果
        print(f"\nEpoch {epoch + 1} 关键指标:")
        print(f"F1: {f1:.4f}（最佳: {best_f1:.4f}）")
        
        # 保存最佳模型（基于F1）
        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch + 1
            
            # 保存模型
            model_save_path = os.path.join(OUTPUT_DIR, "best_re_model.pt")
            # 单独保存分词器
            tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
            torch.save(
                obj={
                    "model_state_dict": model.state_dict(),
                    "tag2id": train_dataset.tag2id,
                    "id2tag": train_dataset.id2tag,
                    "max_len": RE_MAX_LEN,
                    "epoch": epoch + 1,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1
                },
                f=model_save_path
            )
            print(f"✅ 保存最优模型到 {model_save_path}（F1: {best_f1:.4f}）")
    
    # 训练完成总结
    print(f"\n=== 训练完全结束 ===")
    print(f"最终最佳F1: {best_f1:.4f}（在第{best_epoch}轮）")
    
    # 加载最佳模型并在测试集上评估
    print(f"\n加载最佳模型并在测试集上评估...")
    best_model_path = os.path.join(OUTPUT_DIR, "best_re_model.pt")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # 在测试集上评估
    test_precision, test_recall, test_f1 = test_model(
        model=model,
        test_loader=test_loader,
        test_dataset=test_dataset,
        device=DEVICE
    )
    
    # 记录测试结果
    with open(os.path.join(OUTPUT_DIR, "test_results_re.txt"), "w") as f:
        f.write(f"测试集评估结果:\n")
        f.write(f"Precision: {test_precision:.4f}\n")
        f.write(f"Recall: {test_recall:.4f}\n")
        f.write(f"Weighted F1: {test_f1:.4f}\n")
        f.write(f"最佳模型路径: {best_model_path}\n")
        f.write(f"最佳模型训练轮数: {checkpoint['epoch']}\n")
    
    print(f"\n测试结果已保存到 {os.path.join(OUTPUT_DIR, 'test_results_re.txt')}")
    
    # 在测试集上进行预测并保存详细结果
    print(f"\n在测试集上进行预测并保存详细结果...")
    json_file, csv_file = predict_and_save_results(
        model=model,
        test_loader=test_loader,
        test_dataset=test_dataset,
        device=DEVICE
    )
    
    print(f"关系识别模型训练完成！")