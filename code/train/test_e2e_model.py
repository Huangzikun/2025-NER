#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端实体识别和关系抽取模型测试脚本
用于验证train_e2e_bert.py的基本功能是否正常
"""
import os
import sys
import torch
import numpy as np
import pandas as pd
from transformers import BertTokenizer

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从train_e2e_bert.py导入必要的类和函数
from train.train_e2e_bert import E2EDataset, E2EBertModel, Config

# 配置参数
def test_config():
    """测试配置参数是否正确设置"""
    print("=== 测试配置参数 ===")
    config = Config()
    print(f"设备: {config.DEVICE}")
    print(f"基础模型: {config.BASE_MODEL}")
    print(f"输出目录: {config.OUTPUT_DIR}")
    print(f"NER数据路径: {config.NER_DATA_PATH}")
    print(f"RE数据路径: {config.RE_DATA_PATH}")
    print(f"批次大小: {config.BATCH_SIZE}")
    print(f"学习率: {config.LEARNING_RATE}")
    print(f"训练轮数: {config.EPOCHS}")
    print(f"NER权重: {config.NER_WEIGHT}")
    print(f"RE权重: {config.RE_WEIGHT}")
    return config

# 测试数据集创建
def test_dataset_creation(config):
    """测试数据集创建功能"""
    print("\n=== 测试数据集创建 ===")
    
    # 创建示例NER数据
    ner_data = pd.DataFrame({
        "file_name": ["doc_1", "doc_1", "doc_2"],
        "entity_no": ["T1", "T2", "T1"],
        "start_pos": [10, 50, 20],
        "end_pos": [20, 60, 30],
        "label": ["PROBLEM", "TREATMENT", "TEST"]
    })
    
    # 创建示例RE数据
    re_data = pd.DataFrame({
        "doc_id": ["doc_1", "doc_2"],
        "relation_id": ["R1", "R2"],
        "entity1_id": ["T1", "T1"],
        "entity1_text": ["头痛", "血液检查"],
        "entity2_id": ["T2", "T2"],
        "entity2_text": ["阿司匹林", "高血压"],
        "relation_label": ["TrIP", "TeRP"]
    })
    
    # 创建示例文档文本
    docs = {
        "doc_1": "患者抱怨头痛，医生开了阿司匹林。患者需要休息并多喝水。",
        "doc_2": "血液检查显示患者有高血压，需要进一步治疗。"
    }
    
    # 加载tokenizer
    tokenizer = BertTokenizer.from_pretrained(config.BASE_MODEL)
    
    # 创建数据集
    dataset = E2EDataset(
        ner_data=ner_data,
        re_data=re_data,
        tokenizer=tokenizer,
        ner_max_len=config.NER_MAX_LEN,
        re_max_len=config.RE_MAX_LEN,
        docs=docs
    )
    
    print(f"创建的数据集大小: {len(dataset)}")
    print(f"NER标签映射: {dataset.ner_tag2id}")
    print(f"RE标签映射: {dataset.re_tag2id}")
    
    # 测试获取单个样本
    sample = dataset[0]
    print(f"样本包含的键: {list(sample.keys())}")
    print(f"NER输入ID形状: {sample['ner_input_ids'].shape}")
    print(f"RE输入ID形状: {sample['re_input_ids'].shape}")
    
    return dataset, tokenizer

# 测试模型初始化
def test_model_initialization(config, dataset):
    """测试模型初始化功能"""
    print("\n=== 测试模型初始化 ===")
    
    # 初始化模型
    model = E2EBertModel(
        base_model=config.BASE_MODEL,
        ner_num_labels=len(dataset.ner_tag2id),
        re_num_labels=len(dataset.re_tag2id)
    ).to(config.DEVICE)
    
    print(f"模型架构: {model.__class__.__name__}")
    print(f"模型设备: {next(model.parameters()).device}")
    
    # 测试模型前向传播
    # 创建示例输入
    ner_input_ids = torch.randint(0, 30522, (2, config.NER_MAX_LEN)).to(config.DEVICE)
    ner_attention_mask = torch.ones((2, config.NER_MAX_LEN)).to(config.DEVICE)
    re_input_ids = torch.randint(0, 30522, (2, config.RE_MAX_LEN)).to(config.DEVICE)
    re_attention_mask = torch.ones((2, config.RE_MAX_LEN)).to(config.DEVICE)
    
    # 前向传播
    with torch.no_grad():
        ner_outputs, re_outputs = model(
            ner_input_ids=ner_input_ids,
            ner_attention_mask=ner_attention_mask,
            re_input_ids=re_input_ids,
            re_attention_mask=re_attention_mask
        )
    
    print(f"NER输出形状: {ner_outputs.shape}")
    print(f"RE输出形状: {re_outputs.shape}")
    
    return model

# 创建示例数据文件
def create_sample_data_files(config):
    """创建示例数据文件，用于完整测试"""
    print("\n=== 创建示例数据文件 ===")
    
    # 确保数据目录存在
    data_dir = os.path.dirname(config.NER_DATA_PATH)
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    # 创建示例NER数据
    ner_data = pd.DataFrame({
        "file_name": ["doc_1", "doc_1", "doc_2", "doc_2", "doc_3"],
        "entity_no": ["T1", "T2", "T1", "T2", "T1"],
        "start_pos": [10, 50, 20, 60, 30],
        "end_pos": [20, 60, 30, 70, 40],
        "label": ["PROBLEM", "TREATMENT", "TEST", "PROBLEM", "TREATMENT"]
    })
    ner_data.to_csv(config.NER_DATA_PATH, index=False, encoding='utf-8')
    print(f"已创建示例NER数据: {config.NER_DATA_PATH}")
    
    # 创建示例RE数据
    re_data = pd.DataFrame({
        "doc_id": ["doc_1", "doc_2", "doc_3"],
        "relation_id": ["R1", "R2", "R3"],
        "entity1_id": ["T1", "T1", "T1"],
        "entity1_text": ["头痛", "血液检查", "药物A"],
        "entity2_id": ["T2", "T2", "T2"],
        "entity2_text": ["阿司匹林", "高血压", "症状B"],
        "relation_label": ["TrIP", "TeRP", "TrWP"]
    })
    re_data.to_csv(config.RE_DATA_PATH, index=False, encoding='utf-8')
    print(f"已创建示例RE数据: {config.RE_DATA_PATH}")
    
    # 创建示例文档文本
    docs = {
        "doc_1": "患者抱怨头痛，医生开了阿司匹林。患者需要休息并多喝水。",
        "doc_2": "血液检查显示患者有高血压，需要进一步治疗。",
        "doc_3": "医生建议使用药物A来缓解症状B。"
    }
    
    # 确保文档目录存在
    docs_dir = os.path.dirname(config.DOCS_PATH)
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)
    
    # 保存文档文本
    import json
    with open(config.DOCS_PATH, 'w', encoding='utf-8') as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"已创建示例文档文本: {config.DOCS_PATH}")

# 主函数
if __name__ == "__main__":
    print("开始测试端到端实体识别和关系抽取模型...")
    
    try:
        # 测试配置参数
        config = test_config()
        
        # 创建示例数据文件
        create_sample_data_files(config)
        
        # 测试数据集创建
        dataset, tokenizer = test_dataset_creation(config)
        
        # 测试模型初始化
        model = test_model_initialization(config, dataset)
        
        print("\n=== 测试完成 ===")
        print("端到端实体识别和关系抽取模型的基本功能测试通过！")
        print(f"\n接下来可以运行以下命令开始完整训练：")
        print(f"cd {os.path.dirname(os.path.abspath(__file__))}")
        print(f"python3 train_e2e_bert.py")
        
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)