#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
预处理中文NER数据集的脚本
将JSONL格式的中文标注数据转换为SPAN标注格式
支持中文实体类型到英文的映射
实现70%-15%-15%的数据分割
"""

import os
import json
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split

# 配置参数
MAX_LEN = 256  # 与训练代码中的NER_MAX_LEN保持一致
CONTEXT_WINDOW = 100  # 实体前后的上下文窗口大小（字符）
RANDOM_STATE = 42  # 随机种子，确保可重复性

# 实体类型映射：需要映射为英文的实体
ENTITY_TYPE_MAPPING = {
    "药物": "Drug",
    "用药原因": "Reason",
    "频率": "Frequency",
    "给药方式": "Route",
    "治疗持续时间": "Duration",
    "ADE": "ADE"
}

# 保留中文标签的实体（不进行英文映射）
KEEP_CHINESE_LABELS = {"剂量"}

# 所有需要保留的实体类型
KEEP_ENTITY_TYPES = set(ENTITY_TYPE_MAPPING.keys()) | KEEP_CHINESE_LABELS


def load_jsonl_data(file_path: str) -> List[Dict]:
    """
    加载JSONL格式的数据

    Args:
        file_path: JSONL文件路径

    Returns:
        数据列表，每个元素是一个字典
    """
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data_item = json.loads(line)
                    data.append(data_item)
                except json.JSONDecodeError as e:
                    print(f"解析JSON行时出错: {line[:50]}..., 错误: {e}")
                    continue
    except Exception as e:
        print(f"读取文件时出错: {file_path}, 错误: {e}")
    return data


def load_existing_ner_csv(csv_path: str) -> List[Dict]:
    """
    加载已有的NER CSV格式的数据（英文数据集）
    只保留在KEEP_ENTITY_TYPES中声明的实体类型

    Args:
        csv_path: CSV文件路径

    Returns:
        NER数据列表，每个元素是一个字典
    """
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')

        # 定义要保留的实体类型（包括英文和中文）
        allowed_types = set(ENTITY_TYPE_MAPPING.values()) | KEEP_CHINESE_LABELS

        # 过滤掉不在允许列表中的实体
        filtered_df = df[df['type'].isin(allowed_types)]

        filtered_count = len(df) - len(filtered_df)
        if filtered_count > 0:
            print(f"    过滤掉 {filtered_count} 个不在保留列表中的实体")

        return filtered_df.to_dict('records')
    except Exception as e:
        print(f"读取CSV文件时出错: {csv_path}, 错误: {e}")
        return []


def load_existing_doc_mapping(jsonl_path: str) -> Dict[str, str]:
    """
    加载已有的文档文本映射

    Args:
        jsonl_path: JSONL文件路径

    Returns:
        文档ID到文档文本的映射字典
    """
    doc_mapping = {}
    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    mapping = json.loads(line)
                    doc_id = mapping.get('doc_id', '')
                    text = mapping.get('text', '')
                    if doc_id and text:
                        doc_mapping[doc_id] = text
                except json.JSONDecodeError as e:
                    print(f"解析JSON行时出错: {line[:50]}..., 错误: {e}")
                    continue
    except Exception as e:
        print(f"读取文件时出错: {jsonl_path}, 错误: {e}")
    return doc_mapping


def map_entity_type(chinese_type: str) -> str:
    """
    映射实体类型：需要映射的返回英文，保留中文的返回原样

    Args:
        chinese_type: 中文实体类型

    Returns:
        映射后的实体类型，如果不保留则返回None
    """
    if chinese_type in ENTITY_TYPE_MAPPING:
        return ENTITY_TYPE_MAPPING[chinese_type]
    elif chinese_type in KEEP_CHINESE_LABELS:
        return chinese_type  # 保持中文
    else:
        return None  # 忽略该实体


def should_keep_entity(chinese_type: str) -> bool:
    """判断是否保留该实体"""
    return chinese_type in KEEP_ENTITY_TYPES


def extract_context_window(text: str, start_pos: int, end_pos: int, window_size: int = 100) -> Tuple[str, int, int]:
    """
    提取实体的上下文窗口，确保窗口大小不超过MAX_LEN

    Args:
        text: 完整文本
        start_pos: 实体起始位置
        end_pos: 实体结束位置
        window_size: 实体前后的上下文窗口大小

    Returns:
        元组，包含上下文窗口文本、调整后的起始位置和结束位置
    """
    # 计算上下文窗口的起始和结束位置
    context_start = max(0, start_pos - window_size)
    context_end = min(len(text), end_pos + window_size)

    # 计算上下文窗口的大小
    context_length = context_end - context_start

    # 如果上下文窗口超过MAX_LEN，则需要调整
    if context_length > MAX_LEN:
        # 计算需要缩减的量
        excess = context_length - MAX_LEN

        # 优先从两端缩减，但尽量保持实体在中间位置
        left_excess = min(excess // 2, start_pos - context_start)
        right_excess = excess - left_excess

        # 调整上下文窗口
        context_start += left_excess
        context_end -= right_excess

    # 提取上下文窗口文本
    context_text = text[context_start:context_end]

    # 调整实体在上下文窗口中的位置
    adjusted_start = start_pos - context_start
    adjusted_end = end_pos - context_start

    return context_text, adjusted_start, adjusted_end


def process_data_item(data_item: Dict) -> Tuple[List[Dict], Dict]:
    """
    处理单个数据项，提取实体信息

    Args:
        data_item: 包含id, text, entities的数据字典

    Returns:
        元组，包含实体列表和文档文本映射
    """
    doc_id = str(data_item.get('id', ''))
    text = data_item.get('text', '')
    entities = data_item.get('entities', [])

    ner_data = []

    # 处理每个实体
    for entity in entities:
        entity_id = entity.get('id', '')
        chinese_type = entity.get('label', '')
        start_offset = entity.get('start_offset', 0)
        end_offset = entity.get('end_offset', 0)

        # 映射实体类型
        mapped_type = map_entity_type(chinese_type)

        # 跳过被忽略的实体
        if mapped_type is None:
            continue

        # 确保位置有效
        if start_offset < 0:
            start_offset = 0
        if end_offset > len(text):
            end_offset = len(text)
        if start_offset >= end_offset:
            print(f"警告: 文档 {doc_id} 的实体 {entity_id} 位置无效，跳过")
            continue

        # 提取实体文本
        entity_text = text[start_offset:end_offset]

        # 提取上下文窗口
        context_text, adjusted_start, adjusted_end = extract_context_window(
            text, start_offset, end_offset, window_size=CONTEXT_WINDOW
        )

        ner_data.append({
            'doc_id': doc_id,
            'entity_id': entity_id,
            'type': mapped_type,
            'start_pos': adjusted_start,
            'end_pos': adjusted_end,
            'text': entity_text,
            'context_text': context_text
        })

    # 创建文档文本映射
    doc_text_mapping = {'doc_id': doc_id, 'text': text}

    return ner_data, doc_text_mapping


def split_data(data_list: List[Dict], train_ratio: float = 0.7,
               val_ratio: float = 0.15, test_ratio: float = 0.15,
               random_state: int = 42) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    将数据分割为训练集、验证集和测试集

    Args:
        data_list: 数据列表
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        random_state: 随机种子

    Returns:
        元组，包含训练集、验证集和测试集
    """
    # 检查比例总和
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
        raise ValueError(f"比例总和必须为1.0，当前为{train_ratio + val_ratio + test_ratio}")

    # 先分割出测试集
    train_val_data, test_data = train_test_split(
        data_list,
        test_size=test_ratio,
        random_state=random_state
    )

    # 再从train_val中分割出训练集和验证集
    # 计算验证集在train_val中的比例
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)

    train_data, val_data = train_test_split(
        train_val_data,
        test_size=val_ratio_adjusted,
        random_state=random_state
    )

    return train_data, val_data, test_data


def save_split_data(data_subset: List[Dict], output_dir: str, split_name: str,
                    existing_ner_data: List[Dict] = None,
                    existing_doc_mapping: Dict[str, str] = None) -> None:
    """
    保存分割后的数据，并与已有数据合并

    Args:
        data_subset: 新数据的列表
        output_dir: 输出目录
        split_name: 分割名称（train/val/test）
        existing_ner_data: 已有的英文NER数据列表
        existing_doc_mapping: 已有的文档ID到文本的映射
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 初始化列表
    all_ner_data = []
    doc_text_mapping_list = []

    # 处理每个数据项（中文数据）
    for data_item in data_subset:
        ner_data, doc_text_mapping = process_data_item(data_item)
        all_ner_data.extend(ner_data)
        doc_text_mapping_list.append(doc_text_mapping)

    # 如果有已有的英文数据，合并进来
    if existing_ner_data:
        print(f"\n  合并已有英文数据: {len(existing_ner_data)} 个实体")
        all_ner_data.extend(existing_ner_data)

        # 将已有的doc_mapping转换为列表格式
        if existing_doc_mapping:
            for doc_id, text in existing_doc_mapping.items():
                doc_text_mapping_list.append({'doc_id': doc_id, 'text': text})

    # 保存CSV数据
    ner_df = pd.DataFrame(all_ner_data)
    ner_output_path = os.path.join(output_dir, 'ner_data_span.csv')
    ner_df.to_csv(ner_output_path, index=False, encoding='utf-8')

    # 保存文档文本映射
    doc_text_output_path = os.path.join(output_dir, 'doc_text_mapping.jsonl')
    with open(doc_text_output_path, 'w', encoding='utf-8') as f:
        for mapping in doc_text_mapping_list:
            json.dump(mapping, f, ensure_ascii=False)
            f.write('\n')

    # 打印统计信息
    print(f"\n{split_name.upper()} 数据处理完成:")
    print(f"  - 文档数量: {len(doc_text_mapping_list)}")
    print(f"  - 实体数量: {len(ner_df)}")
    print(f"  - 输出文件: {ner_output_path}")
    print(f"  - 映射文件: {doc_text_output_path}")

    # 打印实体类型分布
    if not ner_df.empty:
        print(f"\n  实体类型分布:")
        entity_type_counts = ner_df['type'].value_counts()
        for entity_type, count in entity_type_counts.items():
            print(f"    {entity_type}: {count}")


def process_dataset(input_file: str, output_base_dir: str, dataset_name: str,
                   english_base_dir: str = None) -> None:
    """
    处理单个数据集，并与英文数据集合并

    Args:
        input_file: 输入JSONL文件路径
        output_base_dir: 输出基础目录
        dataset_name: 数据集名称（如'all_original'或'augmented_original'）
        english_base_dir: 英文数据集的基础目录路径
    """
    print(f"\n{'='*60}")
    print(f"开始处理数据集: {dataset_name}")
    print(f"{'='*60}")

    # 加载中文数据
    print(f"\n正在加载数据: {input_file}")
    data_list = load_jsonl_data(input_file)
    print(f"找到 {len(data_list)} 条数据")

    if len(data_list) == 0:
        print(f"警告: {input_file} 中没有数据，跳过该数据集")
        return

    # 分割数据
    print(f"\n正在分割数据 (70% 训练集, 15% 验证集, 15% 测试集)...")
    train_data, val_data, test_data = split_data(
        data_list,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_state=RANDOM_STATE
    )

    print(f"  - 训练集: {len(train_data)} 条")
    print(f"  - 验证集: {len(val_data)} 条")
    print(f"  - 测试集: {len(test_data)} 条")

    # 保存各分割数据，并合并英文数据
    for split_name, data_subset in [('train', train_data), ('val', val_data), ('test', test_data)]:
        output_dir = os.path.join(output_base_dir, dataset_name, split_name)

        # 加载对应的英文数据
        existing_ner = None
        existing_doc_map = None
        if english_base_dir:
            english_ner_path = os.path.join(english_base_dir, split_name, 'ner_data_span.csv')
            english_doc_path = os.path.join(english_base_dir, split_name, 'doc_text_mapping.jsonl')

            if os.path.exists(english_ner_path):
                print(f"\n  加载已有英文数据: {english_ner_path}")
                existing_ner = load_existing_ner_csv(english_ner_path)
                print(f"    找到 {len(existing_ner)} 个实体")

            if os.path.exists(english_doc_path):
                existing_doc_map = load_existing_doc_mapping(english_doc_path)
                print(f"    找到 {len(existing_doc_map)} 个文档")

        save_split_data(
            data_subset,
            output_dir,
            split_name,
            existing_ner_data=existing_ner,
            existing_doc_mapping=existing_doc_map
        )


def main():
    """主函数"""
    # 配置路径
    BASE_DIR = '/home/huangzikun/projects/NER-2025'
    INPUT_DIR = os.path.join(BASE_DIR, 'dataset/unused/local_train')
    OUTPUT_BASE_DIR = os.path.join(BASE_DIR, 'dataset/used')
    ENGLISH_DATA_DIR = os.path.join(BASE_DIR, 'dataset')  # 英文数据集目录（包含train/val/test子目录）

    # 定义要处理的数据集
    datasets = [
        {
            'name': 'all_original',
            'input_file': os.path.join(INPUT_DIR, 'all.jsonl')
        },
        {
            'name': 'augmented_original',
            'input_file': os.path.join(INPUT_DIR, 'augmented_all.jsonl')
        }
    ]

    print("="*60)
    print("中英文NER数据集合并预处理脚本")
    print("="*60)
    print(f"\n配置参数:")
    print(f"  - 中文输入目录: {INPUT_DIR}")
    print(f"  - 英文数据目录: {ENGLISH_DATA_DIR}")
    print(f"  - 输出目录: {OUTPUT_BASE_DIR}")
    print(f"  - 数据分割: 70% 训练集, 15% 验证集, 15% 测试集")
    print(f"  - 随机种子: {RANDOM_STATE}")
    print(f"\n实体类型映射:")
    for chinese, english in ENTITY_TYPE_MAPPING.items():
        print(f"  - {chinese} -> {english}")
    for label in KEEP_CHINESE_LABELS:
        print(f"  - {label} -> {label} (保留中文)")
    print(f"\n说明: 其他实体类型将被忽略")
    print(f"\n说明: 中文数据将与已有的英文数据集合并")

    # 处理每个数据集
    for dataset in datasets:
        # 检查输入文件是否存在
        if not os.path.exists(dataset['input_file']):
            print(f"\n警告: 输入文件 {dataset['input_file']} 不存在，跳过该数据集")
            continue

        process_dataset(
            input_file=dataset['input_file'],
            output_base_dir=OUTPUT_BASE_DIR,
            dataset_name=dataset['name'],
            english_base_dir=ENGLISH_DATA_DIR
        )

    print(f"\n{'='*60}")
    print("所有数据集处理完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
