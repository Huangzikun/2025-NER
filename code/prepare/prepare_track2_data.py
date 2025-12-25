#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
预处理Track2数据集的脚本
将实体关系和文本标注转换为SPAN标注，并通过DataFrame存储到CSV文件中
添加文档ID到完整文本的映射文件，便于NER模型访问完整文档上下文
"""

import os
import pandas as pd
import re
import json
from typing import List, Dict, Tuple

# 配置参数
MAX_LEN = 256  # 与训练代码中的NER_MAX_LEN保持一致
CONTEXT_WINDOW = 100  # 实体前后的上下文窗口大小（字符）


def parse_ann_file(ann_file_path: str) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """
    解析ann文件，提取实体标注和关系标注
    
    Args:
        ann_file_path: ann文件路径
    
    Returns:
        元组，包含实体字典和关系字典
        - entities: {实体ID: {类型, 起始位置, 结束位置, 文本}}
        - relations: {关系ID: {类型, 主体实体ID, 客体实体ID}}
    """
    entities = {}
    relations = {}
    
    try:
        with open(ann_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # 解析实体标注 (T开头的行)
                if line.startswith('T'):
                    try:
                        parts = line.split('\t', 2)
                        if len(parts) < 3:
                            continue
                        
                        entity_id = parts[0]
                        entity_info = parts[1].split()
                        entity_type = entity_info[0]
                        # 处理可能的多个位置范围（例如：连续的不相交区域）
                        positions = []
                        i = 1
                        while i < len(entity_info):
                            if entity_info[i].isdigit():
                                start_pos = int(entity_info[i])
                                if i + 1 < len(entity_info) and entity_info[i + 1].isdigit():
                                    end_pos = int(entity_info[i + 1])
                                    positions.append((start_pos, end_pos))
                                    i += 2
                                else:
                                    i += 1
                            else:
                                break
                        
                        entity_text = parts[2]
                        
                        entities[entity_id] = {
                            'type': entity_type,
                            'positions': positions,
                            'text': entity_text
                        }
                    except Exception as e:
                        print(f"解析实体时出错: {line}, 错误: {e}")
                        continue
                
                # 解析关系标注 (R开头的行)
                elif line.startswith('R'):
                    try:
                        parts = line.split('\t', 1)
                        if len(parts) < 2:
                            continue
                        
                        relation_id = parts[0]
                        relation_info = parts[1].split()
                        
                        if len(relation_info) >= 3:
                            relation_type = relation_info[0]
                            arg1_match = re.search(r'Arg1:(T\d+)', parts[1])
                            arg2_match = re.search(r'Arg2:(T\d+)', parts[1])
                            
                            if arg1_match and arg2_match:
                                arg1_id = arg1_match.group(1)
                                arg2_id = arg2_match.group(1)
                                
                                relations[relation_id] = {
                                    'type': relation_type,
                                    'arg1_id': arg1_id,
                                    'arg2_id': arg2_id
                                }
                    except Exception as e:
                        print(f"解析关系时出错: {line}, 错误: {e}")
                        continue
    except Exception as e:
        print(f"读取ann文件时出错: {ann_file_path}, 错误: {e}")
    
    return entities, relations


def read_text_file(txt_file_path: str) -> str:
    """
    读取txt文件内容
    
    Args:
        txt_file_path: txt文件路径
    
    Returns:
        文件内容字符串
    """
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"读取txt文件时出错: {txt_file_path}, 错误: {e}")
        return ''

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


def process_data_file(txt_file_path: str, ann_file_path: str) -> Tuple[List[Dict], List[Dict]]:
    """
    处理单个数据文件对，提取实体和关系信息
    
    Args:
        txt_file_path: txt文件路径
        ann_file_path: ann文件路径
    
    Returns:
        元组，包含实体列表和关系列表
    """
    # 获取文档ID
    doc_id = os.path.splitext(os.path.basename(txt_file_path))[0]
    
    # 读取文本内容
    text = read_text_file(txt_file_path)
    
    # 解析标注文件
    entities, relations = parse_ann_file(ann_file_path)
    
    # 处理实体信息
    ner_data = []
    for entity_id, entity_info in entities.items():
        for i, (start_pos, end_pos) in enumerate(entity_info['positions']):
            # 确保起始位置不大于结束位置
            if start_pos > end_pos:
                start_pos, end_pos = end_pos, start_pos
            
            # 确保位置在文本范围内
            if start_pos < 0:
                start_pos = 0
            if end_pos > len(text):
                end_pos = len(text)
            
            # 提取实体文本（从原始文本中提取，确保准确性）
            try:
                entity_text = text[start_pos:end_pos]
            except:
                entity_text = entity_info['text']
            
            # 提取实体的上下文窗口，确保窗口大小不超过MAX_LEN
            context_text, adjusted_start, adjusted_end = extract_context_window(
                text, start_pos, end_pos, window_size=CONTEXT_WINDOW
            )
            
            ner_data.append({
                'doc_id': doc_id,
                'entity_id': entity_id + (f'_{i}' if len(entity_info['positions']) > 1 else ''),
                'type': entity_info['type'],
                'start_pos': adjusted_start,  # 调整后的起始位置
                'end_pos': adjusted_end,      # 调整后的结束位置
                'text': entity_text,
                'context_text': context_text  # 添加上下文窗口文本
            })
    
    # 处理关系信息
    re_data = []
    for relation_id, relation_info in relations.items():
        arg1_id = relation_info['arg1_id']
        arg2_id = relation_info['arg2_id']
        
        # 检查实体是否存在
        if arg1_id in entities and arg2_id in entities:
            arg1_entity = entities[arg1_id]
            arg2_entity = entities[arg2_id]
            
            re_data.append({
                'doc_id': doc_id,
                'relation_id': relation_id,
                'relation_type': relation_info['type'],
                'arg1_id': arg1_id,
                'arg1_type': arg1_entity['type'],
                'arg1_text': arg1_entity['text'],
                'arg2_id': arg2_id,
                'arg2_type': arg2_entity['type'],
                'arg2_text': arg2_entity['text']
            })
    
    return ner_data, re_data


def process_all_files(data_folder: str, output_folder: str) -> None:
    """
    处理所有数据文件
    
    Args:
        data_folder: 数据文件夹路径
        output_folder: 输出文件夹路径
    """
    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)
    
    # 初始化数据列表
    all_ner_data = []
    all_re_data = []
    # 初始化文档映射字典，用于存储文档ID到完整文本的映射
    doc_text_mapping = {}
    
    # 获取所有txt文件
    txt_files = [f for f in os.listdir(data_folder) if f.endswith('.txt')]
    total_files = len(txt_files)
    
    print(f"找到 {total_files} 个数据文件对需要处理")
    
    # 处理每个文件对
    for i, txt_file in enumerate(txt_files, 1):
        txt_file_path = os.path.join(data_folder, txt_file)
        ann_file = txt_file.replace('.txt', '.ann')
        ann_file_path = os.path.join(data_folder, ann_file)
        
        # 检查ann文件是否存在
        if not os.path.exists(ann_file_path):
            print(f"警告: {ann_file_path} 不存在，跳过该文件对")
            continue
        
        print(f"处理文件对 {i}/{total_files}: {txt_file}")
        
        # 处理文件对
        ner_data, re_data = process_data_file(txt_file_path, ann_file_path)
        
        # 添加到总列表
        all_ner_data.extend(ner_data)
        all_re_data.extend(re_data)
        
        # 保存文档ID和完整文本的映射
        doc_id = os.path.splitext(os.path.basename(txt_file))[0]
        doc_text_mapping[doc_id] = read_text_file(txt_file_path)
    
    # 创建DataFrame
    ner_df = pd.DataFrame(all_ner_data)
    re_df = pd.DataFrame(all_re_data)
    
    # 保存到CSV文件
    ner_output_path = os.path.join(output_folder, 'ner_data_span.csv')
    re_output_path = os.path.join(output_folder, 're_data_span.csv')
    
    ner_df.to_csv(ner_output_path, index=False, encoding='utf-8')
    re_df.to_csv(re_output_path, index=False, encoding='utf-8')
    
    # 保存文档ID到完整文本的映射为JSONL文件
    doc_text_output_path = os.path.join(output_folder, 'doc_text_mapping.jsonl')
    with open(doc_text_output_path, 'w', encoding='utf-8') as f:
        for doc_id, text in doc_text_mapping.items():
            # 对文本进行简单清洗，移除多余的空白字符
            cleaned_text = ' '.join(text.strip().split())
            # 写入JSONL格式
            json.dump({'doc_id': doc_id, 'text': cleaned_text}, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"预处理完成！")
    print(f"实体数据已保存到: {ner_output_path}")
    print(f"关系数据已保存到: {re_output_path}")
    print(f"文档文本映射已保存到: {doc_text_output_path}")
    print(f"共提取实体数量: {len(ner_df)}")
    print(f"共提取关系数量: {len(re_df)}")
    print(f"共保存文档数量: {len(doc_text_mapping)}")
    
    # 统计实体类型分布
    if not ner_df.empty:
        print("\n实体类型分布:")
        entity_type_counts = ner_df['type'].value_counts()
        print(entity_type_counts)
    
    # 统计关系类型分布
    if not re_df.empty:
        print("\n关系类型分布:")
        relation_type_counts = re_df['relation_type'].value_counts()
        print(relation_type_counts)


if __name__ == "__main__":
    # 设置数据文件夹和输出文件夹的映射关系
    # 格式: {输入目录路径: 输出目录路径}
    DATA_OUTPUT_MAPPING = {
        '/home/huangzikun/projects/NER-2025/dataset/unused/track2-training_data_2': '/home/huangzikun/projects/NER-2025/dataset/used/train',
        '/home/huangzikun/projects/NER-2025/dataset/unused/track2-training_data_3': '/home/huangzikun/projects/NER-2025/dataset/used/val',
        '/home/huangzikun/projects/NER-2025/dataset/unused/gold-standard-test-data': '/home/huangzikun/projects/NER-2025/dataset/used/test'
    }
    
    print(f"准备处理 {len(DATA_OUTPUT_MAPPING)} 个数据集目录\n")
    
    # 处理每个数据集目录
    for data_folder, output_folder in DATA_OUTPUT_MAPPING.items():
        print(f"\n===== 开始处理目录: {data_folder} =====")
        
        # 检查输入目录是否存在
        if not os.path.exists(data_folder):
            print(f"警告: 输入目录 {data_folder} 不存在，跳过该目录")
            continue
        
        # 处理该目录下的所有文件
        process_all_files(data_folder, output_folder)
        
        print(f"===== 目录处理完成: {data_folder} =====")
    
    print(f"\n所有数据集目录处理完成！")