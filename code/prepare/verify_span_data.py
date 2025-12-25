#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
验证生成的SPAN标注数据是否与原始ann文件和txt文件一致的脚本
"""

import os
import pandas as pd
import re
from typing import Dict, List, Tuple


def read_text_file(txt_file_path: str) -> str:
    """
    读取txt文件内容
    """
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"读取txt文件时出错: {txt_file_path}, 错误: {e}")
        return ''


def parse_ann_file(ann_file_path: str) -> Dict[str, Dict]:
    """
    解析ann文件，提取实体标注信息
    返回格式: {实体ID: {类型, 起始位置, 结束位置, 文本}}
    """
    entities = {}
    
    try:
        with open(ann_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or not line.startswith('T'):
                    continue
                
                try:
                    parts = line.split('\t', 2)
                    if len(parts) < 3:
                        continue
                    
                    entity_id = parts[0]
                    entity_info = parts[1].split()
                    entity_type = entity_info[0]
                    
                    # 提取位置信息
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
    except Exception as e:
        print(f"读取ann文件时出错: {ann_file_path}, 错误: {e}")
    
    return entities


def verify_ner_data(ner_csv_path: str, data_folder: str) -> Dict:
    """
    验证NER实体数据
    """
    # 读取CSV文件
    ner_df = pd.read_csv(ner_csv_path)
    
    # 初始化统计信息
    stats = {
        'total_entities': len(ner_df),
        'mismatched_text': 0,
        'mismatched_position': 0,
        'mismatched_type': 0,
        'error_files': [],
        'mismatched_entities': []
    }
    
    # 获取唯一文档ID列表
    doc_ids = ner_df['doc_id'].unique()
    
    print(f"开始验证NER数据，共 {len(doc_ids)} 个文档，{stats['total_entities']} 个实体")
    
    # 遍历每个文档
    for doc_id in doc_ids:
        # 获取该文档的所有实体
        doc_entities = ner_df[ner_df['doc_id'] == doc_id]
        
        # 构建文件路径
        txt_file_path = os.path.join(data_folder, f"{doc_id}.txt")
        ann_file_path = os.path.join(data_folder, f"{doc_id}.ann")
        
        # 检查文件是否存在
        if not os.path.exists(txt_file_path):
            print(f"警告: {txt_file_path} 不存在")
            continue
        if not os.path.exists(ann_file_path):
            print(f"警告: {ann_file_path} 不存在")
            continue
        
        # 读取原始文件内容
        text = read_text_file(txt_file_path)
        original_entities = parse_ann_file(ann_file_path)
        
        # 验证每个实体
        for _, entity in doc_entities.iterrows():
            entity_id = entity['entity_id']
            # 处理可能的多位置实体ID后缀
            base_entity_id = entity_id.split('_')[0] if '_' in entity_id else entity_id
            
            # 检查实体是否存在于原始标注中
            if base_entity_id not in original_entities:
                print(f"警告: 文档 {doc_id} 中的实体 {entity_id} 在原始ann文件中不存在")
                stats['error_files'].append((doc_id, entity_id, '实体不存在于原始标注'))
                continue
            
            original_entity = original_entities[base_entity_id]
            
            # 验证实体类型
            if entity['type'] != original_entity['type']:
                stats['mismatched_type'] += 1
                stats['mismatched_entities'].append({
                    'doc_id': doc_id,
                    'entity_id': entity_id,
                    'field': 'type',
                    'csv_value': entity['type'],
                    'original_value': original_entity['type']
                })
            
            # 验证文本内容
            # 从CSV中获取的文本
            csv_text = entity['text']
            # 从原始ann文件中获取的文本
            original_text = original_entity['text']
            # 从原始文本中提取的文本
            extracted_text = ""
            
            # 检查CSV中是否有context_text字段
            if 'context_text' in ner_df.columns and pd.notna(entity['context_text']):
                # 如果有context_text字段，使用context_text和调整后的位置
                try:
                    extracted_text = entity['context_text'][entity['start_pos']:entity['end_pos']]
                except:
                    print(f"警告: 文档 {doc_id} 中的实体 {entity_id} 在上下文窗口中的位置超出范围")
            else:
                # 否则使用原始文本和原始位置
                try:
                    extracted_text = text[entity['start_pos']:entity['end_pos']]
                except:
                    print(f"警告: 文档 {doc_id} 中的实体 {entity_id} 位置超出文本范围")
            
            # 检查文本是否一致
            if csv_text != original_text or csv_text != extracted_text:
                stats['mismatched_text'] += 1
                stats['mismatched_entities'].append({
                    'doc_id': doc_id,
                    'entity_id': entity_id,
                    'field': 'text',
                    'csv_value': csv_text,
                    'original_value': original_text,
                    'extracted_value': extracted_text
                })
                
            # 验证位置信息
            original_positions = original_entity['positions']
            csv_position = (entity['start_pos'], entity['end_pos'])
            
            # 检查CSV中是否有context_text字段
            if 'context_text' in ner_df.columns and pd.notna(entity['context_text']):
                # 如果使用了上下文窗口，位置是相对于上下文窗口的，不直接与原始位置比较
                # 但我们可以检查实体文本是否在上下文中正确
                pass
            else:
                # 否则检查位置是否匹配（考虑多位置实体）
                position_matched = False
                for pos in original_positions:
                    if abs(pos[0] - csv_position[0]) <= 1 and abs(pos[1] - csv_position[1]) <= 1:
                        position_matched = True
                        break
                
                if not position_matched:
                    stats['mismatched_position'] += 1
                    stats['mismatched_entities'].append({
                        'doc_id': doc_id,
                        'entity_id': entity_id,
                        'field': 'position',
                        'csv_value': csv_position,
                        'original_value': original_positions
                    })
    
    # 如果使用了上下文窗口，位置统计不适用，所以重置位置不匹配计数
    if 'context_text' in ner_df.columns:
        stats['mismatched_position'] = 0
        
        # 过滤掉位置不匹配的实体
        stats['mismatched_entities'] = [e for e in stats['mismatched_entities'] if e['field'] != 'position']
    
    return stats


def verify_re_data(re_csv_path: str, data_folder: str) -> Dict:
    """
    验证关系数据
    """
    # 读取CSV文件
    re_df = pd.read_csv(re_csv_path)
    
    # 初始化统计信息
    stats = {
        'total_relations': len(re_df),
        'mismatched_relation_type': 0,
        'mismatched_entities': 0,
        'error_files': [],
        'mismatched_relations': []
    }
    
    # 获取唯一文档ID列表
    doc_ids = re_df['doc_id'].unique()
    
    print(f"开始验证关系数据，共 {len(doc_ids)} 个文档，{stats['total_relations']} 个关系")
    
    # 遍历每个文档
    for doc_id in doc_ids:
        # 获取该文档的所有关系
        doc_relations = re_df[re_df['doc_id'] == doc_id]
        
        # 构建文件路径
        ann_file_path = os.path.join(data_folder, f"{doc_id}.ann")
        
        # 检查文件是否存在
        if not os.path.exists(ann_file_path):
            print(f"警告: {ann_file_path} 不存在")
            continue
        
        # 解析原始ann文件中的关系
        original_relations = parse_ann_relations(ann_file_path)
        
        # 验证每个关系
        for _, relation in doc_relations.iterrows():
            relation_id = relation['relation_id']
            
            # 检查关系是否存在于原始标注中
            if relation_id not in original_relations:
                print(f"警告: 文档 {doc_id} 中的关系 {relation_id} 在原始ann文件中不存在")
                stats['error_files'].append((doc_id, relation_id, '关系不存在于原始标注'))
                continue
            
            original_relation = original_relations[relation_id]
            
            # 验证关系类型
            if relation['relation_type'] != original_relation['type']:
                stats['mismatched_relation_type'] += 1
                stats['mismatched_relations'].append({
                    'doc_id': doc_id,
                    'relation_id': relation_id,
                    'field': 'relation_type',
                    'csv_value': relation['relation_type'],
                    'original_value': original_relation['type']
                })
            
            # 验证实体引用
            if relation['arg1_id'] != original_relation['arg1_id'] or relation['arg2_id'] != original_relation['arg2_id']:
                stats['mismatched_entities'] += 1
                stats['mismatched_relations'].append({
                    'doc_id': doc_id,
                    'relation_id': relation_id,
                    'field': 'entities',
                    'csv_value': (relation['arg1_id'], relation['arg2_id']),
                    'original_value': (original_relation['arg1_id'], original_relation['arg2_id'])
                })
    
    return stats


def parse_ann_relations(ann_file_path: str) -> Dict[str, Dict]:
    """
    解析ann文件中的关系标注
    """
    relations = {}
    
    try:
        with open(ann_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or not line.startswith('R'):
                    continue
                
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
    
    return relations


def generate_report(ner_stats: Dict, re_stats: Dict, report_path: str) -> None:
    """
    生成验证报告
    """
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== 数据验证报告 ===\n\n")
        
        # NER数据验证结果
        f.write("=== NER实体数据验证结果 ===\n")
        f.write(f"总实体数量: {ner_stats['total_entities']}\n")
        f.write(f"文本不匹配数量: {ner_stats['mismatched_text']}\n")
        f.write(f"位置不匹配数量: {ner_stats['mismatched_position']}\n")
        f.write(f"类型不匹配数量: {ner_stats['mismatched_type']}\n\n")
        
        if ner_stats['mismatched_entities']:
            f.write("详细不匹配实体:\n")
            for entity in ner_stats['mismatched_entities'][:100]:  # 只显示前100个
                f.write(f"- 文档 {entity['doc_id']}, 实体 {entity['entity_id']}, 字段 {entity['field']}:\n")
                f.write(f"  CSV值: {entity['csv_value']}\n")
                f.write(f"  原始值: {entity['original_value']}\n")
                if 'extracted_value' in entity:
                    f.write(f"  从文本提取: {entity['extracted_value']}\n")
            f.write("\n")
        
        # 关系数据验证结果
        f.write("=== 关系数据验证结果 ===\n")
        f.write(f"总关系数量: {re_stats['total_relations']}\n")
        f.write(f"关系类型不匹配数量: {re_stats['mismatched_relation_type']}\n")
        f.write(f"实体引用不匹配数量: {re_stats['mismatched_entities']}\n\n")
        
        if re_stats['mismatched_relations']:
            f.write("详细不匹配关系:\n")
            for relation in re_stats['mismatched_relations'][:100]:  # 只显示前100个
                f.write(f"- 文档 {relation['doc_id']}, 关系 {relation['relation_id']}, 字段 {relation['field']}:\n")
                f.write(f"  CSV值: {relation['csv_value']}\n")
                f.write(f"  原始值: {relation['original_value']}\n")
            f.write("\n")
        
        # 总体评估
        total_errors = (ner_stats['mismatched_text'] + ner_stats['mismatched_position'] + 
                      ner_stats['mismatched_type'] + re_stats['mismatched_relation_type'] + 
                      re_stats['mismatched_entities'])
        
        f.write("=== 总体评估 ===\n")
        if total_errors == 0:
            f.write("恭喜！所有数据验证通过，无任何不匹配情况。\n")
        else:
            error_rate = total_errors / (ner_stats['total_entities'] + re_stats['total_relations']) * 100
            f.write(f"发现 {total_errors} 个不匹配项，总体错误率: {error_rate:.2f}%\n")
            f.write("建议检查并修复prepare_track2_data.py脚本。\n")
    
    print(f"验证报告已生成: {report_path}")


def suggest_fixes(ner_stats: Dict, re_stats: Dict) -> None:
    """
    根据验证结果提供修复建议
    """
    print("\n=== 修复建议 ===")
    
    # NER数据修复建议
    if ner_stats['mismatched_text'] > 0:
        print("\nNER文本不匹配问题：")
        print("建议检查prepare_track2_data.py中的文本提取逻辑，确保正确从原始文本中提取实体文本。")
        print("特别是在处理多位置实体时，确保每个位置都能正确提取文本。")
    
    if ner_stats['mismatched_position'] > 0:
        print("\nNER位置不匹配问题：")
        print("建议检查prepare_track2_data.py中的位置解析逻辑，确保正确解析ann文件中的位置信息。")
        print("注意处理可能的多位置实体和位置范围格式。")
    
    if ner_stats['mismatched_type'] > 0:
        print("\nNER类型不匹配问题：")
        print("建议检查prepare_track2_data.py中的实体类型解析逻辑。")
    
    # 关系数据修复建议
    if re_stats['mismatched_relation_type'] > 0:
        print("\n关系类型不匹配问题：")
        print("建议检查prepare_track2_data.py中的关系类型解析逻辑。")
    
    if re_stats['mismatched_entities'] > 0:
        print("\n关系实体引用不匹配问题：")
        print("建议检查prepare_track2_data.py中的关系实体引用解析逻辑，确保正确提取Arg1和Arg2。")


def verify_dataset(data_folder: str, ner_csv_path: str, re_csv_path: str, report_path: str) -> Tuple[Dict, Dict]:
    """
    验证单个数据集
    """
    print(f"\n开始验证数据集: {data_folder} ...")
    
    # 验证NER数据
    ner_stats = verify_ner_data(ner_csv_path, data_folder)
    
    # 验证关系数据
    re_stats = verify_re_data(re_csv_path, data_folder)
    
    # 生成验证报告
    generate_report(ner_stats, re_stats, report_path)
    
    # 提供修复建议
    suggest_fixes(ner_stats, re_stats)
    
    return ner_stats, re_stats


if __name__ == "__main__":
    # 定义数据文件夹到输出文件夹的映射关系
    DATA_OUTPUT_MAPPING = {
        'track2-training_data_2': 'train',
        'track2-training_data_3': 'val',
        'gold-standard-test-data': 'test'
    }
    
    # 基础路径
    BASE_DATA_DIR = '/home/huangzikun/projects/NER-2025/dataset'
    BASE_REPORT_DIR = '/home/huangzikun/projects/NER-2025/code/prepare'
    
    print("开始验证生成的SPAN标注数据...")
    print(f"将验证以下数据集映射关系: {DATA_OUTPUT_MAPPING}")
    
    # 遍历所有数据集进行验证
    all_ner_stats = {}
    all_re_stats = {}
    
    for data_folder_name, output_folder_name in DATA_OUTPUT_MAPPING.items():
        # 构建完整路径
        data_folder = os.path.join(BASE_DATA_DIR, data_folder_name)
        ner_csv_path = os.path.join(BASE_DATA_DIR, output_folder_name, 'ner_data_span.csv')
        re_csv_path = os.path.join(BASE_DATA_DIR, output_folder_name, 're_data_span.csv')
        report_path = os.path.join(BASE_REPORT_DIR, f'validation_report_{output_folder_name}.txt')
        
        # 检查文件夹和文件是否存在
        if not os.path.exists(data_folder):
            print(f"警告: 数据文件夹 {data_folder} 不存在，跳过验证")
            continue
        
        if not os.path.exists(os.path.join(BASE_DATA_DIR, output_folder_name)):
            print(f"警告: 输出文件夹 {os.path.join(BASE_DATA_DIR, output_folder_name)} 不存在，跳过验证")
            continue
        
        if not os.path.exists(ner_csv_path) or not os.path.exists(re_csv_path):
            print(f"警告: CSV文件 {ner_csv_path} 或 {re_csv_path} 不存在，跳过验证")
            continue
        
        # 验证当前数据集
        ner_stats, re_stats = verify_dataset(data_folder, ner_csv_path, re_csv_path, report_path)
        
        # 保存统计信息
        all_ner_stats[output_folder_name] = ner_stats
        all_re_stats[output_folder_name] = re_stats
    
    # 生成总体报告
    overall_report_path = os.path.join(BASE_REPORT_DIR, 'validation_report_overall.txt')
    
    with open(overall_report_path, 'w', encoding='utf-8') as f:
        f.write("=== 总体数据验证报告 ===\n\n")
        
        total_errors = 0
        total_entities = 0
        total_relations = 0
        
        # 汇总每个数据集的验证结果
        for output_folder_name in DATA_OUTPUT_MAPPING.values():
            if output_folder_name not in all_ner_stats:
                continue
            
            ner_stats = all_ner_stats[output_folder_name]
            re_stats = all_re_stats[output_folder_name]
            
            f.write(f"--- {output_folder_name.upper()} 数据集 ---\n")
            f.write(f"NER实体数量: {ner_stats['total_entities']}\n")
            f.write(f"关系数量: {re_stats['total_relations']}\n")
            
            folder_errors = (ner_stats['mismatched_text'] + ner_stats['mismatched_position'] + 
                           ner_stats['mismatched_type'] + re_stats['mismatched_relation_type'] + 
                           re_stats['mismatched_entities'])
            
            f.write(f"不匹配数量: {folder_errors}\n\n")
            
            total_errors += folder_errors
            total_entities += ner_stats['total_entities']
            total_relations += re_stats['total_relations']
        
        # 总体评估
        f.write("=== 总体评估 ===\n")
        if total_errors == 0:
            f.write("恭喜！所有数据集验证通过，无任何不匹配情况。\n")
        else:
            error_rate = total_errors / (total_entities + total_relations) * 100 if (total_entities + total_relations) > 0 else 0
            f.write(f"发现 {total_errors} 个不匹配项，总体错误率: {error_rate:.2f}%\n")
            f.write("建议检查并修复prepare_track2_data.py脚本。\n")
    
    print(f"\n总体验证报告已生成: {overall_report_path}")
    print("\n所有数据集验证完成！")