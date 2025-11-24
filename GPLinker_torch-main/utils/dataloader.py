# -*- coding: utf-8 -*-
"""
@Auth: Xhw
@Description: CHIP/CBLUE 医学实体关系抽取，数据来源 https://tianchi.aliyun.com/dataset/dataDetail?dataId=95414
"""
import json
import numpy as np
import torch
from torch.utils.data import Dataset

def load_name(filename):
    """加载数据文件，并进行基本验证"""
    D = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = json.loads(line)
            D.append({
                "text": line["text"],
                "spo_list": [(spo["subject"], spo["predicate"], spo["object"]["@value"], 
                              spo["subject_type"], spo["object_type"]["@value"])
                            for spo in line["spo_list"]]
            })
    return D

def sequence_padding(inputs, length=None, value=0, seq_dims=1, mode='post'):
    """Numpy函数，将序列padding到同一长度"""
    if length is None:
        length = np.max([np.shape(x)[:seq_dims] for x in inputs], axis=0)
    elif not hasattr(length, '__getitem__'):
        length = [length]

    slices = [np.s_[:length[i]] for i in range(seq_dims)]
    slices = tuple(slices) if len(slices) > 1 else slices[0]
    pad_width = [(0, 0) for _ in np.shape(inputs[0])]

    outputs = []
    for x in inputs:
        x = x[slices]
        for i in range(seq_dims):
            if mode == 'post':
                pad_width[i] = (0, length[i] - np.shape(x)[i])
            elif mode == 'pre':
                pad_width[i] = (length[i] - np.shape(x)[i], 0)
            else:
                raise ValueError('"mode" argument must be "post" or "pre".')
        x = np.pad(x, pad_width, 'constant', constant_values=value)
        outputs.append(x)
    return np.array(outputs)

def search(pattern, sequence):
    """从sequence中寻找子串pattern
    如果找到，返回第一个下标；否则返回-1。
    """
    n = len(pattern)
    for i in range(len(sequence)):
        if sequence[i:i + n] == pattern:
            return i
    return -1

class data_generator(Dataset):
    def __init__(self, data, tokenizer, max_len, schema):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.schema = schema  # spo
        self.skip_count = 0  # 跳过的样本计数

    def __len__(self):
        return len(self.data)

    def encoder(self, item):
        text = item["text"]
        encoder_text = self.tokenizer(text, return_offsets_mapping=True, max_length=self.max_len, truncation=True)
        input_ids = encoder_text["input_ids"]
        token_type_ids = encoder_text["token_type_ids"]  # RoBERTa不需要NSP任务
        attention_mask = encoder_text["attention_mask"]
        seq_len = len(input_ids)

        spoes = set()
        for s, p, o, s_t, o_t in item["spo_list"]:
            s_tokens = self.tokenizer.encode(s, add_special_tokens=False)
            p = self.schema.get(f"{s_t}_{p}_{o_t}")  # 获取关系类型ID
            o_tokens = self.tokenizer.encode(o, add_special_tokens=False)

            # 查找实体在输入中的位置
            sh = search(s_tokens, input_ids)
            oh = search(o_tokens, input_ids)

            # 检查实体是否找到
            if sh == -1 or oh == -1:
                self.skip_count += 1
                if self.skip_count <= 10:
                    print(f"警告：实体未在token中找到 - 主体: {s}, 客体: {o}")
                continue

            # 计算实体的结束位置
            st = sh + len(s_tokens) - 1
            ot = oh + len(o_tokens) - 1

            # 在这里加入越界检查
            if sh < 0 or sh >= seq_len or st < 0 or st >= seq_len:
                print(f"警告：实体的索引越界 - 主体: {s}, 主体位置: {sh}-{st}, 序列长度: {seq_len}")
                continue
            if oh < 0 or oh >= seq_len or ot < 0 or ot >= seq_len:
                print(f"警告：实体的索引越界 - 客体: {o}, 客体位置: {oh}-{ot}, 序列长度: {seq_len}")
                continue

            # 添加有效的三元组
            spoes.add((sh, st, p, oh, ot))

        # 生成标签
        entity_labels = [set() for _ in range(2)]
        head_labels = [set() for _ in range(len(self.schema))]
        tail_labels = [set() for _ in range(len(self.schema))]

        for sh, st, p, oh, ot in spoes:
            entity_labels[0].add((sh, st))  # 头实体
            entity_labels[1].add((oh, ot))  # 尾实体
            head_labels[p].add((sh, oh))  # 头实体起始 -> 尾实体起始
            tail_labels[p].add((st, ot))  # 头实体结束 -> 尾实体结束

        # 如果某个标签集为空，添加(0,0)作为占位符
        for label in entity_labels + head_labels + tail_labels:
            if not label:
                label.add((0, 0))

        # 标签对齐
        entity_labels = sequence_padding([list(l) for l in entity_labels])
        head_labels = sequence_padding([list(l) for l in head_labels])
        tail_labels = sequence_padding([list(l) for l in tail_labels])

        return text, entity_labels, head_labels, tail_labels, input_ids, attention_mask, token_type_ids

    def __getitem__(self, idx):
        item = self.data[idx]
        return self.encoder(item)

    @staticmethod
    def collate(examples):
        batch_token_ids, batch_mask_ids, batch_token_type_ids = [], [], []
        batch_entity_labels, batch_head_labels, batch_tail_labels = [], [], []
        text_list = []

        for item in examples:
            text, entity_labels, head_labels, tail_labels, input_ids, attention_mask, token_type_ids = item
            batch_entity_labels.append(entity_labels)
            batch_head_labels.append(head_labels)
            batch_tail_labels.append(tail_labels)
            batch_token_ids.append(input_ids)
            batch_mask_ids.append(attention_mask)
            batch_token_type_ids.append(token_type_ids)
            text_list.append(text)

        batch_token_ids = torch.tensor(sequence_padding(batch_token_ids)).long()
        batch_mask_ids = torch.tensor(sequence_padding(batch_mask_ids)).float()
        batch_token_type_ids = torch.tensor(sequence_padding(batch_token_type_ids)).long()
        batch_entity_labels = torch.tensor(sequence_padding(batch_entity_labels, seq_dims=2)).long()
        batch_head_labels = torch.tensor(sequence_padding(batch_head_labels, seq_dims=2)).long()
        batch_tail_labels = torch.tensor(sequence_padding(batch_tail_labels, seq_dims=2)).long()

        return text_list, batch_token_ids, batch_mask_ids, batch_token_type_ids, batch_entity_labels, batch_head_labels, batch_tail_labels
