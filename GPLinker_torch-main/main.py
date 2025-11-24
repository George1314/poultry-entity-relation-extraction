# -*- coding: utf-8 -*-
"""
@Auth: Xhw
@Description: token-pair范式的实体关系抽取pytorch实现
"""
import torch
import json
import sys
import numpy as np
import torch.nn as nn
from nets.gpNet import RawGlobalPointer, sparse_multilabel_categorical_crossentropy
from transformers import BertTokenizerFast, BertModel
from utils.dataloader import data_generator, load_name
from torch.utils.data import DataLoader
import configparser
from torch.utils.tensorboard import SummaryWriter
from utils.bert_optimization import BertAdam

writer = SummaryWriter(log_dir='./logs')
con = configparser.ConfigParser()
con.read('./config.ini', encoding='utf8')
args_path = dict(dict(con.items('paths')), **dict(con.items("para")))
tokenizer = BertTokenizerFast.from_pretrained(args_path["model_path"], do_lower_case=True)
encoder = BertModel.from_pretrained(args_path["model_path"])

with open(args_path["schema_data"], 'r', encoding='utf-8') as f:
    schema = {}
    for idx, item in enumerate(f):
        item = json.loads(item.rstrip())
        schema[item["subject_type"]+"_"+item["predicate"]+"_"+item["object_type"]] = idx
id2schema = {}
for k,v in schema.items(): id2schema[v]=k
train_data = data_generator(load_name(args_path["train_file"]), tokenizer, max_len=con.getint("para", "maxlen"), schema=schema)
dev_data = data_generator(load_name(args_path["val_file"]), tokenizer, max_len=con.getint("para", "maxlen"), schema=schema)
train_loader = DataLoader(train_data , batch_size=con.getint("para", "batch_size"), shuffle=True, collate_fn=train_data.collate)
dev_loader = DataLoader(dev_data , batch_size=con.getint("para", "batch_size"), shuffle=True, collate_fn=dev_data.collate)

device = torch.device("cuda:0")

mention_detect = RawGlobalPointer(hiddensize=1024, ent_type_size=2, inner_dim=64).to(device)#实体关系抽取任务默认不提取实体类型
s_o_head = RawGlobalPointer(hiddensize=1024, ent_type_size=len(schema), inner_dim=64, RoPE=False, tril_mask=False).to(device)
s_o_tail = RawGlobalPointer(hiddensize=1024, ent_type_size=len(schema), inner_dim=64, RoPE=False, tril_mask=False).to(device)
class ERENet(nn.Module):
    def __init__(self, encoder, a, b, c):
        super(ERENet, self).__init__()
        self.mention_detect = a
        self.s_o_head = b
        self.s_o_tail = c
        self.encoder = encoder

    def forward(self, batch_token_ids, batch_mask_ids, batch_token_type_ids):
        outputs = self.encoder(batch_token_ids, batch_mask_ids, batch_token_type_ids)

        mention_outputs = self.mention_detect(outputs, batch_mask_ids)
        so_head_outputs = self.s_o_head(outputs, batch_mask_ids)
        so_tail_outputs = self.s_o_tail(outputs, batch_mask_ids)
        return mention_outputs, so_head_outputs, so_tail_outputs

net = ERENet(encoder, mention_detect, s_o_head, s_o_tail).to(device)
# optimizer = torch.optim.AdamW(
# 	net.parameters(),
#     lr=1e-5
# )
def extract_spoes(outputs, new_span, text, id2schema, threshold=0.0):
    outputs = [o[0].data.cpu().numpy() for o in outputs]  # outputs: [logits1, logits2, logits3]
    logits1, logits2, logits3 = outputs
    entities = {0: set(), 1: set()}
    # 提取实体
    for entity_type in [0, 1]:
        pred_entities = np.where(logits1[entity_type] > threshold)
        for h, t in zip(*pred_entities):
            if h >= len(new_span) or t >= len(new_span):
                continue
            s_span = new_span[h]
            e_span = new_span[t]
            if s_span and e_span:
                s = s_span[0]
                e = e_span[-1] + 1
                entity_text = text[s:e]
                entities[entity_type].add((h, t, entity_text))

    spoes = set()
    num_relations = logits2.shape[0]
    for p in range(num_relations):
        # 提取关系中的头和尾索引对
        pred_heads = np.where(logits2[p] > threshold)
        pred_tails = np.where(logits3[p] > threshold)
        head_set = set(zip(*pred_heads))
        tail_set = set(zip(*pred_tails))
        for sh, st, s_text in entities[0]:
            for oh, ot, o_text in entities[1]:
                if (sh, oh) in head_set and (st, ot) in tail_set:
                    predicate = id2schema[p]
                    spoes.add((s_text, predicate, o_text))
    return spoes

def extract_true_spoes(entity_labels, head_labels, tail_labels, new_span, text, id2schema):
    entity_labels = entity_labels.cpu().numpy()  # Shape: (2, N, 2)
    head_labels = head_labels.cpu().numpy()      # Shape: (num_relations, N, 2)
    tail_labels = tail_labels.cpu().numpy()      # Shape: (num_relations, N, 2)
    entities = {0: set(), 1: set()}  # entities[0]: set of head entities; entities[1]: set of tail entities

    # 提取实体
    for entity_type in [0, 1]:
        for start_end in entity_labels[entity_type]:
            if (start_end == [0, 0]).all():
                continue  # 跳过填充
            h, t = start_end
            if h >= len(new_span) or t >= len(new_span):
                continue  # 索引超出范围，跳过
            s_span = new_span[h]
            e_span = new_span[t]
            if s_span and e_span:
                s = s_span[0]
                e = e_span[-1] + 1
                entity_text = text[s:e]
                entities[entity_type].add((h, t, entity_text))

    spoes = set()
    num_relations = len(head_labels)
    # 遍历所有关系类型
    for p in range(num_relations):
        # 提取关系中的头和尾索引对
        head_label = head_labels[p]  # Shape: (N, 2)
        tail_label = tail_labels[p]  # Shape: (N, 2)
        head_set = set()
        tail_set = set()
        for sh_oh in head_label:
            if (sh_oh == [0, 0]).all():
                continue
            sh, oh = sh_oh
            head_set.add((sh, oh))
        for st_ot in tail_label:
            if (st_ot == [0, 0]).all():
                continue
            st, ot = st_ot
            tail_set.add((st, ot))
        # 匹配实体和关系，构建SPO三元组
        for sh, st, s_text in entities[0]:
            for oh, ot, o_text in entities[1]:
                if (sh, oh) in head_set and (st, ot) in tail_set:
                    predicate = id2schema[p]
                    spoes.add((s_text, predicate, o_text))
    return spoes


def evaluate(model, dev_loader, id2schema, device):
    model.eval()
    pred_spo_total = []
    true_spo_total = []
    with torch.no_grad():
        for batch in dev_loader:
            text_list, batch_token_ids, batch_mask_ids, batch_token_type_ids, batch_entity_labels, batch_head_labels, batch_tail_labels = batch
            batch_token_ids = batch_token_ids.to(device)
            batch_mask_ids = batch_mask_ids.to(device)
            batch_token_type_ids = batch_token_type_ids.to(device)
            batch_entity_labels = batch_entity_labels.to(device)
            batch_head_labels = batch_head_labels.to(device)
            batch_tail_labels = batch_tail_labels.to(device)
            outputs = model(batch_token_ids, batch_mask_ids, batch_token_type_ids)
            batch_size = batch_token_ids.size(0)
            for i in range(batch_size):
                text = text_list[i]
                token2char_span_mapping = tokenizer(text, return_offsets_mapping=True, max_length=con.getint("para", "maxlen"), truncation=True)["offset_mapping"]
                new_span = []
                for span in token2char_span_mapping:
                    if span[0] == span[1]:
                        new_span.append([])
                    else:
                        new_span.append([span[0], span[1] - 1])
                # 预测的SPO
                pred_spoes = extract_spoes([o[i].unsqueeze(0) for o in outputs], new_span, text, id2schema)
                pred_spo_total.append(pred_spoes)
                # 真实的SPO
                true_spoes = extract_true_spoes(batch_entity_labels[i], batch_head_labels[i], batch_tail_labels[i], new_span, text, id2schema)
                true_spo_total.append(true_spoes)
    # 计算指标
    pred_num, gold_num, correct_num = 0, 0, 0
    for pred_set, gold_set in zip(pred_spo_total, true_spo_total):
        pred_num += len(pred_set)
        gold_num += len(gold_set)
        correct_num += len(pred_set & gold_set)
    precision = correct_num / (pred_num + 1e-10)
    recall = correct_num / (gold_num + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    model.train()
    return precision, recall, f1

def set_optimizer(model, train_steps=None):
    param_optimizer = list(model.named_parameters())
    param_optimizer = [n for n in param_optimizer if 'pooler' not in n[0]]
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
         'weight_decay': 0.01},
        {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = BertAdam(optimizer_grouped_parameters,
                         lr=2e-5,
                         warmup=0.1,
                         t_total=train_steps)
    return optimizer

optimizer = set_optimizer(net, train_steps= (int(len(train_data) / con.getint("para", "batch_size")) + 1) * con.getint("para", "epochs"))
total_loss, total_f1 = 0., 0.
for eo in range(con.getint("para", "epochs")):
    net.train()
    for idx, batch in enumerate(train_loader):
        text, batch_token_ids, batch_mask_ids, batch_token_type_ids, batch_entity_labels, batch_head_labels, batch_tail_labels = batch
        batch_token_ids, batch_mask_ids, batch_token_type_ids, batch_entity_labels, batch_head_labels, batch_tail_labels = \
            batch_token_ids.to(device), batch_mask_ids.to(device), batch_token_type_ids.to(device), batch_entity_labels.to(device), batch_head_labels.to(device), batch_tail_labels.to(device)
        logits1, logits2, logits3 = net(batch_token_ids, batch_mask_ids, batch_token_type_ids)
        loss1 = sparse_multilabel_categorical_crossentropy(y_true=batch_entity_labels, y_pred=logits1, mask_zero=True)
        loss2 = sparse_multilabel_categorical_crossentropy(y_true=batch_head_labels, y_pred=logits2, mask_zero=True)
        loss3 = sparse_multilabel_categorical_crossentropy(y_true=batch_tail_labels, y_pred=logits3, mask_zero=True)
        loss = sum([loss1, loss2, loss3]) / 3
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        sys.stdout.write("\r [EPOCH %d/%d] [Batch %d/%d] [Loss:%f]" % (
            eo+1, con.getint("para", "epochs"), idx+1, len(train_loader), loss.item()))
        
        # 每隔一定步骤，记录训练损失到TensorBoard
        if idx % 10 == 0:
            writer.add_scalar('Train/Loss', loss.item(), eo * len(train_loader) + idx)
        sys.stdout.write("\r [EPOCH %d/%d] [Batch %d/%d] [Loss:%f]" % (
            eo+1, con.getint("para", "epochs"), idx+1, len(train_loader), loss.item()))
    # 在每个epoch结束后，评估模型
    precision, recall, f1 = evaluate(net, dev_loader, id2schema, device)
    writer.add_scalar('Val/Precision', precision, eo+1)
    writer.add_scalar('Val/Recall', recall, eo+1)
    writer.add_scalar('Val/F1', f1, eo+1)
    print("\n[EPOCH %d/%d] [Precision:%.4f] [Recall:%.4f] [F1:%.4f]" % (
        eo+1, con.getint("para", "epochs"), precision, recall, f1))
    # 保存模型
    torch.save(net.state_dict(), './output/erenet_epoch%d.pth' % (eo+1))

writer.close()



