import json
import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset


os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _format_messages(messages: List[Dict[str, str]]) -> str:
    parts: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


class SFTDataset(Dataset):                       # 定义 SFT 训练数据集，继承 Dataset
    def __init__(self, data_path: str, tokenizer, max_length: int = 1024):
        super().__init__()                        # 调用父类初始化（惯例写法）
        self.data_path = data_path                # 保存数据文件路径（jsonl）
        self.tokenizer = tokenizer                # 保存分词器（HF tokenizer 或类似接口）
        self.max_length = max_length              # 保存最大序列长度（固定 pad 到此长度）

        self._fp = None

        self.pad_token_id = tokenizer.pad_token_id  # 取 pad 的 token id（可能为 None）
        if self.pad_token_id is None:             # 若 tokenizer 没 pad_token_id
            self.pad_token_id = tokenizer.eos_token_id  # 用 eos 作为 pad（常见兼容做法）
        if self.pad_token_id is None:             # 若连 eos 也没有
            raise ValueError("Tokenizer must have pad_token_id or eos_token_id")

        self.offsets: List[int] = []              # offsets[i] = 第 i 行在文件中的字节起始位置
        self._build_offsets()                     # 扫描文件，构建每行偏移量列表

    def _build_offsets(self) -> None:
        offsets: List[int] = []                   # 局部变量：临时收集偏移
        with open(self.data_path, "rb") as f:     # 二进制打开，seek/len 按字节计算更可靠
            off = 0                               # off：当前行起始字节位置，初始为 0
            for line in f:                        # 逐行读取 bytes（不会一次性加载全文件）
                offsets.append(off)               # 记录当前行的起始偏移
                off += len(line)                  # 偏移前移：加上该行字节长度，得到下一行起点
        self.offsets = offsets                    # 保存到成员变量，后续随机访问用

    def __len__(self) -> int:
        return len(self.offsets)                  # 数据集长度=文件行数

    def _get_fp(self):
        if self._fp is None:
            self._fp = open(self.data_path, "rb")
        return self._fp

    def __del__(self):
        try:
            if getattr(self, "_fp", None) is not None:
                self._fp.close()
        except Exception:
            pass

    def _read_line(self, index: int) -> Dict:
        f = self._get_fp()
        f.seek(self.offsets[index])               # 跳转到第 index 行的字节起点
        line = f.readline()                       # 读取这一整行（bytes）
        return json.loads(line.decode("utf-8").strip())  # 解码->去换行->解析 JSON 为 dict

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obj = self._read_line(index)              # 读取一条样本（dict）
        conv = obj.get("conversations")           # 取出 conversations 字段
        if not isinstance(conv, list) or len(conv) < 2:  # 必须是 list 且至少两条消息
            raise ValueError("Each sample must contain a 'conversations' list with at least 2 messages")

        messages: List[Dict[str, str]] = []       # 清洗后的消息列表（role/content 都是 str）
        for m in conv:                            # 遍历原始消息
            role = m.get("role")                  # 原始 role
            content = m.get("content")            # 原始 content
            if role is None or content is None:   # 缺字段则跳过
                continue
            if role not in {"user", "assistant", "system"}:  # role 不合法则归为 user
                role = "user"
            messages.append({"role": role, "content": str(content)})  # content 强制转 str

        if not messages:                          # 清洗后为空则报错
            raise ValueError("Empty conversations after filtering")

        last_idx = None                           # last_idx：最后一条 assistant 的下标
        for i in range(len(messages) - 1, -1, -1):# 从后往前找
            if messages[i]["role"] == "assistant":# 找到最后一条 assistant
                last_idx = i
                break
        if last_idx is None:                      # 没有 assistant 就无法做监督学习
            raise ValueError("No assistant message found in sample")

        prefix_messages = messages[:last_idx]     # prefix：最后 assistant 之前的全部上下文
        assistant_text = messages[last_idx]["content"]  # 监督目标：最后 assistant 的文本

        prefix_str = _format_messages(prefix_messages) + "<|im_start|>assistant\n"  # prefix + assistant 起始
        full_str = prefix_str + assistant_text + "<|im_end|>\n"  # 完整：prefix + assistant 内容 + 结束标记

        enc_prefix = self.tokenizer(              # 编码 prefix，用于定位 assistant 内容从哪开始
            prefix_str,
            add_special_tokens=False,             # 不自动加 BOS/EOS（我们手工控制模板）
            truncation=True,                      # 超长则截断
            max_length=self.max_length,           # 最大长度
            return_tensors="pt",                  # 返回 PyTorch tensor
        )
        enc_full = self.tokenizer(                # 编码 full，用于实际训练输入
            full_str,
            add_special_tokens=False,             # 同上
            truncation=True,                      # 同上
            max_length=self.max_length,           # 同上
            padding="max_length",                 # pad 到固定 max_length，便于 batch
            return_tensors="pt",                  # 返回 PyTorch tensor
        )

        input_ids = enc_full["input_ids"].squeeze(0)   # [max_length]：完整 token 序列（含 pad）
        prefix_ids = enc_prefix["input_ids"].squeeze(0)# [<=max_length]：prefix token 序列

        start = int(prefix_ids.numel())            # start：assistant 回复开始的 token 位置（prefix 长度）
        end = int((input_ids != self.pad_token_id).sum().item())  # end：有效 token 数（非 pad 的数量）
        start = min(start, self.max_length)        # 防越界：最多到 max_length
        end = min(end, self.max_length)            # 防越界：最多到 max_length

        labels = torch.full((self.max_length,), -100, dtype=torch.long)  # labels 默认全 -100（忽略 loss）
        if start < end:                            # 若 assistant 部分未被截断掉
            labels[start:end] = input_ids[start:end]# 仅 assistant 区间写入真实 token id

        X = input_ids[:-1].clone().to(torch.long)  # X：输入 token（去掉最后一个），长度 max_length-1
        Y = input_ids[1:].clone().to(torch.long)   # Y：目标 token（去掉第一个），长度 max_length-1

        loss_mask = (labels[1:] != -100).to(torch.long)  # loss_mask：对齐到 Y，仅 assistant 区间为 1

        return X, Y, loss_mask                     # 返回三件套：输入、目标、loss mask