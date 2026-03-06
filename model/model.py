from transformers import PretrainedConfig,PreTrainedModel, GenerationMixin
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithPast
from typing import Optional, Tuple,List, Union
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
# 声明当前类是transformers的PretrainedConfig的子类
class StackHelloMindConfig(PretrainedConfig):
    model_type = "StackHellomind" # transformers库的强制规范，定义模型的唯一标识符
    
    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        
        ############ MoE ############
        use_moe:bool=False,
        num_experts_per_tok:int=2,
        n_routed_experts:int=4,
        n_shared_experts:int=1,
        scoring_func:str='softmax',
        aux_loss_alpha:float=0.1,
        seq_aux:bool=True,
        norm_topk_prob:bool=True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size # 每个token的隐藏层维度
        self.intermediate_size = intermediate_size # FeedForward 前馈层的维度，None表示自动计算
        self.max_position_embeddings = max_position_embeddings # 模型最大支持的上下文长度
        self.num_attention_heads = num_attention_heads # 注意力头数
        self.num_hidden_layers = num_hidden_layers # 编码器层数
        self.num_key_value_heads = num_key_value_heads # 【GQA 分组注意力】的 KV 头数
        self.vocab_size = vocab_size # 词表大小
        self.rms_norm_eps = rms_norm_eps # RMSNorm 的 epsilon
        self.rope_theta = rope_theta # 
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention # 开启后用英伟达的 FlashAttention 优化注意力计算
        
        ############ MoE ############
        self.use_moe=use_moe
        self.num_experts_per_tok=num_experts_per_tok
        self.n_routed_experts=n_routed_experts
        self.n_shared_experts=n_shared_experts
        self.seq_aux=seq_aux
        self.norm_topk_prob=norm_topk_prob
        self.aux_loss_alpha=aux_loss_alpha
        self.scoring_func=scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 4,
                "beta_slow": 1,
                "factor": 4,
                "original_max_position_embeddings": 2048,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None 
        )

# 继承nn.module类
class RMSNorm(nn.Module):
    # _init_初始化
    def __init__(self, dim:int, eps:float=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    # _norm
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)  + self.eps)
    
    # _forward
    def forward(self, x):
        return self._norm(x).type_as(x) * self.weight


def precompute_freqs_cis(dim: int, end: int=int(32*1024), rope_base: float=1e6, rope_scaling:Optional[dict]=None):
    # 写出最初ROPE式子
    freqs = 1.0 / rope_base ** (torch.arange(0, dim, 2)[:dim//2].float()/dim)
    
    # 计算corr_dim
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 4.0),
            rope_scaling.get("beta_fast", 4.0),
            rope_scaling.get("beta_slow", 1.0),
        )
        # 找到第一个波长大于orig_max的位置索引，否则返回dim//2(不知道为什么这样做)
        corr_dim = next((i for i in range(dim//2) if 2 * math.pi/freqs[i]>orig_max), dim // 2)
        #计算power
        # 不知道这行要干什么，power不知道是干什么用的，为什么要指定device，为什么除以dim//2
        power = torch.arange(0, dim // 2, device=freqs.device).float()/(dim//2-1)
        
        # 计算beta
        # 不知道这行要干什么，beta不知道是干什么用的
        beta = beta_slow + (beta_fast - beta_slow)*power
        
        # 计算scale
        # 根据corr_dim将scale分为两部分，corr_dim之前使用beta*factor/(beta*factor-1)，corr_dim之后使用1.0/factor
        # torch.where是三元运算符，如果条件为真，返回第一个值，否则返回第二个值
        scale = torch.where(
            torch.arange(dim // 2, device=freqs.device) < corr_dim,
            (beta*factor-beta+1) / (beta*factor),
            1.0 / factor
        )
        
        # 应用scale 
        freqs = freqs * scale
    # 生成位置索引，与频率相乘
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float() # pos*freqs[j]得到旋转角度
    emb = torch.cat([freqs, freqs], dim=-1)
    freqs_cos = torch.cos(emb)
    freqs_sin = torch.sin(emb)
    # 返回cos和sin
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # [a,b]->[-b,a] 为什么是这样旋转？
    def rotate_half(x):
        # 将x沿着最后一个维度一分为二，前半部分取负，后半部分保持不变，然后拼接
        # 看不懂这行代码的语法什么意思，做的操作是什么？为什么这样就能实现旋转？
        # x[..., :x.shape[-1] // 2]取后半部分
        # x[..., x.shape[-1] // 2:]取前半部分   
        return torch.cat([-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]], dim=-1)
    
    # 应用旋转位置编码
    # x_rotated = x * cos + rotate_half(x) * sin
    # unsqueeze_dim用于后续的维度扩展
    # 不明白下面这两行在干什么？？？
    q_embed=(q*cos.unsqueeze(unsqueeze_dim))+(rotate_half(q)*sin.unsqueeze(unsqueeze_dim))
    k_embed=(k*cos.unsqueeze(unsqueeze_dim))+(rotate_half(k)*sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed

# 明白了！！！ 本来有num_key_value_heads套kv，现在重复n_rep次，相当于每一套重复n_rep次，去匹配q
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    # expand只能扩展长度为1的数据    
    return x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim) 

class Attention(nn.Module):
    def __init__(self,args:StackHelloMindConfig):
        super().__init__()
        
        self.num_key_value_heads = args.num_key_value_heads if args.num_key_value_heads is not None else args.num_attention_heads
        assert args.num_attention_heads % self.num_key_value_heads == 0, "num_key_value_heads must be divisible by num_attention_heads"
        
        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads  //  self.n_local_kv_heads
        # 每个头的维度 = 隐藏层的维度 / 头数 对吗？？
        self.head_dim = args.hidden_size // args.num_attention_heads
        # head_dim = hidden_size / num_attention_heads，就是每个头自己用的向量长度
        # 可以把linear函数看作 y = xW^T + b中的W^T
        # 这四行是为了计算q、k、v、o四个矩阵
        self.q_proj = nn.Linear(args.hidden_size, args.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(args.num_attention_heads * self.head_dim, args.hidden_size, bias=False)

        # 初始化dropout，后面会在哪里用到这三个参数？
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout

        # 如果 A 为 False，直接返回 False（短路，不再算 B）,如果 A 为 True，返回 B 的结果
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and args.flash_attention
    
    def forward(self,
                x: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],  # 修改为接收cos和sin
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                use_cache=False,
                attention_mask: Optional[torch.Tensor] = None):
        # x: [batch_size, seq_len, hidden]
        bsz, seq_len, _ = x.shape

        # 线性投影为Q,K,V
        # q_proj: hidden -> num_heads * head_dim
        # k_proj/v_proj: hidden -> num_kv_heads * head_dim (GQA情形)
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # 将投影结果reshape成多头格式
        # q: [bsz, seq_len, n_local_heads, head_dim]
        # k/v: [bsz, seq_len, n_local_kv_heads, head_dim]
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        # position_embeddings是预计算的(cos, sin)，按序列位置切片并应用RoPE
        cos, sin = position_embeddings
        # 只取当前序列长度的前缀（用于inference时从start_pos开始）
        xq, xk = apply_rotary_pos_emb(xq, xk, cos[:seq_len], sin[:seq_len])

        # -------------------- KV cache 处理 --------------------
        # past_key_value: (past_k, past_v) 或 None
        # 当存在past时，将past拼接到当前k,v的时间维度上，便于自回归推理
        if past_key_value is not None:
            # past_key_value[0] 的shape为 [bsz, past_seq_len, n_local_kv_heads, head_dim]
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)

        # 如果需要缓存，返回拼接后的(k,v)，否则past_kv置为None
        past_kv = (xk, xv) if use_cache else None

        total_len = xk.shape[1] # 当前key的总长度（包含历史缓存+当前输入）
        past_len = total_len - seq_len # 历史缓存的长度

        # -------------------- GQA: 对KV重复以匹配Q头 --------------------
        # transpose到形状 [bsz, n_heads, seq_len, head_dim] 以便矩阵乘法
        xq = xq.transpose(1, 2)
        # repeat_kv会把k/v的头数从 n_local_kv_heads -> n_local_kv_heads * n_rep (即等于n_local_heads)
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

        # -------------------- Attention mask 处理 --------------------
        # key_padding_mask是填充掩码，只与数据有关，如“我爱编程”和“今天天气真好”相差一个token
        key_padding_mask = None
        if attention_mask is not None and attention_mask.dim() == 2:
            if attention_mask.shape[1] == total_len:
                key_padding_mask = attention_mask
            elif attention_mask.shape[1] == seq_len and past_len > 0:
                past_mask = torch.ones((bsz, past_len), device=attention_mask.device, dtype=attention_mask.dtype)
                key_padding_mask = torch.cat([past_mask, attention_mask], dim=1)
            else:
                key_padding_mask = attention_mask

        # -------------------- Attention计算 --------------------
        # 优先使用PyTorch 2.0+的scaled_dot_product_attention（Flash Attention实现）
        if self.flash and seq_len > 1:
            if key_padding_mask is not None:
                # 扩展维度，使mask与xq的维度匹配
                key_padding_mask = key_padding_mask[:, None, None, :]
                # 如果mask不是bool类型，将mask转换为bool类型
                if key_padding_mask.dtype != torch.bool:
                    key_padding_mask = key_padding_mask != 0
            # 如果有历史缓存或者mask不为空
            if past_len > 0 or key_padding_mask is not None:
                # causal_mask是因果掩码，与数据无关，有模型有关
                causal_mask = torch.tril( # 生成下三角矩阵
                    torch.ones((seq_len, total_len), device=xq.device, dtype=torch.bool),
                    diagonal=past_len # 对角线偏移量
                )
                causal_mask = causal_mask[None, None, :, :]
                attn_mask = causal_mask if key_padding_mask is None else (causal_mask & key_padding_mask)
                output = F.scaled_dot_product_attention(
                    xq, xk, xv,
                    attn_mask=attn_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False
                )
            else:
                output = F.scaled_dot_product_attention(
                    xq, xk, xv,
                    attn_mask=None,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=True
                )
        else:
            # 标准实现：scores = Q @ K^T / sqrt(d)，-2表示倒数第二维，转置是为了矩阵的维度匹配才能相乘
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # causal mask: 上三角（对角线以上）置为 -inf，防止看到未来信息
            # 构造一个矩阵：未来位置是 -inf，其它是 0，加到 scores 上后，通过 softmax 让模型对未来位置的注意力权重变成 0，从而实现自回归的“只能看过去”
            causal_mask = torch.triu(
                torch.full((seq_len, total_len), float("-inf"), device=scores.device),
                diagonal=1 + past_len
            )
            scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)  # 扩展batch和head维度

            # 如果有attention_mask(0/1)，将其扩展后转为 -1e9 的加性mask（掩掉pad位置）
            if key_padding_mask is not None:
                extended_attention_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask

            # dim=-1 的含义就是：对每个 query 位置，沿着 key 维度做 softmax
            # type_as 先用更稳的精度算 softmax，再回到模型当前的精度继续算
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            # 对注意力权重做dropout,防止过拟合
            scores = self.attn_dropout(scores)
            # 用注意力权重对value矩阵加权求和得到输出
            output = scores @ xv

        # 恢复形状并做输出投影 + 残差dropout
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)  # [bsz, seq_len, hidden]
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv
        

class FeedForward(nn.Module):
    def __init__(self, config: StackHelloMindConfig):
        super().__init__()
        if config.intermediate_size is None:
            # 如果升维参数为空，自己算一个，这是SwiGLU/GLU 系列 FFN常用的经验比例
            intermediate_size = int(config.hidden_size * 8 / 3)
            # 向上对齐到64的倍数
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)
        # SwiGLU类似于Gated Linear Unit变体：act(gate(x)) * up(x)
        # down_proj: intermediate -> hidden (用于投影回hidden维度)
        # 这是一个线性层：hidden_size -> intermediate_size，输入：x（形状 [B, T, H]），输出：gate_proj(x)（形状 [B, T, I]）
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # 压回去：intermediate_size -> hidden_size， [B, T, I] → 输出 [B, T, H]
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        # 第二条上投影：同样 hidden -> intermediate，输入 [B, T, H] → 输出 [B, T, I]
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        # ACT2FN是transformers里激活函数的映射表，支持'silu','gelu'等
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        """
        forward实现使用SwiGLU风格的门控激活：
        output = down_proj( act_fn(gate_proj(x)) * up_proj(x) )
        并在输出前应用dropout
        """
        gated = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))

# Block层数，每层都是Attention + FFN,但是block层数不等于注意力头数，注意力在每层的内部实现
class StackHelloMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: StackHelloMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.self_attn = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) 

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # 残差连接模式：先做LayerNorm -> Attention -> 残差相加 -> LayerNorm -> FFN -> 残差相加
        # 保存残差以供后续相加
        residual = hidden_states

        # 注意力子层：输入先归一化（RMSNorm），返回hidden_states和present_key_value（用于cache）
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),  # pre-norm
            position_embeddings,
            past_key_value,
            use_cache,
            attention_mask
        )

        # 注意力输出与残差相加
        hidden_states = hidden_states + residual

        # 前馈子层（post-attention layernorm）并相加
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

class MiniMindModel(nn.Module):
    def __init__(self, config: StackHelloMindConfig):
        super().__init__()
        self.config = config
        # 词表大小和block层数
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        # 将 token ID 转换为稠密向量表示
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        # 创建 8 个（或配置的层数）StackHelloMindBlock 实例
        self.layers = nn.ModuleList([StackHelloMindBlock(l, config) for l in range(self.num_hidden_layers)])
        # 最后一层归一化，在所有 Block 层之后应用
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.hidden_size // config.num_attention_heads,
                                                    end=config.max_position_embeddings, rope_base=config.rope_theta,
                                                    rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                **kwargs):
        # input_ids: [bsz, seq_len]
        batch_size, seq_length = input_ids.shape

        # 兼容性检查：某些框架会传入包含.layers属性的对象，视为不携带past信息
        if hasattr(past_key_values, 'layers'):
            past_key_values = None

        # past_key_values为每层的(past_k, past_v)列表，如果为None则创建与层数相同的None列表
        past_key_values = past_key_values or [None] * len(self.layers)

        # 计算start_pos：如果存在past，则start_pos为已有past序列长度
        # past_key_values[0] 形如 (k, v)，k.shape = [bsz, past_seq_len, n_kv_heads, head_dim]
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        # Embedding + dropout
        hidden_states = self.dropout(self.embed_tokens(input_ids))  # [bsz, seq_len, hidden]

        # 从注册的buffer中取出对应位置范围的cos/sin作为position_embeddings
        # self.freqs_cos/freqs_sin的shape为 [max_pos, head_dim]
        position_embeddings = (
            self.freqs_cos[start_pos:start_pos + seq_length],
            self.freqs_sin[start_pos:start_pos + seq_length]
        )

        # 逐层前向，通过zip把layer和对应的past_key_value配对
        presents = []
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)

        # 最后做归一化
        hidden_states = self.norm(hidden_states)

        return hidden_states, presents


class StackHelloMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = StackHelloMindConfig

    def __init__(self, config: StackHelloMindConfig = None):
        self.config = config or StackHelloMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.model.embed_tokens.weight = self.lm_head.weight

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                **args):
        h, past_kvs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        aux_loss = None  # 如果使用 MoE，需要从 model 返回 aux_loss
        # logits_to_keep用于在序列末尾保留一部分logits（用于截断或微调策略）
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep

        # 通过lm_head将hidden states投影到词表logits
        # h: [bsz, seq_len, hidden]
        logits = self.lm_head(h[:, slice_indices, :])

        # 使用PretrainedModel约定的输出容器CausalLMOutputWithPast
        output = CausalLMOutputWithPast(
            logits=logits,
            past_key_values=past_kvs,
            hidden_states=None,
            attentions=None
        )
        output.last_hidden_state = h
        output.aux_loss = aux_loss
        return output
