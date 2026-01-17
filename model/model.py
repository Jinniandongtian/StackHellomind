from transformers import PretrainedConfig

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

