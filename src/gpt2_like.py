import functools
import math
import torch
import torch.nn as nn
from dataclasses import dataclass

class Config:
    """The class which defines the configuration for the transformer model"""
    def __init__(self, n_ctx: int=1024, d_model: int=768, n_heads: int=12, d_mlp: int=3072, n_vocab: int=50257, n_blocks: int=12, ln_eps: float=1e-5):
        self.n_ctx = n_ctx
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_mlp = d_mlp
        self.n_vocab = n_vocab
        self.n_blocks = n_blocks
        self.ln_eps = ln_eps
    
    @property
    def d_head(self):
        return self.d_model // self.n_heads

class LayerNorm(nn.Module):
    """The Layer Normalization module for the transformer"""
    def __init__(self, cfg):
        super().__init__()
        self.ϵ = cfg.ln_eps

        self.γ = nn.Parameter(torch.ones(cfg.d_model))
        self.β = nn.Parameter(torch.zeros(cfg.d_model))

    def forward(self, x):
        μ = x.mean(dim=-1, keepdim=True)
        σ_2 = x.var(dim=-1, keepdim=True, unbiased=False)
        x̂ = (x - μ) / torch.sqrt(σ_2 + self.ϵ)
        return self.γ * x̂ + self.β

class MultiHeadAttention(nn.Module):
    """The Multi Head Attention module for the transformer"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.W_q = nn.Linear(cfg.d_model, cfg.d_model)
        self.W_k = nn.Linear(cfg.d_model, cfg.d_model)
        self.W_v = nn.Linear(cfg.d_model, cfg.d_model)
        self.W_o = nn.Linear(cfg.d_model, cfg.d_model)

        self.softmax = nn.Softmax(dim=-1)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(cfg.n_ctx, cfg.n_ctx), diagonal=1).bool(),
            persistent=False,
        )

    def _split_heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.cfg.n_heads, self.cfg.d_head).transpose(1, 2)

    def project_q(self, x):
        return self._split_heads(self.W_q(x))

    def project_k(self, x):
        return self._split_heads(self.W_k(x))

    def project_v(self, x):
        return self._split_heads(self.W_v(x))

    def attention_scores(self, Q, K):
        return Q @ K.transpose(-2, -1) / math.sqrt(self.cfg.d_head)

    def apply_causal_mask(self, scores):
        T_q, T_k = scores.shape[-2:]
        return scores.masked_fill(self.mask[:T_q, :T_k], float("-inf"))

    def attention_pattern(self, scores):
        return self.softmax(scores)

    def mix_values(self, pattern, V):
        return pattern @ V

    def merge_heads(self, z):
        B, H, T, d_head = z.shape
        return z.transpose(1, 2).contiguous().view(B, T, H * d_head)

    def project_out(self, z_merged):
        return self.W_o(z_merged)

class MultiLayerPerceptron(nn.Module):
    """The Multi Layer Perceptron module of the transformer"""
    def __init__(self, cfg):
        super().__init__()
        self.W_h1 = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.W_h2 = nn.Linear(cfg.d_mlp, cfg.d_model)

        self.gelu = nn.GELU(approximate="tanh")

    def up_project(self, x):
        return self.W_h1(x)

    def activate(self, h):
        return self.gelu(h)

    def down_project(self, h):
        return self.W_h2(h)

class TransformerBlock(nn.Module):
    """A singular block of the transformer"""
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = LayerNorm(cfg)
        self.mha = MultiHeadAttention(cfg)
        self.ln2 = LayerNorm(cfg)
        self.mlp = MultiLayerPerceptron(cfg)

def _fmt(a):
    return f"tensor{list(a.shape)}" if torch.is_tensor(a) else repr(a)


def instruction(fn):
    """Marks a Transformer method as one machine instruction; logged to model.trace when tracing is on."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        self._writes = []
        out = fn(self, *args, **kwargs)
        if self.tracing:
            call = ", ".join([_fmt(a) for a in args] + [f"{k}={_fmt(v)}" for k, v in kwargs.items()])
            wrote = ", ".join(f"{name}{list(shape)}" for name, shape in self._writes)
            self.trace.append(f"{fn.__name__}({call})" + (f"  ->  {wrote}" if wrote else ""))
        return out
    return wrapper


class Transformer(nn.Module):
    """The transformer class. It stores the machine state (resid and regs) and defines instructions for the user."""
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.E_w = nn.Embedding(cfg.n_vocab, cfg.d_model)
        self.UnE_w = nn.Linear(cfg.d_model, cfg.n_vocab, bias=False)
        self.E_p = nn.Embedding(cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_blocks)])
        self.ln_final = LayerNorm(cfg)

        self.UnE_w.weight = self.E_w.weight

        self.apply(self._init_weights)

        scaled_std = 0.02 / math.sqrt(2 * cfg.n_blocks)
        for block in self.blocks:
            nn.init.normal_(block.mha.W_o.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.W_h2.weight, mean=0.0, std=scaled_std)

        self.tracing = False
        self.trace = []
        self._writes = []
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.resid = None
        self.regs = {}

    def clear_trace(self):
        self.trace = []

    @staticmethod
    def _r(layer, name):
        return f"L{layer}.{name}"

    def _get_resid(self):
        if self.resid is None:
            raise RuntimeError("The residual stream is empty. Call process_embeddings(tokens) first.")
        return self.resid

    def _set_resid(self, x):
        self.resid = x
        self._writes.append(("resid", x.shape))
        return x

    def _read(self, reg):
        if reg not in self.regs:
            raise RuntimeError(
                f"Register '{reg}' is empty. Run the instruction that writes it first "
                f"(registers currently set: {sorted(self.regs) or 'none'})."
            )
        return self.regs[reg]

    def _write(self, reg, tensor):
        self.regs[reg] = tensor
        self._writes.append((reg, tensor.shape))
        return tensor

    def _into_resid(self, out, mode):
        if mode == "add":
            self._set_resid(self._get_resid() + out)
        elif mode == "write":
            self._set_resid(out)
        else:
            raise ValueError(f"mode must be 'add' or 'write', got {mode!r}")

    # ---------------------------------------------------- residual stream I/O
    @instruction
    def process_embeddings(self, tokens):
        """Start a new sequence: clears all registers, residual = token embeddings. tokens: (B, T) long."""
        self.reset()
        return self._set_resid(self.E_w(tokens))

    @instruction
    def add_positional_embeddings(self):
        """residual += learned positional embeddings for positions 0..T-1."""
        x = self._get_resid()
        pos = torch.arange(x.shape[1], device=x.device)
        return self._set_resid(x + self.E_p(pos))

    @instruction
    def get_residual_stream(self, clone=True):
        """Read the residual stream. clone=False returns the live tensor (edits in place affect the machine)."""
        x = self._get_resid()
        return x.clone() if clone else x

    @instruction
    def set_residual_stream(self, x):
        """Overwrite the residual stream, e.g. with a patched or steered tensor of shape (B, T, d_model)."""
        if x.dim() != 3 or x.shape[-1] != self.cfg.d_model:
            raise ValueError(f"expected shape (B, T, {self.cfg.d_model}), got {tuple(x.shape)}")
        return self._set_resid(x)

    @instruction
    def get_register(self, reg, clone=True):
        x = self._read(reg)
        return x.clone() if clone else x

    @instruction
    def set_register(self, reg, tensor):
        return self._write(reg, tensor)

    # ------------------------------------------------------------- attention
    @instruction
    def input_to_mha(self, layer):
        """resid -> ln1 -> register mha_in. (Does not modify the residual.)"""
        x = self.blocks[layer].ln1(self._get_resid())
        return self._write(self._r(layer, "mha_in"), x)

    @instruction
    def calculate_query(self, layer):
        x = self._read(self._r(layer, "mha_in"))
        return self._write(self._r(layer, "q"), self.blocks[layer].mha.project_q(x))

    @instruction
    def calculate_key(self, layer):
        x = self._read(self._r(layer, "mha_in"))
        return self._write(self._r(layer, "k"), self.blocks[layer].mha.project_k(x))

    @instruction
    def calculate_value(self, layer):
        x = self._read(self._r(layer, "mha_in"))
        return self._write(self._r(layer, "v"), self.blocks[layer].mha.project_v(x))

    @instruction
    def calculate_scores(self, layer):
        """q . k / sqrt(d_head) -> register scores (B, H, T, T), unmasked."""
        Q, K = self._read(self._r(layer, "q")), self._read(self._r(layer, "k"))
        return self._write(self._r(layer, "scores"), self.blocks[layer].mha.attention_scores(Q, K))

    @instruction
    def apply_causal_mask(self, layer):
        """scores -> masked_scores (future positions set to -inf)."""
        s = self._read(self._r(layer, "scores"))
        return self._write(self._r(layer, "masked_scores"), self.blocks[layer].mha.apply_causal_mask(s))

    @instruction
    def calculate_pattern(self, layer):
        """softmax(masked_scores) -> register pattern."""
        s = self._read(self._r(layer, "masked_scores"))
        return self._write(self._r(layer, "pattern"), self.blocks[layer].mha.attention_pattern(s))

    @instruction
    def mix_values(self, layer):
        """pattern @ v -> register z: per-head outputs (B, H, T, d_head), before the output projection."""
        P, V = self._read(self._r(layer, "pattern")), self._read(self._r(layer, "v"))
        return self._write(self._r(layer, "z"), self.blocks[layer].mha.mix_values(P, V))

    def calculate_attention(self, layer):
        """Macro: scores -> mask -> softmax -> mix values. Returns z."""
        self.calculate_scores(layer)
        self.apply_causal_mask(layer)
        self.calculate_pattern(layer)
        return self.mix_values(layer)

    @instruction
    def output_from_mha(self, layer, mode="add"):
        """Merge heads, apply W_o -> register mha_out, then add it to (or write it over) the residual."""
        mha = self.blocks[layer].mha
        z = self._read(self._r(layer, "z"))
        out = self._write(self._r(layer, "mha_out"), mha.project_out(mha.merge_heads(z)))
        self._into_resid(out, mode)
        return out

    # ------------------------------------------------------------------- MLP
    @instruction
    def input_to_mlp(self, layer):
        """resid -> ln2 -> register mlp_in. (Does not modify the residual.)"""
        x = self.blocks[layer].ln2(self._get_resid())
        return self._write(self._r(layer, "mlp_in"), x)

    @instruction
    def forward_to_hidden_layer(self, layer):
        """mlp_in -> W_h1 -> register hidden_pre (d_mlp wide, before the activation)."""
        x = self._read(self._r(layer, "mlp_in"))
        return self._write(self._r(layer, "hidden_pre"), self.blocks[layer].mlp.up_project(x))

    @instruction
    def apply_activation(self, layer):
        """GELU(hidden_pre) -> register hidden."""
        h = self._read(self._r(layer, "hidden_pre"))
        return self._write(self._r(layer, "hidden"), self.blocks[layer].mlp.activate(h))

    @instruction
    def get_from_hidden_layer(self, layer):
        """hidden -> W_h2 -> register mlp_out (back to d_model)."""
        h = self._read(self._r(layer, "hidden"))
        return self._write(self._r(layer, "mlp_out"), self.blocks[layer].mlp.down_project(h))

    @instruction
    def output_from_mlp(self, layer, mode="add"):
        """Add mlp_out to (or write it over) the residual."""
        out = self._read(self._r(layer, "mlp_out"))
        self._into_resid(out, mode)
        return out

    # ----------------------------------------------------------------- output
    @instruction
    def apply_final_layernorm(self):
        """resid -> ln_final -> register ln_final. (Does not modify the residual.)"""
        return self._write("ln_final", self.ln_final(self._get_resid()))

    @instruction
    def unembed(self):
        """ln_final -> UnE_w -> register logits (B, T, n_vocab)."""
        return self._write("logits", self.UnE_w(self._read("ln_final")))

    # ------------------------------------------------- standard programs (macros)
    def run_mha(self, layer):
        self.input_to_mha(layer)
        self.calculate_query(layer)
        self.calculate_key(layer)
        self.calculate_value(layer)
        self.calculate_attention(layer)
        return self.output_from_mha(layer)

    def run_mlp(self, layer):
        self.input_to_mlp(layer)
        self.forward_to_hidden_layer(layer)
        self.apply_activation(layer)
        self.get_from_hidden_layer(layer)
        return self.output_from_mlp(layer)

    def run_layer(self, layer):
        self.run_mha(layer)
        self.run_mlp(layer)

    def run(self, tokens):
        """The standard GPT-2 program, built entirely from the instructions above. Returns logits."""
        self.process_embeddings(tokens)
        self.add_positional_embeddings()
        for layer in range(self.cfg.n_blocks):
            self.run_layer(layer)
        self.apply_final_layernorm()
        return self.unembed()

@torch.no_grad()
def load_weights_from_hf(model, hf_model):
    """Copy a HuggingFace GPT2LMHeadModel's weights into the transformer."""
    sd = hf_model.state_dict()
    d = model.cfg.d_model

    model.E_w.weight.copy_(sd["transformer.wte.weight"])
    model.E_p.weight.copy_(sd["transformer.wpe.weight"])

    for i, block in enumerate(model.blocks):
        p = f"transformer.h.{i}."

        block.ln1.γ.copy_(sd[p + "ln_1.weight"])
        block.ln1.β.copy_(sd[p + "ln_1.bias"])
        block.ln2.γ.copy_(sd[p + "ln_2.weight"])
        block.ln2.β.copy_(sd[p + "ln_2.bias"])

        w_q, w_k, w_v = sd[p + "attn.c_attn.weight"].t().split(d, dim=0)
        b_q, b_k, b_v = sd[p + "attn.c_attn.bias"].split(d, dim=0)
        block.mha.W_q.weight.copy_(w_q); block.mha.W_q.bias.copy_(b_q)
        block.mha.W_k.weight.copy_(w_k); block.mha.W_k.bias.copy_(b_k)
        block.mha.W_v.weight.copy_(w_v); block.mha.W_v.bias.copy_(b_v)

        block.mha.W_o.weight.copy_(sd[p + "attn.c_proj.weight"].t())
        block.mha.W_o.bias.copy_(sd[p + "attn.c_proj.bias"])

        block.mlp.W_h1.weight.copy_(sd[p + "mlp.c_fc.weight"].t())
        block.mlp.W_h1.bias.copy_(sd[p + "mlp.c_fc.bias"])
        block.mlp.W_h2.weight.copy_(sd[p + "mlp.c_proj.weight"].t())
        block.mlp.W_h2.bias.copy_(sd[p + "mlp.c_proj.bias"])

    model.ln_final.γ.copy_(sd["transformer.ln_f.weight"])
    model.ln_final.β.copy_(sd["transformer.ln_f.bias"])
    return model
