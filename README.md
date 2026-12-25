<div align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Logitless-Labs/Neurassemble/refs/heads/main/assets/logo_dark.png">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Logitless-Labs/Neurassemble/refs/heads/main/assets/logo.png">
      <img alt="Project logo" src="https://raw.githubusercontent.com/Logitless-Labs/Neurassemble/refs/heads/main/assets/logo.png" width="500">
    </picture>
</div>

**Neurassemble** is a Python library written in PyTorch for giving users fine-grained control over the transformer architecture of models. It is like assembly for transformers.

A neurassemble transformer doesn't do any operations by itself (not until you use any pre-built macros). You have explicit instructions to carry out each operation, in any order or inclusion you prefer. This enables trivial access to the residual stream and the intermediary computations, making mechanistic interpretation much easier.

Neurassemble is inspired by the similarity between the residual-stream view of transformers and the single-bus datapath processor architecture.

<div style="display: flex; gap: 100px;">

<img alt="Anthropic's Residual Stream Architecture" src="https://raw.githubusercontent.com/Logitless-Labs/Neurassemble/main/assets/residual_stream_anthropic.png" width="250">

<img alt="Single-bus Datapath Processor Architecture" src="https://raw.githubusercontent.com/Logitless-Labs/Neurassemble/main/assets/processor_arch.jpg" width="350">

</div>

## Installation and Usage

### Installation

```bash
pip install neurassemble
```

### Usage Example

```python
from transformers import GPT2LMHeadModel
from neurassemble.gpt2_like import Transformer, Config, load_weights_from_hf
import tiktoken
import torch

cfg = Config()
enc = tiktoken.get_encoding("gpt2")

hf_model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()

model = Transformer(cfg)
load_weights_from_hf(model, hf_model)

prompt = "The sky is"
tokens = torch.tensor([enc.encode(prompt)])

model.reset()

with torch.no_grad():
    model.process_embeddings(tokens)
    model.add_positional_embeddings()

    model.input_to_mha(0)
    model.calculate_query(0)
    model.calculate_key(0)
    model.calculate_value(0)
    model.calculate_scores(0)
    model.apply_causal_mask(0)
    model.calculate_pattern(0)
    model.mix_values(0)
    model.calculate_attention(0)
    model.output_from_mha(0)

    model.input_to_mlp(0)
    model.forward_to_hidden_layer(0)
    model.apply_activation(0)
    model.get_from_hidden_layer(0)
    model.output_from_mlp(0)

    for layer in range(1, cfg.n_blocks):
        model.run_layer(layer)

    model.apply_final_layernorm()
    logits = model.unembed()
```

## Documentation

Neurassemble is built around fine-grained control over the transformer architecture components i.e. Multi-Head Attention, Multi-Layer Perceptron, Embeddings and Layer Normalization.

The intermediary computations are stored in "registers" which are a part of the model state. The model state also consists of the residual stream, which can be read from and written to at any instant.

### Conventions

- `B` = batch size, `T` = sequence length, `C` = `d_model`, `H` = number of heads, `D` = `d_head` (GPT-2 Small: `C` = 768, `H` = 12, `D` = 64).

- `l` is a 0-based layer index. Per-layer registers live in `model.regs` under the key `L{l}.{name}`, e.g. `model.regs["L0.q"]`.

- `resid` is the residual stream, `model.resid`, shape `(B, T, C)`. It is not a register.

- Every instruction returns the tensor it produced. That tensor is the same live object stored in the register (or in `resid`).

### Registers

Registers hold the intermediate values of a forward pass. Each is written by exactly one instruction. You can read or overwrite any of them between instructions with `get_register` / `set_register` or directly through `model.regs`.

| Register | Shape | Holds | Written by | Read by |
| --- | --- | --- | --- | --- |
| `L{l}.mha_in` | `(B, T, C)` | `ln1(resid)`, the input to attention | `input_to_mha` | `calculate_query`, `calculate_key`, `calculate_value` |
| `L{l}.q` | `(B, H, T, D)` | queries | `calculate_query` | `calculate_scores` |
| `L{l}.k` | `(B, H, T, D)` | keys | `calculate_key` | `calculate_scores` |
| `L{l}.v` | `(B, H, T, D)` | values | `calculate_value` | `mix_values` |
| `L{l}.scores` | `(B, H, T, T)` | `q·k / sqrt(D)`, unmasked | `calculate_scores` | `apply_causal_mask` |
| `L{l}.masked_scores` | `(B, H, T, T)` | scores with future positions set to `-inf` | `apply_causal_mask` | `calculate_pattern` |
| `L{l}.pattern` | `(B, H, T, T)` | attention probabilities (softmax of `masked_scores`) | `calculate_pattern` | `mix_values` |
| `L{l}.z` | `(B, H, T, D)` | per-head outputs, before `W_o` | `mix_values` | `output_from_mha` |
| `L{l}.mha_out` | `(B, T, C)` | attention's contribution to the residual (after `W_o`) | `output_from_mha` | none (for inspection) |
| `L{l}.mlp_in` | `(B, T, C)` | `ln2(resid)`, the input to the MLP | `input_to_mlp` | `forward_to_hidden_layer` |
| `L{l}.hidden_pre` | `(B, T, d_mlp)` | MLP hidden layer before the activation | `forward_to_hidden_layer` | `apply_activation` |
| `L{l}.hidden` | `(B, T, d_mlp)` | MLP hidden layer after the activation | `apply_activation` | `get_from_hidden_layer` |
| `L{l}.mlp_out` | `(B, T, C)` | the MLP's contribution to the residual | `get_from_hidden_layer` | `output_from_mlp` |
| `ln_final` | `(B, T, C)` | final LayerNorm of the residual | `apply_final_layernorm` | `unembed` |
| `logits` | `(B, T, n_vocab)` | next-token logits | `unembed` | none (for inspection) |

**Registers are independent:** editing `mha_in` does not change `q`, `k` or `v` until you re-run those instructions. They persist until `reset()` or the next `process_embeddings`, so earlier layers stay inspectable while later layers run.

### Instructions

Each instruction does one step. "Reads" and "Writes" list the registers it touches; `resid` is the residual stream.

#### Residual stream and registers

| Instruction | Reads | Writes | What it does |
| --- | --- | --- | --- |
| `process_embeddings(tokens)` | `tokens` `(B, T)` | `resid`; clears all registers | Starts a new sequence: `resid = E_w(tokens)` |
| `add_positional_embeddings()` | `resid` | `resid` | `resid += E_p(positions)` |
| `get_residual_stream(clone=True)` | `resid` | nothing | Returns the residual (a clone, or the live tensor with `clone=False`) |
| `set_residual_stream(x)` | nothing | `resid` | Overwrites the residual with `x` `(B, T, C)` |
| `get_register(reg, clone=True)` | `regs[reg]` | nothing | Returns a register by full name, e.g. `"L0.q"` |
| `set_register(reg, tensor)` | nothing | `regs[reg]` | Overwrites a register |

#### Attention

| Instruction | Reads | Writes | What it does |
| --- | --- | --- | --- |
| `input_to_mha(l)` | `resid` | `mha_in` | `ln1(resid)` |
| `calculate_query(l)` | `mha_in` | `q` | Query projection, split into heads |
| `calculate_key(l)` | `mha_in` | `k` | Key projection, split into heads |
| `calculate_value(l)` | `mha_in` | `v` | Value projection, split into heads |
| `calculate_scores(l)` | `q`, `k` | `scores` | Scaled dot products |
| `apply_causal_mask(l)` | `scores` | `masked_scores` | Masks future positions with `-inf` |
| `calculate_pattern(l)` | `masked_scores` | `pattern` | Softmax over the last dimension |
| `mix_values(l)` | `pattern`, `v` | `z` | Weighted sum of values, per head |
| `output_from_mha(l, mode="add")` | `z`, `resid` | `mha_out`, `resid` | Merges heads, applies `W_o`, then adds the result to the residual |

#### MLP

| Instruction | Reads | Writes | What it does |
| --- | --- | --- | --- |
| `input_to_mlp(l)` | `resid` | `mlp_in` | `ln2(resid)` |
| `forward_to_hidden_layer(l)` | `mlp_in` | `hidden_pre` | Up-projection to `d_mlp` |
| `apply_activation(l)` | `hidden_pre` | `hidden` | GELU (tanh approximation) |
| `get_from_hidden_layer(l)` | `hidden` | `mlp_out` | Down-projection back to `C` |
| `output_from_mlp(l, mode="add")` | `mlp_out`, `resid` | `resid` | Adds `mlp_out` to the residual |

#### Output

| Instruction | Reads | Writes | What it does |
| --- | --- | --- | --- |
| `apply_final_layernorm()` | `resid` | `ln_final` | Final LayerNorm |
| `unembed()` | `ln_final` | `logits` | Projects to vocabulary logits |

**The `mode` argument:** `output_from_mha` and `output_from_mlp` take `mode="add"` (the normal residual connection, `resid = resid + out`) or `mode="write"` (`resid = out`). Use `"write"` for patching, and skip the call entirely to ablate a component.

### Macros

Macros are ordinary methods that call instructions in a fixed order. They do nothing you could not write by hand.

| Macro | Runs |
| --- | --- |
| `calculate_attention(l)` | `calculate_scores`, `apply_causal_mask`, `calculate_pattern`, `mix_values` |
| `run_mha(l)` | `input_to_mha`, `calculate_query/key/value`, `calculate_attention`, `output_from_mha` |
| `run_mlp(l)` | `input_to_mlp`, `forward_to_hidden_layer`, `apply_activation`, `get_from_hidden_layer`, `output_from_mlp` |
| `run_layer(l)` | `run_mha`, then `run_mlp` |
| `run(tokens)` | The whole GPT-2 forward pass; returns `logits` |

### Notes

- **Order matters.** An instruction whose input register is empty raises a `RuntimeError` that names the missing register. Calling `input_to_mha` before `process_embeddings` raises one about the empty residual stream.

- **Aliasing.** Registers and `resid` are live tensors, so an in-place edit such as `model.regs["L0.z"][:, 3] = 0` (ablating head 3) changes what later instructions read. `get_residual_stream` and `get_register` return clones unless you pass `clone=False`.

- **Gradients.** No instruction detaches or disables gradients. Wrap your program in `torch.no_grad()` for inference.

- **Tracing.** Set `model.tracing = True` to log each instruction and the registers it wrote to `model.trace`; `model.clear_trace()` empties the log.

## Architectures / Models supported

The only architecture supported for now is a GPT-2-like architecture for now. Changes in the quantity of blocks, heads etc. is supported. 

Support for Llama-like architectures is planned.
