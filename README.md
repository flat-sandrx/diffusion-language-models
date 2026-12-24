# Reinventing the wheel: Diffusion LMs compared to an autoregressive transformer LM trained from scratch

This project compares three language-generation paradigms trained from scratch: an autoregressive Transformer, Block Diffusion, and Set Diffusion. The comparison is the trade-off between sequential and parallel generation under the same architecture and token budget, in English and French, on continuation and infilling.

## Methodology
- Backbone: 8-layer pre-norm Transformer, `d_model=256`, 8 heads, FFN 1024, rotary positions, no dropout, untied embeddings (~32.05M params)
- Tokenizers: GPT-2 (English), Pagnol-small (French)
- Training: seq 512, batch 64, 20×1000 steps (655M tokens), AdamW `3e-4`, 5% warmup, weight decay 0.01, grad clip 1.0, bfloat16 autocast, seed 0
- Block: trained at size 4 and 16. Set: `S=8`, lookahead 16
- Eval: 1024 validation stories; 128-token continuation from the first sentence; 20% middle-span infill; temperature 1.0

## Dataset
- TinyStories (English) – https://huggingface.co/datasets/roneneldan/TinyStories
- LeCarnet (French) – https://huggingface.co/datasets/MaxLSB/LeCarnet

## Results
Generation PPL is scored by a frozen causal LM, and MAUVE by a featurizer: GPT-2 large for English, Pagnol-large and CamemBERT for French. Those perplexities are not comparable across languages. Block first-hitting unmasks one token per step.

### TinyStories
| Model | Decode | Gen PPL ↓ | dist-2 | MAUVE ↑ | tok/s | Infill chrF ↑ | BERT-F1 ↑ | infill tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | next token | 24.2 | 0.28 | 0.93 | 214 | 26.7 | 0.87 | 223 |
| Block | bs=1 | 42.6 | 0.30 | 0.86 | 145 | 19.6 | 0.86 | 58 |
| Block | bs=4, 4 steps | 48.3 | 0.31 | 0.82 | 223 | 19.9 | 0.86 | 60 |
| Block | bs=16, 16 steps | 66.1 | 0.33 | 0.64 | 204 | 20.5 | 0.87 | 247 |
| Block | bs=16, 4 steps | 3619 | 0.08 | 0.01 | 372 | 6.5 | 0.81 | 324 |
| Set | w=1 | 37.4 | 0.29 | 0.85 | 90 | 23.6 | 0.85 | 661 |
| Set | w=8, p=2 | 23.9 | 0.20 | 0.59 | 307 | 23.6 | 0.85 | 1094 |
| Set | w=8, p=4 | 124 | 0.30 | 0.04 | 319 | 23.5 | 0.85 | 638 |

### LeCarnet
| Model | Decode | Gen PPL ↓ | dist-2 | MAUVE ↑ | tok/s | Infill chrF ↑ | BERT-F1 ↑ | infill tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | next token | 31.2 | 0.25 | 0.93 | 225 | 29.1 | 0.87 | 226 |
| Block | bs=1 | 38.8 | 0.27 | 0.90 | 158 | 27.6 | 0.86 | 55 |
| Block | bs=4, 4 steps | 54.9 | 0.28 | 0.80 | 217 | 28.8 | 0.87 | 53 |
| Block | bs=16, 16 steps | 76.5 | 0.30 | 0.64 | 216 | 23.0 | 0.86 | 237 |
| Block | bs=16, 4 steps | 6305 | 0.08 | 0.00 | 372 | 7.0 | 0.80 | 349 |
| Set | w=1 | 34.8 | 0.25 | 0.91 | 107 | 22.5 | 0.82 | 711 |
| Set | w=8, p=2 | 46.6 | 0.20 | 0.82 | 315 | 22.5 | 0.82 | 1103 |
| Set | w=8, p=4 | 272 | 0.32 | 0.06 | 561 | 22.4 | 0.82 | 1026 |

Block infill is clipped to one trained block. AR infill continues from the prefix and does not see the suffix.

## Literature
- Arriola et al. (2025), Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models, ICLR 2025 https://arxiv.org/abs/2503.09573 
- Arriola and Kuleshov (2026), Set Diffusion: Interpolating Token Orderings Between Autoregression and Diffusion for Fast and Flexible Decoding, ICML 2026 https://arxiv.org/abs/2607.01775 
- Eldan and Li (2023), TinyStories: How Small Can Language Models Be and Still Speak Coherent English? https://arxiv.org/abs/2305.07759

