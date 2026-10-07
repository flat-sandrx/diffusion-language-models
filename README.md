# Reinventing the wheel: Diffusion LMs compared to an autoregressive transformer LM trained from scratch

This project will experimentally compare three language-generation paradigms: a standard autoregressive Transformer language model, Block Diffusion, and Set Diffusion. The main objective is to investigate the trade-off between sequential and parallel generation under the same environment/budget across two languages (English and Czech). Standard text generation and text infilling will be considered for the evaluation.

## Methodology
Three models with the same Transformer architecture, tokenizer, training data, and approximately equal training budgets will be implemented in PyTorch. The Transformer architecture itself will rely on standard PyTorch components, while the Block Diffusion and Set Diffusion masking/noising processes, training objectives, sampling procedures, and scheduling will be implemented as part of the project. 

Block and set sizes will be varied to study the transition between highly sequential and highly parallel generation. The models will be evaluated on language model quality, generated text quality, training cost, memory usage and generation speed.

## Dataset
- TinyStories – for training small language models from scratch and comparing different generation paradigms under limited compute. https://huggingface.co/datasets/roneneldan/TinyStories 
- Czech LM dataset - BUT-LCC https://huggingface.co/datasets/BUT-FIT/BUT-LCC and transfer to https://huggingface.co/spaces/CZLC/BenCzechMark

## Literature
- Arriola et al. (2025), Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models, ICLR 2025 https://arxiv.org/abs/2503.09573 
- Arriola and Kuleshov (2026), Set Diffusion: Interpolating Token Orderings Between Autoregression and Diffusion for Fast and Flexible Decoding, ICML 2026 https://arxiv.org/abs/2607.01775 
- Eldan and Li (2023), TinyStories: How Small Can Language Models Be and Still Speak Coherent English? https://arxiv.org/abs/2305.07759

