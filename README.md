# LLM Inference from Scratch — a self-contained course

Eight Jupyter notebooks that take you from "I can call `model.generate()`" to building your own serving engine, GPU kernels and quantization methods. Each notebook explains the ideas, gives complete working code, and has exercises with hidden solutions plus a mini-project. You don't need any other resource.

## How to run

- **Google Colab:** upload a notebook (`File → Upload notebook`), then `Runtime → Change runtime type → T4 GPU`.
- **Kaggle:** `Create → New Notebook → File → Import Notebook`, then `Settings → Accelerator → GPU T4 x2` and turn **Internet on**.
- Run the cells top to bottom. Each notebook installs what it needs and writes its own helper modules (`minigpt.py`, `nanoserve.py`), so notebooks don't depend on each other's files.
- **Solutions** are collapsed cells titled "Solution". Double-click to reveal them; try the exercise first.
- Without a GPU, everything except the GPU-only cells still runs on CPU (slowly). Notebook 04's Triton kernels run in Triton's interpreter mode.
- Use a **T4**, not the Kaggle P100, for Notebook 04: Triton needs compute capability 7.0+.

## Syllabus (about 12–14 weeks at 8–10 hours a week)

| Notebook | Topic | You build | Time |
| --- | --- | --- | --- |
| 00_prerequisites | GPU basics, correct timing, memory math, transformer refresher | GPT-2 from scratch, loaded with real weights and matched to the reference | 1 week |
| 01_inference_fundamentals | Sampling, prefill vs decode, KV cache, GQA/MQA, streaming | Every sampling method; a KV cache from scratch; a streaming generator with TTFT/TPOT | 2 weeks |
| 02_performance | Rooflines, arithmetic intensity, overhead, serving metrics | A performance model that predicts TTFT/TPOT and is checked against measurements | 1 week |
| 03_quantization | Number formats, RTN, per-group, outliers, LLM.int8, SmoothQuant, GPTQ, AWQ, NF4 | A quantized GPT-2 with each method, evaluated by perplexity; bitsandbytes and llama.cpp on bigger models | 2 weeks |
| 04_kernels | GPU execution model, fusion, Triton, online softmax, FlashAttention, CUDA graphs | Triton softmax, LayerNorm, matmul, FlashAttention, a fused 4-bit GEMV; a static-cache CUDA-graph decoder | 2–3 weeks |
| 05_serving | Continuous batching, PagedAttention, chunked prefill, prefix caching, preemption, vLLM | **nanoserve**, a mini vLLM, plus a paged-attention Triton kernel; then vLLM itself | 2–3 weeks |
| 06_advanced | Speculative decoding, tensor/pipeline parallelism, KV quantization, MoE, constrained decoding, multi-LoRA, disaggregation | Exact speculative decoding (greedy, sampling, n-gram); real 2-GPU tensor parallelism | 2 weeks |
| 07_capstone | Putting it together | An OpenAI-compatible server, a load tester, a kernel upgrade, plus two open-ended projects with rubrics | 1–2 weeks |

## What was tested

Every non-GPU cell, including every exercise solution, was run on CPU with small randomly initialized GPT-2 models. That covers the model, KV cache, sampling, quantization (GPTQ/AWQ/NF4), all Triton kernels (interpreter mode), the serving engine in every scheduler configuration, speculative decoding, tensor parallelism across two real processes, and the HTTP server with its load tester. The checks compare results against reference implementations. GPU-only cells (CUDA graphs, timing comparisons, vLLM, bitsandbytes, llama.cpp) are marked in the text; library versions change, so if a third-party install fails, read the error first. vLLM in particular may need an older release on a T4.
