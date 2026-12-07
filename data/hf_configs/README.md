# HF config JSONs (no weights, no tokenizers)

Used by `--task lm --model hf-config:<name>` (src/tasks.py TokenLMTask): the model is built with
`AutoModelForCausalLM.from_config` (random weights, no download), so a cell measures the architecture's
compute and memory traffic, not its quality. The name is the file stem.

| file | source | how |
|---|---|---|
| smollm2-135m.json | https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/config.json | fetched verbatim 2026-12-02 |
| smollm2-360m.json | https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/main/config.json | fetched verbatim 2026-12-02 |
| qwen2.5-0.5b.json | https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/config.json | fetched verbatim 2026-12-02 |
| tinyllama-1.1b.json | https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/resolve/main/config.json | fetched verbatim 2026-12-02 |
| gemma-3-270m.json | google/gemma-3-270m (gated: HTTP 401 without login, none attempted) | written by hand from the published architecture: text-only Gemma3ForCausalLM, hidden 640, 18 layers, 4 heads, 1 KV head, head_dim 256, intermediate 2048, vocab 262144, max positions 32768, rope theta 1e6 (local 1e4), sliding window 512 (5 local : 1 global), tied embeddings |
| danube3-500m.json | https://huggingface.co/h2oai/h2o-danube3-500m-base/resolve/main/config.json | fetched verbatim 2026-12-04 (plain curl, no headers) |
| llama-160m.json | https://huggingface.co/JackFram/llama-160m/resolve/main/config.json | fetched verbatim 2026-12-04 (plain curl, no headers) |
| qwen3-0.6b.json | https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json | fetched verbatim 2026-12-04 (plain curl, no headers) |
| gemma-3-1b.json | google/gemma-3-1b-pt (gated: not fetched) | written by hand from the published architecture, with the key set of gemma-3-270m.json: text-only Gemma3ForCausalLM, hidden 1152, 26 layers, 4 heads, 1 KV head, head_dim 256, intermediate 6912, vocab 262144, max positions 32768, rope theta 1e6 (local 1e4), sliding window 512 (5 local : 1 global), tied embeddings |
| qwen3-0.25b.json | synthetic R8 training stem (`rev1_audit.py` `PROPOSED_LM_TRAIN_NEW["qwen3-0.25b"]`) | written by hand 2026-12-06 from template qwen3-0.6b.json: Qwen3ForCausalLM, hidden 640, 20 layers (max_window_layers 20), 10 heads, 5 KV heads, head_dim 128, intermediate 2048, vocab 151936, tied embeddings |
