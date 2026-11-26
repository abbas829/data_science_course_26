"""part26_debugging_laboratory.py
Part 26:
- Production Debugging Laboratory: 30 Realistic Fine-Tuning Post-Mortems
- Symptoms, Root Causes, Diagnostic Checks, Step-by-Step Solutions, and Prevention Strategies
"""

def get_cells():
    cells = []

    cells.append(("markdown", """# PART 26 — Production Debugging Laboratory (30 Real-World Incidents)

When training and adapting large language models in enterprise settings, subtle errors in tokenization, masking, hardware precision, or adapter configurations can cause silent failure, numerical instability, or massive resource waste.

Below are **30 comprehensive engineering post-mortems**. Each scenario details the observable symptoms, root causes, diagnostic commands, concrete solutions, and long-term prevention strategies.
"""))

    # Incidents 1 to 15
    cells.append(("markdown", """### Incidents 1 through 15: Tokenization, Loss Formulation & Convergence Failures

#### Incident 1: Tokenizer & Model Vocabulary Mismatch
- **Symptoms:** Loss plateaus immediately at high values; generated text is unintelligible gibberish; occasional `IndexError: index out of range in embedding lookup`.
- **Root Cause:** Fine-tuning script loaded a generic tokenizer (e.g., standard LLaMA-2) for a fine-tuned or extended-vocabulary base model (e.g., CodeLlama with 32,016 tokens). Token IDs reference incorrect embeddings.
- **Diagnostic Check:** Compare `model.config.vocab_size` against `len(tokenizer)`. Ensure `model.get_input_embeddings().weight.shape[0] == len(tokenizer)`.
- **Solution:** Re-initialize tokenizer strictly from the model repository or resize embeddings: `model.resize_token_embeddings(len(tokenizer))`.
- **Prevention Strategy:** Add an assertion in CI/CD training pipelines verifying vocabulary equality before initializing the optimizer.

#### Incident 2: Incorrect Chat Template & Role Deserialization
- **Symptoms:** Fine-tuned assistant begins generating both user questions and assistant answers simultaneously; fails to halt generation.
- **Root Cause:** Chat template delimiter tokens (e.g., `<|im_start|>`) were not registered as special tokens and were tokenized as multiple ordinary subwords, preventing the model from recognizing turn boundaries.
- **Diagnostic Check:** Print `tokenizer.tokenize("<|im_start|>")`. If it emits multiple IDs (e.g., `['<', '|', 'im', '_', 'start', '|', '>']`), the template is broken.
- **Solution:** Use `tokenizer.apply_chat_template(messages, tokenize=True)` and ensure role delimiters are added via `tokenizer.add_special_tokens()`.
- **Prevention Strategy:** Unit test chat serialization on multi-turn conversations and inspect token ID round-trips before training.

#### Incident 3: Missing EOS Token in Training Targets
- **Symptoms:** During deployment, the fine-tuned model never stops generating text, repeating phrases or generating unrelated text until hitting `max_new_tokens`.
- **Root Cause:** Training targets were formatted without appending `tokenizer.eos_token`. The loss function never penalized failing to terminate generation.
- **Diagnostic Check:** Inspect the last non-padding token ID of training sequences: `assert labels[-1] == tokenizer.eos_token_id`.
- **Solution:** Always concatenate `tokenizer.eos_token` to the end of every assistant demonstration.
- **Prevention Strategy:** Implement automated linting on dataset records rejecting any target missing the EOS delimiter.

#### Incident 4: Left vs. Right Padding Misconfiguration in Decoder-Only Models
- **Symptoms:** In causal decoder-only generation, batched generation emits gibberish for all samples except the longest sequence in the batch.
- **Root Cause:** In causal generation, padding must be placed on the **left** (`tokenizer.padding_side = 'left'`) so prompt tokens align at the end of the context immediately preceding the first generated token. Right padding places pad tokens between prompt and generated tokens.
- **Diagnostic Check:** Check `tokenizer.padding_side`.
- **Solution:** For training causal LMs, use right padding (with loss masking). For **inference generation**, strictly configure `tokenizer.padding_side = 'left'`.
- **Prevention Strategy:** Explicitly set `tokenizer.padding_side` based on execution phase (training vs inference).

#### Incident 5: Silent Truncation of Target Responses
- **Symptoms:** Model generates abrupt, syntactically incomplete code blocks or truncated sentences.
- **Root Cause:** Setting `max_seq_length=512` on long prompt-response pairs silently truncated the end of assistant answers (including code closing tags and EOS).
- **Diagnostic Check:** Compute `max([len(tokenizer.encode(t)) for t in dataset])` and compare with `max_seq_length`.
- **Solution:** Filter or rewrite overly verbose prompts; dynamically increase `max_seq_length` to cover the 99th percentile of response lengths.
- **Prevention Strategy:** Log a warning whenever a target response is truncated during dataset tokenization.

#### Incident 6: Attention Mask Inversion (Unmasked Padding)
- **Symptoms:** Loss drops artificially low, but generation quality deteriorates rapidly.
- **Root Cause:** Attention mask passed `0` for active tokens and `1` for padding, causing self-attention to attend to meaningless zero pads while ignoring text tokens.
- **Diagnostic Check:** Verify attention mask conventions: standard PyTorch/HF requires `1` for valid tokens and `0` for padding.
- **Solution:** Fix mask generator: `attention_mask = (input_ids != pad_token_id).long()`.
- **Prevention Strategy:** Validate attention masks on synthetic tensors with known padding positions.

#### Incident 7: Off-By-One Target Label Alignment in Causal LM Loss
- **Symptoms:** Training loss remains permanently stuck around $\ln(V) \approx 10.4$; model emits random tokens.
- **Root Cause:** Labels were not shifted by one position relative to inputs ($x_{1:T-1} \to x_{2:T}$), forcing the model to predict the *current* token rather than the *next* token.
- **Diagnostic Check:** Verify shift logic in loss computation: `shift_logits = logits[..., :-1, :]`, `shift_labels = labels[..., 1:]`.
- **Solution:** Rely on standard framework causal heads (e.g., `AutoModelForCausalLM`) which handle label shifting internally.
- **Prevention Strategy:** Run a 1-step sanity check on a 5-token repeated string (`"test test test test test"`); loss must approach zero in $< 5$ iterations.

#### Incident 8: Catastrophic Response-Only Masking Overwrite
- **Symptoms:** Training step executes, but gradients are completely zero (`||grad|| = 0.0`); loss is reported as `NaN` or `0.0`.
- **Root Cause:** The label masking function erroneously assigned `-100` to **all** tokens, including the assistant response. The cross-entropy denominator ($\sum m_t$) evaluated to 0.
- **Diagnostic Check:** Assert that `(labels != -100).sum() > 0` for every batch.
- **Solution:** Verify the assistant token ID delimiter check in the label masking function.
- **Prevention Strategy:** Add an assertion in the collator raising `ValueError` if an entire sequence has zero active loss tokens.

#### Incident 9: NaN Training Loss During FP16 Mixed Precision Training
- **Symptoms:** Loss suddenly spikes to infinity and transforms permanently into `NaN`; all adapter weights become `NaN`.
- **Root Cause:** FP16 dynamic range overflow (maximum representable value is $65,504$). Large activation spikes in self-attention or LayerNorm exceed FP16 range.
- **Diagnostic Check:** Inspect gradient norms: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
- **Solution:** Switch from FP16 to **BF16 (Bfloat16)**, which shares the identical 8-bit dynamic exponent range as FP32 (up to $3.4 \times 10^{38}$).
- **Prevention Strategy:** Default to `bf16=True` on modern NVIDIA GPUs (Ampere, Hopper, Ada Lovelace).

#### Incident 10: Exploding Gradients in Dense MLP Projections
- **Symptoms:** Loss oscillates wildly epoch-to-epoch; perplexity climbs from 4.0 to 1,500.0.
- **Root Cause:** High initial learning rate combined with unclipped gradients.
- **Diagnostic Check:** Log gradient norm `||g||` to TensorBoard / W&B.
- **Solution:** Set `max_grad_norm = 0.3` or `1.0` in `TrainingArguments`.
- **Prevention Strategy:** Always combine AdamW with gradient clipping and linear warmup.

#### Incident 11: Rapid Overfitting on Small Instruction Sets (< 100 Samples)
- **Symptoms:** Training loss falls to near zero ($\mathcal{L} < 0.1$), but validation loss climbs steeply; test perplexity degrades.
- **Root Cause:** Training too many epochs (e.g., $> 10$ epochs) on a tiny dataset; LoRA rank too high ($r=64$).
- **Diagnostic Check:** Compare training loss vs. validation loss curve divergence.
- **Solution:** Reduce LoRA rank to $r=4$ or $r=8$; add LoRA dropout ($p=0.10$); stop training at $2 - 3$ epochs; introduce weight decay ($0.1$).
- **Prevention Strategy:** Set up automated EarlyStopping callbacks monitoring `val_loss`.

#### Incident 12: Underfitting Due to Excessively Small Learning Rate
- **Symptoms:** Model fails to learn new formatting after 5 epochs; validation loss decreases by $< 1\%$.
- **Root Cause:** Applying full fine-tuning learning rates (e.g., $10^{-6}$) to LoRA adapters. LoRA requires $10\times - 50\times$ higher learning rates ($10^{-4}$ to $2 \times 10^{-4}$) because only a tiny parameter subset is receiving updates.
- **Diagnostic Check:** Check configured learning rate.
- **Solution:** Increase LoRA learning rate to $1\text{e-}4$ or $2\text{e-}4$.
- **Prevention Strategy:** Follow standard PEFT recipes: $2\text{e-}4$ for 7B/13B LoRA adapters.

#### Incident 13: Catastrophic Forgetting of General Commonsense Knowledge
- **Symptoms:** Model achieves 95% on internal SQL extraction task, but completely loses the ability to write basic English sentences or perform arithmetic.
- **Root Cause:** Training exclusively on domain SQL pairs without regularization or general replay data.
- **Diagnostic Check:** Evaluate model on general MMLU or GSM8K benchmarks before and after fine-tuning.
- **Solution:** Mix in $10\% - 20\%$ general instruction data (e.g., SlimOrca or OpenHermes) into the training mixture; restrict updates to LoRA adapters rather than full weights.
- **Prevention Strategy:** Adopt PEFT instead of full fine-tuning for narrow downstream tasks.

#### Incident 14: Learning Rate Warmup Omission Causing Weight Disruption
- **Symptoms:** Loss spikes violently on step 1 of training, permanently degrading pretrained embeddings.
- **Root Cause:** Applying peak learning rate immediately when optimizer states (momentum/variance) are uninitialized.
- **Diagnostic Check:** Verify `warmup_ratio > 0.0` or `warmup_steps > 0`.
- **Solution:** Configure linear warmup for the first $3\% - 5\%$ of total training steps.
- **Prevention Strategy:** Enforce `warmup_ratio=0.03` as a default standard.

#### Incident 15: Out-of-Memory (CUDA OOM) During Backward Pass
- **Symptoms:** Training halts abruptly with `torch.cuda.OutOfMemoryError: CUDA out of memory`.
- **Root Cause:** Physical batch size too large for GPU VRAM; activations exceed memory during backpropagation.
- **Diagnostic Check:** Run `nvidia-smi` to inspect peak memory allocation.
- **Solution:** Reduce per-device batch size to $1$ or $2$; enable **Gradient Accumulation** (`gradient_accumulation_steps=8`); enable **Gradient Checkpointing** (`model.gradient_checkpointing_enable()`).
- **Prevention Strategy:** Use FlashAttention-2 (`attn_implementation="flash_attention_2"`) to reduce activation memory from $O(S^2)$ to $O(S)$.
"""))

    # Incidents 16 to 30
    cells.append(("markdown", """### Incidents 16 through 30: PEFT, QLoRA, Hardware & Serving Failures

#### Incident 16: CPU Training Extremely Slow
- **Symptoms:** Each training step takes 45 seconds; estimated completion time is 3 weeks.
- **Root Cause:** Attempting to train large models or full attention matrices on CPU without quantization or SIMD optimization.
- **Diagnostic Check:** Profile step duration.
- **Solution:** Use lightweight educational architectures on CPU (as done in this notebook); for production models, utilize quantized LoRA on cloud GPU runtimes.
- **Prevention Strategy:** Establish compute budgets prior to training.

#### Incident 17: Gradient Accumulation Scaling Failure
- **Symptoms:** Loss fluctuates wildly when changing `gradient_accumulation_steps`.
- **Root Cause:** Loss was not divided by `accumulation_steps` before backprop, effectively multiplying the learning rate by the accumulation factor.
- **Diagnostic Check:** Ensure `loss = loss / accumulation_steps` before `loss.backward()`.
- **Solution:** Use standard training harnesses (TRL / Hugging Face Trainer) which automatically normalize accumulated gradients.
- **Prevention Strategy:** Standardize on battle-tested training libraries rather than handwritten accumulation loops.

#### Incident 18: LoRA Target Module Mismatch
- **Symptoms:** `ValueError: Target modules ['q_proj', 'v_proj'] not found in the base model`.
- **Root Cause:** Target module names vary across model architectures (e.g., LLaMA uses `q_proj`, while GPT-2 uses `c_attn`, and ChatGLM uses `query_key_value`).
- **Diagnostic Check:** Print model layer names: `[n for n, _ in model.named_modules()]`.
- **Solution:** Update `target_modules` in `LoraConfig` to match the target architecture's exact projection names.
- **Prevention Strategy:** Use `target_modules="all-linear"` in modern PEFT to automatically target all linear layers safely.

#### Incident 19: LoRA Rank ($r$) and Alpha ($\alpha$) Scaling Misconfiguration
- **Symptoms:** Changing rank from $r=8$ to $r=64$ causes loss to diverge.
- **Root Cause:** Alpha was kept at $\alpha=16$ while rank increased to 64, reducing the scaling factor $\frac{\alpha}{r}$ from $2.0$ to $0.25$, drastically dampening the effective update.
- **Diagnostic Check:** Inspect ratio $\frac{\alpha}{r}$.
- **Solution:** Maintain a constant ratio, e.g., $\alpha = 2r$.
- **Prevention Strategy:** Follow the convention $\alpha = 2r$ across all rank exploration experiments.

#### Incident 20: Adapter Dimension Mismatch on Reload
- **Symptoms:** `RuntimeError: Error(s) in loading state_dict for PeftModel: size mismatch for base_model.model...`.
- **Root Cause:** Attempting to load a LoRA adapter trained with rank $r=16$ into a model configured with rank $r=8$.
- **Diagnostic Check:** Check `adapter_config.json` in the saved adapter folder to confirm target rank and hidden dimensions.
- **Solution:** Load adapter using the exact configuration saved during training.
- **Prevention Strategy:** Save the `adapter_config.json` alongside adapter weights automatically using `save_pretrained()`.

#### Incident 21: Weight Merge Numerical Drift
- **Symptoms:** Merged model outputs diverge from unmerged base+adapter predictions: $\max |y_{\text{merged}} - y_{\text{adapter}}| > 0.05$.
- **Root Cause:** Merging FP16 adapter weights into an INT8/INT4 quantized base model directly without dequantizing to full precision first.
- **Diagnostic Check:** Verify base model precision before executing `merge_and_unload()`.
- **Solution:** Always dequantize base model to FP16/BF16 before fusing LoRA weights: `model = model.dequantize(); model.merge_and_unload()`.
- **Prevention Strategy:** Never execute in-place weight fusion on quantized base tensors.

#### Incident 22: QLoRA `bitsandbytes` CUDA Incompatibility
- **Symptoms:** `ImportError: libcudart.so: cannot open shared object file` or `bitsandbytes was compiled without GPU support`.
- **Root Cause:** Running QLoRA on a CPU-only environment or mismatch between installed CUDA runtime and `bitsandbytes` wheel.
- **Diagnostic Check:** Run `python -m bitsandbytes` to verify CUDA binding.
- **Solution:** Install the specific precompiled binary matching system CUDA: `pip install bitsandbytes --upgrade`. On CPU, fall back to standard PEFT.
- **Prevention Strategy:** Validate GPU dependencies in automated staging scripts.

#### Incident 23: Double Quantization Constant Corruption
- **Symptoms:** Severe degradation in generation quality immediately after quantizing weights with QLoRA.
- **Root Cause:** Corrupted block-size scaling constants in Double Quantization during serialization.
- **Diagnostic Check:** Inspect weights before and after dequantization on a known test tensor.
- **Solution:** Re-install latest `bitsandbytes` and ensure standard block size of 64 for 4-bit weights.
- **Prevention Strategy:** Retain standard tested configurations (`bnb_4bit_use_double_quant=True`).

#### Incident 24: Model Checkpoint Corruption During Preemption
- **Symptoms:** `EOFError: Ran out of input` or `tarfile.ReadError` when resuming training from checkpoint.
- **Root Cause:** Cloud spot instance was terminated mid-write while writing checkpoint to disk.
- **Diagnostic Check:** Verify checkpoint file size against preceding epoch checkpoints.
- **Solution:** Save checkpoints to a temporary directory first and execute an atomic rename (`shutil.move`) once serialization is 100% complete.
- **Prevention Strategy:** Configure atomic checkpoint saving and maintain the last 2 checkpoints (`save_total_limit=2`).

#### Incident 25: Dataset Leakage Between Train and Test Splits
- **Symptoms:** Test perplexity is artificially low (1.05), but live production accuracy is abysmal (40%).
- **Root Cause:** Random splitting divided variations of the same prompt template across train and test sets (Template Leakage).
- **Diagnostic Check:** Measure $n$-gram jaccard similarity between train and test sets.
- **Solution:** Execute Group-Based splitting based on source document IDs or prompt templates.
- **Prevention Strategy:** Enforce group-aware partitioning in dataset preprocessing.

#### Incident 26: Duplicate Training Records Causing Mode Collapse
- **Symptoms:** Model responds with identical repetitive answers regardless of user prompt variation.
- **Root Cause:** Scraped dataset contained 5,000 exact duplicates of a single FAQ response.
- **Diagnostic Check:** Run `df.duplicated(subset=['output']).sum()`.
- **Solution:** Apply deduplication (e.g., MinHash LSH or exact string hashing) before training.
- **Prevention Strategy:** Enforce deduplication as a non-bypassable CI stage.

#### Incident 27: Cross-Entropy Loss Masking Denominator Zero Division
- **Symptoms:** Step loss evaluates to `NaN` intermittently every few batches.
- **Root Cause:** Occasional short sequences contained zero assistant response tokens (e.g., prompt-only record). Dividing by $\sum m_t = 0$ produced `NaN`.
- **Diagnostic Check:** Filter dataset for records where target response is empty.
- **Solution:** Guard division: `loss = sum_loss / max(sum_mask, 1.0)`.
- **Prevention Strategy:** Filter out prompt-only sequences during dataset validation.

#### Incident 28: Base Model and Adapter Version Drift
- **Symptoms:** Loading adapter throws missing key errors or generates repetitive junk.
- **Root Cause:** Adapter was trained on `meta-llama/Llama-2-7b-hf`, but loaded into `meta-llama/Llama-2-7b-chat-hf` (which has different base weights).
- **Diagnostic Check:** Inspect `base_model_name_or_path` in `adapter_config.json`.
- **Solution:** Ensure base model checkpoint matches the exact repository tag used during training.
- **Prevention Strategy:** Record the base model Git commit hash in the training metadata manifest.

#### Incident 29: Inverted Prompt-Response Role Assignment
- **Symptoms:** Model repeats the user prompt when queried and expects the user to provide the answer.
- **Root Cause:** Data ingestion script swapped `instruction` and `output` columns.
- **Diagnostic Check:** Inspect 5 sample decoded training records visually before initiating backpropagation.
- **Solution:** Reverse column mapping in dataset ingestion pipeline.
- **Prevention Strategy:** Visual inspection of decoded training tensors is mandatory before launching long training jobs.

#### Incident 30: Loss Plateau Due to Frozen Adapter Weights
- **Symptoms:** Training executes with zero errors, but loss remains strictly identical across 10 epochs.
- **Root Cause:** After attaching LoRA, `adapter.requires_grad_(False)` was accidentally called, freezing both base and adapter parameters.
- **Diagnostic Check:** Print `sum(p.numel() for p in model.parameters() if p.requires_grad)`. Must be $> 0$.
- **Solution:** Ensure adapter matrices have `requires_grad=True`.
- **Prevention Strategy:** Add an assertion in the training harness: `assert count_trainable_params(model) > 0`.
"""))

    return cells
