"""Batched remote GPU inference. Importing this module does not load a model."""

import time


class VLLMBackend:
    def __init__(self, model, revision, download_dir, max_model_len=16384, max_num_seqs=8):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        from huggingface_hub import snapshot_download
        self.sampling_type = SamplingParams
        self.structured_type = StructuredOutputsParams
        self.model, self.revision = model, revision
        self.max_model_len = max_model_len
        start = time.perf_counter()
        snapshot = snapshot_download(model, revision=revision, cache_dir=download_dir,
                                     local_files_only=True)
        self.engine = LLM(model=snapshot, tokenizer=snapshot, download_dir=download_dir,
                          dtype='bfloat16', max_model_len=max_model_len,
                          max_num_seqs=max_num_seqs, gpu_memory_utilization=0.88,
                          enable_prefix_caching=True, enforce_eager=True)
        self.tokenizer = self.engine.get_tokenizer()
        self.load_seconds = time.perf_counter() - start

    def encode(self, messages):
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   enable_thinking=False)

    def generate(self, requests):
        """Each request supplies exact prompt tokens, seed and output allowance."""
        prompts = [{'prompt_token_ids': r['prompt_token_ids']} for r in requests]
        params = [self.sampling_type(temperature=0.7, top_p=0.8, top_k=20,
                                    seed=r['seed'], max_tokens=r['max_tokens'],
                                    structured_outputs=self.structured_type(
                                        json=r['response_schema'], disable_any_whitespace=True)) for r in requests]
        start = time.perf_counter()
        outputs = self.engine.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        return [{'text': o.outputs[0].text, 'input_tokens': len(o.prompt_token_ids),
                 'output_tokens': len(o.outputs[0].token_ids),
                 'finish_reason': o.outputs[0].finish_reason,
                 'batch_wall_seconds': elapsed, 'batch_size': len(outputs)} for o in outputs]
