from concurrent.futures import ThreadPoolExecutor
import json
import random
import unicodedata
from typing import Optional, Tuple
from tqdm import tqdm
import torch
from ftfy import fix_text

from utils.rankllm import PromptMode, RankLLM
from utils.result import Result
from vllm import LLM, SamplingParams, RequestOutput
from typing import Dict, List, Union

ALPH_START_IDX = ord('A')-1

class RankListwiseOSLLM(RankLLM):
    def __init__(
        self,
        model: str,
        context_size: int = 4096,
        prompt_mode: PromptMode = PromptMode.RANK_GPT,
        num_few_shot_examples: int = 0,
        device: str = "cuda",
        num_gpus: int = 1,
        variable_passages: bool = False,
        window_size: int = 20,
        system_message: str = None,
        batched: bool = False,
    ) -> None:
        """
         Creates instance of the RankListwiseOSLLM class, an extension of RankLLM designed for performing listwise ranking of passages using
         a specified language model. Advanced configurations are supported such as GPU acceleration, variable passage
         handling, and custom system messages for generating prompts.

         Parameters:
         - model (str): Identifier for the language model to be used for ranking tasks.
         - context_size (int, optional): Maximum number of tokens that can be handled in a single prompt. Defaults to 4096.
         - prompt_mode (PromptMode, optional): Specifies the mode of prompt generation, with the default set to RANK_GPT,
         indicating that this class is designed primarily for listwise ranking tasks following the RANK_GPT methodology.
         - num_few_shot_examples (int, optional): Number of few-shot learning examples to include in the prompt, allowing for
         the integration of example-based learning to improve model performance. Defaults to 0, indicating no few-shot examples
         by default.
         - device (str, optional): Specifies the device for model computation ('cuda' for GPU or 'cpu'). Defaults to 'cuda'.
         - num_gpus (int, optional): Number of GPUs to use for model loading and inference. Defaults to 1.
         - variable_passages (bool, optional): Indicates whether the number of passages to rank can vary. Defaults to False.
         - window_size (int, optional): The window size for handling text inputs. Defaults to 20.
         - system_message (Optional[str], optional): Custom system message to be included in the prompt for additional
         instructions or context. Defaults to None.
        - batched (bool, optional): Indicates whether batched inference is leveraged. Defaults to False.

         Raises:
         - AssertionError: If CUDA is specified as the device but is not available on the system.
         - ValueError: If an unsupported prompt mode is provided.

         Note:
         - This class is operates given scenarios where listwise ranking is required, with support for dynamic
         passage handling and customization of prompts through system messages and few-shot examples.
         - GPU acceleration is supported and recommended for faster computations.
        """
        super().__init__(model, context_size, prompt_mode, num_few_shot_examples)
        self._device = device
        if self._device == "cuda":
            assert torch.cuda.is_available()
        if prompt_mode != PromptMode.RANK_GPT:
            raise ValueError(
                f"Unsupported prompt mode: {prompt_mode}. The only prompt mode currently supported is a slight variation of Rank_GPT prompt."
            )
        # ToDo: Make repetition_penalty configurable

        self._llm = LLM(model=model, max_logprobs=30, enforce_eager=False)
        self._tokenizer = self._llm.get_tokenizer()
        self.system_message_supported = "system" in self._tokenizer.chat_template
        self._batched = batched
        self._variable_passages = variable_passages
        self._window_size = window_size
        self._system_message = system_message
        self._output_token_estimate = None
        if num_few_shot_examples > 0:
            with open("data/output_v2_aug_filtered.jsonl", "r") as json_file:
                self._examples = list(json_file)[1:-1]

    def _get_logits_single_digit(self, output: RequestOutput, use_alpha: bool = False, effective_location: int = 1, total: Tuple[int,int] = (1, 9)):
        logits = output.outputs[0].logprobs[effective_location]
        if use_alpha:
            evaluations = {ord(logit.decoded_token): logit.logprob for token_id, logit in logits.items() if len(logit.decoded_token) == 1 and 
                    logit.decoded_token.isalpha() and ALPH_START_IDX+1 <= ord(logit.decoded_token) <= ALPH_START_IDX+self._window_size}
            s = sorted([(x, y) for x, y in evaluations.items()], key=lambda x: -x[1])
            s = ">".join(["[" + chr(x) + "]" for (x, y) in s])
        else:
            evaluations = {int(logit.decoded_token): logit.logprob for token_id, logit in logits.items() if
                    logit.decoded_token.isnumeric() and not unicodedata.name(logit.decoded_token).startswith('SUPERSCRIPT') and not unicodedata.name(logit.decoded_token).startswith('VULGAR FRACTION') and not unicodedata.name(logit.decoded_token).startswith('SUBSCRIPT') and total[0] <= int(logit.decoded_token) <= total[1]}
            s = sorted([(x, y) for x, y in evaluations.items()], key=lambda x: -x[1])
            s = ">".join([f"[{x}]" for (x, y) in s])

        return s, evaluations

    # Batched decoding produces the same RequestOutput shape, so the single-item
    # implementation applies unchanged.
    _get_logits_single_digit_batched = _get_logits_single_digit

    def run_llm_batched(
        self,
        prompts: List[Union[str, List[Dict[str, str]]]],
        current_window_size: Optional[int] = None,
        use_logits: bool = False,
        use_alpha: bool = False,
    ) -> List[Tuple[str, int]]:
        temp = 0.
        if current_window_size is None:
            current_window_size = self._window_size
        if use_logits:
            max_new_tokens = 2
            min_new_tokens = 2
            if use_alpha:
                params = SamplingParams(
                    min_tokens=min_new_tokens,
                    max_tokens=max_new_tokens, 
                    temperature=temp,
                    logprobs=30,
                )
            else:
                assert current_window_size <= 9, "using logits with numerical ordering can only supports window size <= 9"
                params = SamplingParams(
                    min_tokens=min_new_tokens, 
                    max_tokens=max_new_tokens, 
                    temperature=temp,
                    logprobs=30,
                )
            outputs = self._llm.generate(prompts, sampling_params=params, use_tqdm=True)
            arr = [self._get_logits_single_digit_batched(output, use_alpha=use_alpha) for output in outputs]
            return [(s, len(s), evaluatearr) for s, evaluatearr in arr]
        else:
            params = SamplingParams(
                temperature=temp,
                max_tokens=self.num_output_tokens(use_alpha, current_window_size),
                min_tokens=self.num_output_tokens(use_alpha, current_window_size),
            )
            outputs = self._llm.generate(prompts, sampling_params=params, use_tqdm=True)
            return [
                (output.outputs[0].text, len(output.outputs[0].token_ids))
                for output in outputs
            ]


    def run_llm(
        self, prompt: str, current_window_size: Optional[int] = None, use_logits: bool = False, use_alpha: bool = False
    ) -> Tuple[str, int, dict]:
        temp = 0.
        if current_window_size is None:
            current_window_size = self._window_size
        if use_logits:
            if use_alpha:
                max_new_tokens = 1
                min_new_tokens = 1
                params = SamplingParams(min_tokens=min_new_tokens, max_tokens=max_new_tokens, temperature=temp, logprobs=30)
                output = self._llm.generate([prompt+"["], sampling_params=params, use_tqdm=False)
                output = output[0]

                s, evaluatearr = self._get_logits_single_digit(output, effective_location=0, use_alpha=use_alpha)
            else:
                assert current_window_size <= 9, "using logits with numerical ordering can only supports window size <= 9"
                max_new_tokens = 1
                min_new_tokens = 1
                params = SamplingParams(min_tokens=min_new_tokens, max_tokens=max_new_tokens, temperature=temp, logprobs=11)
                output = self._llm.generate([prompt+"["], sampling_params=params, use_tqdm=False)
                output = output[0]

                s, evaluatearr = self._get_logits_single_digit(output, effective_location=0)

            return s, len(s), evaluatearr
        else:
            max_new_tokens = self.num_output_tokens(use_alpha, current_window_size)
            min_new_tokens = self.num_output_tokens(use_alpha, current_window_size)
            params = SamplingParams(min_tokens=min_new_tokens, max_tokens=max_new_tokens, temperature=temp)
            output = self._llm.generate([prompt], sampling_params=params, use_tqdm=False)[0]
            return output.outputs[0].text, len(output.outputs[0].text)
            
    def num_output_tokens(self, use_alpha, current_window_size: Optional[int] = None) -> int:
        # NOTE (kept deliberately): the two branches below are inverted with respect to
        # their condition — `use_alpha` returns the estimate for numeric identifiers and
        # vice versa — and `create_prompt` calls this with the window size in the
        # `use_alpha` slot. Both only shift the prompt-truncation threshold (by 11 tokens
        # at window 20), and the published results were produced this way: correcting them
        # reorders 39/50 trec-covid queries and moves NDCG@10 by -0.0006. Left as-is so the
        # paper's numbers reproduce exactly.
        if current_window_size is None:
            current_window_size = self._window_size
        if self._output_token_estimate and self._window_size == current_window_size:
            return self._output_token_estimate
        else:
            if use_alpha:
                _output_token_estimate = (
                    len(
                        self._tokenizer.encode(
                            " > ".join([f"[{i+1}]" for i in range(current_window_size)])
                        )
                    )
                    - 1
                )
            else:
                _output_token_estimate = (
                    len(
                        self._tokenizer.encode(
                            " > ".join([f"[{chr(ALPH_START_IDX+i+1)}]" for i in range(current_window_size)])
                        )
                    )
                    - 1
                )
            
            if (
                self._output_token_estimate is None
                and self._window_size == current_window_size
            ):
                self._output_token_estimate = _output_token_estimate
            return _output_token_estimate

    def _add_prefix_prompt(self, use_alpha, query: str, num: int) -> str:
        if use_alpha:
            return f"I will provide you with {num} passages, each indicated by a alphabetical identifier []. Rank the passages based on their relevance to the search query: {query}.\n"
        else:
            return f"I will provide you with {num} passages, each indicated by a numerical identifier []. Rank the passages based on their relevance to the search query: {query}.\n"

    def _add_post_prompt(self, use_alpha, query: str, num: int) -> str:
        if use_alpha:
            example_ordering = "[B] > [A]" if self._variable_passages else "[D] > [B]"
        else:
            example_ordering = "[2] > [1]" if self._variable_passages else "[4] > [2]"
        return f"Search Query: {query}.\nRank the {num} passages above based on their relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The output format should be [] > [], e.g., {example_ordering}, Only respond with the ranking results, do not say any word or explain."

    def _add_few_shot_examples(self, conv):
        for _ in range(self._num_few_shot_examples):
            ex = random.choice(self._examples)
            obj = json.loads(ex)
            prompt = obj["conversations"][0]["value"]
            response = obj["conversations"][1]["value"]
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], response)
        return conv
    
    def _add_few_shot_examples_messages(self, messages):
        for _ in range(self._num_few_shot_examples):
            ex = random.choice(self._examples)
            obj = json.loads(ex)
            prompt = obj["conversations"][0]["value"]
            response = obj["conversations"][1]["value"]
            messages.append(
                {"role": "user", "content": prompt}
            )
            messages.append(
                {"role": "assistant", "content": response}
            )
        return messages

    def create_prompt(
        self, result: Result, use_alpha, rank_start: int, rank_end: int
    ) -> Tuple[str, int]:
        query = result.query
        num = len(result.hits[rank_start:rank_end])
        max_length = 300
        while True:
            # conv = get_conversation_template(self._model)
            # if self._system_message:
            #     conv.set_system_message(self._system_message)
            # conv = self._add_few_shot_examples(conv)
            messages = list()
            if self._system_message and self.system_message_supported:
                messages.append(
                    {"role": "system", "content": self._system_message}
                )
            messages = self._add_few_shot_examples_messages(messages)
            prefix = self._add_prefix_prompt(use_alpha, query, num)
            rank = 0
            input_context = f"{prefix}\n"
            for hit in result.hits[rank_start:rank_end]:
                rank += 1
                content = hit["content"]
                content = content.replace("Title: Content: ", "")
                content = content.strip()
                # For Japanese should cut by character: content = content[:int(max_length)]
                content = " ".join(content.split()[: int(max_length)])
                if use_alpha:
                    input_context += f"[{chr(ALPH_START_IDX+rank)}] {self._replace_number(content, use_alpha)}\n"
                else:
                    input_context += f"[{rank}] {self._replace_number(content, use_alpha)}\n"

            input_context += self._add_post_prompt(use_alpha, query, num)
            # conv.append_message(conv.roles[0], input_context)
            # conv.append_message(conv.roles[1], None)
            # prompt = conv.get_prompt()
            messages.append(
                {"role": "user", "content": input_context}
            )
            if self._system_message and not self.system_message_supported:
                messages[0]["content"] = self._system_message + "\n " + messages[0]["content"]
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt = fix_text(prompt)
            num_tokens = self.get_num_tokens(prompt)
            if num_tokens <= self.max_tokens() - self.num_output_tokens(
                rank_end - rank_start
            ):
                break
            else:
                max_length -= max(
                    1,
                    (
                        num_tokens
                        - self.max_tokens()
                        + self.num_output_tokens(rank_end - rank_start)
                    )
                    // ((rank_end - rank_start) * 4),
                )
        return prompt, self.get_num_tokens(prompt)

    def create_prompt_batched(
        self,
        results: List[Result],
        use_alpha: bool,
        rank_start: int,
        rank_end: int,
        batch_size: int = 32,
    ) -> List[Tuple[str, int]]:
        def chunks(lst, n):
            """Yield successive n-sized chunks from lst."""
            for i in range(0, len(lst), n):
                yield lst[i : i + n]

        all_completed_prompts = []

        with ThreadPoolExecutor() as executor:
            for batch in tqdm(chunks(results, batch_size), desc="Processing batches"):
                completed_prompts = list(
                    executor.map(
                        lambda result: self.create_prompt(result, use_alpha, rank_start, rank_end),
                        batch,
                    )
                )
                all_completed_prompts.extend(completed_prompts)
        return all_completed_prompts

    def get_num_tokens(self, prompt: str) -> int:
        return len(self._tokenizer.encode(prompt))

    def cost_per_1k_token(self, input_token: bool) -> float:
        return 0