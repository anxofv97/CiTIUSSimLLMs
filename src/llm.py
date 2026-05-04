from typing import Tuple, List, Optional
import re
import torch
import os
import logging
from openai_harmony import (
    HarmonyEncodingName,
    load_harmony_encoding,
    Conversation,
    Message,
    Role,
    SystemContent,
    DeveloperContent,
    ReasoningEffort
)
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

class LazyLLM:
    """
    Simple class to use an LLM with lazy loading.

    Supports four models (selected by `model_name`):
      - "gpt": uses openai/gpt-oss-20b and the Harmony encoding
      - "qwen3": uses Qwen/Qwen3-4B-Instruct-2507
      - "mistral": uses mistralai/Mistral-7B-Instruct-v0.3
      - "gemma": uses google/gemma-3-1b-it

    """
    def __init__(self, model_name: str = "gpt", device: Optional[str] = None, reasoning_effort: str = "medium"):
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        # GPT only
        self.encoding = None  
        self.reasoning_enum = None
        if reasoning_effort == "low":
            self.reasoning_enum = ReasoningEffort.LOW
        elif reasoning_effort == "medium":
            self.reasoning_enum = ReasoningEffort.MEDIUM
        else:
            self.reasoning_enum = ReasoningEffort.HIGH

        # Conversation histories
        self._gpt_history: List[Message] = []
        self._qwen_history: List[dict] = []
        self._mistral_history: List[dict] = []
        self._gemma_history: List[dict] = []

    def _initialize_model(self):
        """Load tokenizer and model into memory"""
        if self.model_name == "gpt":
            model_name_hf = "openai/gpt-oss-20b"
            print(f"Loading model {model_name_hf} in {self.device}...")
            self.encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_hf)
            max_memory = {
                0: "28GiB",
                "cpu": "48GiB"
            }
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_hf,
                torch_dtype="auto",
                device_map="auto",
                max_memory=max_memory
            )
        elif self.model_name == "qwen3":
            model_name_hf = "Qwen/Qwen3-4B-Instruct-2507"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_hf)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_hf,
                torch_dtype=torch.float16,
                device_map="auto",
                offload_folder="offload_dir",
                offload_state_dict=True
            )
        elif self.model_name == "mistral":
            model_name_hf = "mistralai/Mistral-7B-Instruct-v0.3"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_hf)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_hf,
                torch_dtype=torch.float16,
                device_map="auto",
                offload_folder="offload_dir",
                offload_state_dict=True
            )
        elif self.model_name == "gemma":
            # For gemma usage, a HuggingFace token is required (also, the account associated with the token must have accepted T&Cs for the model)
            try:
                hf_token = os.environ.get("HF_TOKEN")
            except Exception:
                hf_token = None
            if hf_token:
                model_name_hf = "google/gemma-3-1b-it"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name_hf, token=hf_token)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name_hf,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    offload_folder="offload_dir",
                    offload_state_dict=True,
                    token=hf_token
                )
            else:
                raise ValueError("HuggingFace token is required to load gemma model. Set it in the HF_TOKEN environment variable.")

    def reset_conversation(self, instructions: Optional[str] = None):
        """
        Reset/set the conversation state.

        Args:
            instructions: system instructions text (optional)
        """
        if self.model_name == "gpt":
            self._gpt_history = []
            # Add base SystemContent. If there are instructions, add them as DeveloperContent
            self._gpt_history.append(Message.from_role_and_content(Role.SYSTEM, SystemContent.new().with_reasoning_effort(self.reasoning_enum)))
            if instructions:
                self._gpt_history.append(
                    Message.from_role_and_content(
                        Role.DEVELOPER,
                        DeveloperContent.new().with_instructions(instructions)
                    )
                )
        elif self.model_name == "qwen3":
            self._qwen_history = []
            # add system instructions if any
            if instructions:
                self._qwen_history.append({"role": "system", "content": instructions})
        elif self.model_name == "mistral":
            self._mistral_history = []
            if instructions:
                self._mistral_history.append({"role": "system", "content": instructions})
        elif self.model_name == "gemma":
            self._gemma_history = []
            if instructions:
                self._gemma_history.append({"role": "system", "content": instructions})

    def _ensure_model_loaded(self):
        if self.model is None or self.tokenizer is None:
            self._initialize_model()

    def _hf_chat_generate(
        self,
        history: List[dict],
        prompt: str,
        instructions: Optional[str],
        keep_history: bool,
        max_new_tokens: int,
        temperature: float,
        model_label: str,
    ) -> Tuple[str, str]:
        """
        Generic chat generate for HF-based tokenizers/models (qwen3, mistral, gemma).

        Returns (full_prompt_plus_output, generated_text).
        """
        # Initialize model/tokenizer if needed
        self._ensure_model_loaded()

        # If keep_history requested and history empty, initialize using persistent instructions
        if keep_history and len(history) == 0:
            self.reset_conversation(instructions)

        # Build messages depending on keep_history
        if keep_history:
            if instructions:
                non_system = [m for m in history if m.get("role") != "system"]
                temp_messages = [{"role": "system", "content": instructions}] + non_system
                temp_messages.append({"role": "user", "content": prompt})
                messages = temp_messages
                history.append({"role": "user", "content": prompt})
            else:
                history.append({"role": "user", "content": prompt})
                messages = list(history)
        else:
            msgs = []
            if instructions:
                msgs.append({"role": "system", "content": instructions})
            msgs.append({"role": "user", "content": prompt})
            messages = msgs

        logger.info(f"Starting inference with {model_label} model...")
        start_time = datetime.now()

        # Build chat prompt, with gemma fallback handled here
        try:
            chat_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception:
            parts = []
            for m in messages:
                parts.append(f"{m.get('role', 'user').upper()}: {m.get('content', '')}")
            parts.append("ASSISTANT: ")
            chat_prompt = "\n".join(parts)

        logger.debug(f"Chat prompt ({model_label}): {chat_prompt}")

        inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.model.device)

        try:
            input_tokens = inputs["input_ids"].shape[1]
        except Exception:
            input_tokens = None

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9
        )

        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        logger.info(f"Inference completed in {processing_time:.2f} seconds")

        generated_tokens = None
        try:
            total_tokens = outputs.shape[1] if outputs.dim() == 2 else outputs.shape[0]
        except Exception:
            total_tokens = None

        try:
            start_idx = inputs["input_ids"].shape[1]
        except Exception:
            start_idx = None

        try:
            if total_tokens is not None and input_tokens is not None:
                generated_tokens = max(0, total_tokens - input_tokens)
                logger.info(f"[{model_label}] input tokens={input_tokens}, generated tokens={generated_tokens}")
            elif total_tokens is not None and start_idx is not None:
                generated_tokens = max(0, total_tokens - start_idx)
                logger.info(f"[{model_label}] input tokens=unknown (fallback start_idx={start_idx}), generated tokens={generated_tokens}")
        except Exception:
            logger.debug(f"Could not compute token counts for {model_label} response.", exc_info=True)

        # Extract generated text after the prompt portion
        try:
            use_start = start_idx if start_idx is not None else 0
            generated_text = self.tokenizer.decode(outputs[0][use_start:], skip_special_tokens=True)
        except Exception:
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Detect truncation
        try:
            if generated_tokens is not None and generated_tokens >= max_new_tokens:
                logger.warning(
                    f"[{model_label}] Generation may be truncated: generated_tokens={generated_tokens} >= max_new_tokens={max_new_tokens}. "
                    f"Consider increasing `max_new_tokens`."
                )
        except Exception:
            logger.debug(f"Failed to evaluate truncation for {model_label} response.", exc_info=True)

        logger.debug(f"{model_label} generated text: {generated_text}")

        if keep_history:
            history.append({"role": "assistant", "content": generated_text})

        return chat_prompt + generated_text, generated_text

    def run_prompt(
        self,
        prompt: str,
        instructions: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        keep_history: bool = False
    ) -> Tuple[str, str]:
        """
        Sends a prompt to the model.

        Args:
            prompt: user prompt
            instructions: system instructions (optional) — if passed and there is no persistent history, they will be used
            max_new_tokens: maximum generation length
            temperature: sampling temperature
            keep_history: if True, the response is added to the internal history

        Returns:
            (raw_full_response, final_message_text)
        """
        # Load model if not already loaded
        if self.model is None or self.tokenizer is None:
            self._initialize_model()

        if self.model_name == "gpt":
            # If we want to keep history and there is no initial history, initialize it using
            # persistent instructions or the instructions passed in this call.
            if keep_history and len(self._gpt_history) == 0:
                # prefer persistent instructions; if not, use the instructions from this call
                self.reset_conversation(instructions)

            # Build ephemeral conversation or from history
            if not keep_history:
                if not instructions:
                    convo = Conversation.from_messages([
                        Message.from_role_and_content(Role.SYSTEM, SystemContent.new().with_reasoning_effort(self.reasoning_enum)),
                        Message.from_role_and_content(Role.USER, prompt)
                    ])
                else:
                    convo = Conversation.from_messages([
                        Message.from_role_and_content(Role.SYSTEM, SystemContent.new().with_reasoning_effort(self.reasoning_enum)),
                        Message.from_role_and_content(
                            Role.DEVELOPER,
                            DeveloperContent.new().with_instructions(instructions)
                        ),
                        Message.from_role_and_content(Role.USER, prompt)
                    ])
            else:   # Keep_history
                if instructions:
                    self._gpt_history.append(Message.from_role_and_content(Role.DEVELOPER, DeveloperContent.new().with_instructions(instructions)))
                # Add user message to history and rebuild
                self._gpt_history.append(Message.from_role_and_content(Role.USER, prompt))
                convo = Conversation.from_messages(self._gpt_history)

            logger.info("Starting inference with GPT model...")
            start_time = datetime.now()

            # Render conversation using Harmony encoding
            prefill_ids = self.encoding.render_conversation_for_completion(convo, Role.ASSISTANT)
            stop_token_ids = self.encoding.stop_tokens_for_assistant_actions()

            input_ids = torch.tensor([prefill_ids], dtype=torch.long, device=self.model.device)

            outputs = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_token_ids,
                temperature=temperature,
                do_sample=False,
            )
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            logger.info(f"Inference completed in {processing_time:.2f} seconds")
            # Log: number of input tokens and generated tokens
            try:
                # total tokens in the output (handle possible shapes)
                total_tokens = outputs.shape[1] if outputs.dim() == 2 else outputs.shape[0]
                input_tokens = input_ids.shape[1] if input_ids.dim() == 2 else input_ids.numel()
                generated_tokens = max(0, total_tokens - input_tokens)
                logger.info(f"[gpt] input tokens={input_tokens}, generated tokens={generated_tokens}")
            except Exception:
                logger.debug("Could not compute token counts for gpt response.", exc_info=True)

            # Detect possible truncation: if generated tokens reached the requested max
            try:
                if 'generated_tokens' in locals() and generated_tokens is not None:
                    if generated_tokens >= max_new_tokens:
                        logger.warning(
                            f"[gpt] Generation may be truncated: generated_tokens={generated_tokens} >= max_new_tokens={max_new_tokens}. "
                            f"Consider increasing `max_new_tokens` or lowering temperature."
                        )
            except Exception:
                logger.debug("Failed to evaluate truncation for gpt response.", exc_info=True)

            generated_ids = outputs[0]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=False)

            # Extract the final assistant message
            match = re.search(r"<\|channel\|>final<\|message\|>(.*?)(<\|return\|>|$)", response, re.DOTALL)
            if match:
                final_message = match.group(1).strip()
                final_message = re.sub(r'\s+', ' ', final_message)
            else:
                final_message = ""
                logger.error("Final message not found in model response.")
            logger.debug(f"Model response: {response}")

            # Add the response to history if applicable
            if keep_history:
                try:
                    self._gpt_history.append(Message.from_role_and_content(Role.ASSISTANT, final_message))
                except Exception:
                    logger.debug("Failed to append assistant message to gpt history (unexpected Message API).")
            return response, final_message

        elif self.model_name == "qwen3":
            return self._hf_chat_generate(self._qwen_history, prompt, instructions, keep_history, max_new_tokens, temperature, "qwen3")
        elif self.model_name == "mistral":
            return self._hf_chat_generate(self._mistral_history, prompt, instructions, keep_history, max_new_tokens, temperature, "mistral")
        elif self.model_name == "gemma":
            return self._hf_chat_generate(self._gemma_history, prompt, instructions, keep_history, max_new_tokens, temperature, "gemma")
        else:
            raise ValueError(f"Unsupported model name: {self.model_name}")