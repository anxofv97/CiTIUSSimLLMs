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

    def run_prompt(
        self,
        prompt: str,
        instructions: Optional[str] = None,
        max_new_tokens: int = 1024,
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

        elif self.model_name == "qwen3":  # qwen3
            # If keep_history and no history, initialize
            if keep_history and len(self._qwen_history) == 0:
                self.reset_conversation(instructions)
            # Prepare messages (ephemeral or persistent)
            if keep_history:
                # do not mutate history if only a temporary override is desired:
                if instructions:
                    # build a temporary copy of the history with overridden system instructions
                    non_system = [m for m in self._qwen_history if m.get("role") != "system"]
                    temp_messages = [{"role": "system", "content": instructions}] + non_system
                    temp_messages.append({"role": "user", "content": prompt})
                    messages = temp_messages
                    self._qwen_history.append({"role": "user", "content": prompt})
                else:
                    # normal behavior: use history as is
                    self._qwen_history.append({"role": "user", "content": prompt})
                    messages = list(self._qwen_history)
            else:
                msgs = []
                if instructions:
                    msgs.append({"role": "system", "content": instructions})
                msgs.append({"role": "user", "content": prompt})
                messages = msgs

            logger.info("Starting inference with Qwen3 model...")
            start_time = datetime.now()

            chat_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            logger.debug(f"Chat prompt: {chat_prompt}")

            inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.model.device)

            # Count input tokens for qwen3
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

            # Log: number of input tokens and generated tokens (qwen3)
            try:
                total_tokens = outputs.shape[1] if outputs.dim() == 2 else outputs.shape[0]
                if input_tokens is None:
                    # fallback: calculate start_idx to estimate generated tokens
                    start_idx = inputs["input_ids"].shape[1]
                    generated_tokens = max(0, total_tokens - start_idx)
                    logger.info(f"[qwen3] input tokens=unknown (fallback start_idx={start_idx}), generated tokens={generated_tokens}")
                else:
                    generated_tokens = max(0, total_tokens - input_tokens)
                    logger.info(f"[qwen3] input tokens={input_tokens}, generated tokens={generated_tokens}")
            except Exception:
                logger.debug("Could not compute token counts for qwen3 response.", exc_info=True)

            start_idx = inputs["input_ids"].shape[1]
            generated_text = self.tokenizer.decode(outputs[0][start_idx:], skip_special_tokens=True)
            logger.debug(f"Generated text: {generated_text}")

            if keep_history:
                self._qwen_history.append({"role": "assistant", "content": generated_text})
            
            return chat_prompt + generated_text, generated_text
        elif self.model_name == "mistral":
            # If keep_history and no history, initialize
            if keep_history and len(self._mistral_history) == 0:
                self.reset_conversation(instructions)
            if keep_history:
                # If instructions are passed, build temporary copy with system override
                if instructions:
                    non_system = [m for m in self._mistral_history if m.get("role") != "system"]
                    temp_messages = [{"role": "system", "content": instructions}] + non_system
                    temp_messages.append({"role": "user", "content": prompt})
                    messages = temp_messages
                    self._mistral_history.append({"role": "user", "content": prompt})
                else:
                    # normal behavior: use history as is
                    self._mistral_history.append({"role": "user", "content": prompt})
                    messages = list(self._mistral_history)
            else:
                msgs = []
                if instructions:
                    msgs.append({"role": "system", "content": instructions})
                msgs.append({"role": "user", "content": prompt})
                messages = msgs

            logger.info("Starting inference with Mistral model...")
            start_time = datetime.now()

            chat_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            logger.debug(f"Chat prompt: {chat_prompt}")

            inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.model.device)

            # Count input tokens for mistral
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

            # Log: number of input tokens and generated tokens (mistral)
            try:
                total_tokens = outputs.shape[1] if outputs.dim() == 2 else outputs.shape[0]
                if input_tokens is None:
                    start_idx = inputs["input_ids"].shape[1]
                    generated_tokens = max(0, total_tokens - start_idx)
                    logger.info(f"[mistral] input tokens=unknown (fallback start_idx={start_idx}), generated tokens={generated_tokens}")
                else:
                    generated_tokens = max(0, total_tokens - input_tokens)
                    logger.info(f"[mistral] input tokens={input_tokens}, generated tokens={generated_tokens}")
            except Exception:
                logger.debug("Could not compute token counts for mistral response.", exc_info=True)

            start_idx = inputs["input_ids"].shape[1]
            generated_text = self.tokenizer.decode(outputs[0][start_idx:], skip_special_tokens=True)
            logger.debug(f"Mistral generated text: {generated_text}")

            if keep_history:
                self._mistral_history.append({"role": "assistant", "content": generated_text})
                print("Updated Mistral history:", self._mistral_history)

            return chat_prompt + generated_text, generated_text
        elif self.model_name == "gemma":
            # Basic support for google/gemma-3-1b-it
            if keep_history and len(self._gemma_history) == 0:
                self.reset_conversation(instructions)

            if keep_history:
                if instructions:
                    non_system = [m for m in self._gemma_history if m.get("role") != "system"]
                    temp_messages = [{"role": "system", "content": instructions}] + non_system
                    temp_messages.append({"role": "user", "content": prompt})
                    messages = temp_messages
                    self._gemma_history.append({"role": "user", "content": prompt})
                else:
                    self._gemma_history.append({"role": "user", "content": prompt})
                    messages = list(self._gemma_history)
            else:
                msgs = []
                if instructions:
                    msgs.append({"role": "system", "content": instructions})
                msgs.append({"role": "user", "content": prompt})
                messages = msgs
            
            logger.info("Starting inference with Gemma model...")
            start_time = datetime.now()

            # Try to use chat template from tokenizer if exists, otherwise simple fallback
            try:
                chat_prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except Exception:
                # Fallback: simply concatenate roles
                parts = []
                for m in messages:
                    parts.append(f"{m.get('role', 'user').upper()}: {m.get('content', '')}")
                parts.append("ASSISTANT: ")
                chat_prompt = "\n".join(parts)

            logger.debug(f"Chat prompt (gemma): {chat_prompt}")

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

            try:
                total_tokens = outputs.shape[1] if outputs.dim() == 2 else outputs.shape[0]
                if input_tokens is None:
                    start_idx = inputs["input_ids"].shape[1]
                    generated_tokens = max(0, total_tokens - start_idx)
                    logger.info(f"[gemma] input tokens=unknown (fallback start_idx={start_idx}), generated tokens={generated_tokens}")
                else:
                    generated_tokens = max(0, total_tokens - input_tokens)
                    logger.info(f"[gemma] input tokens={input_tokens}, generated tokens={generated_tokens}")
            except Exception:
                logger.debug("Could not compute token counts for gemma response.", exc_info=True)

            start_idx = inputs["input_ids"].shape[1]
            generated_text = self.tokenizer.decode(outputs[0][start_idx:], skip_special_tokens=True)
            logger.debug(f"Gemma generated text: {generated_text}")

            if keep_history:
                self._gemma_history.append({"role": "assistant", "content": generated_text})
                
            return chat_prompt + generated_text, generated_text
        else:
            raise ValueError(f"Unsupported model name: {self.model_name}")