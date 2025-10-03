from typing import Tuple
import re
import torch
import logging
from openai_harmony import (
    HarmonyEncodingName,
    load_harmony_encoding,
    Conversation,
    Message,
    Role,
    SystemContent,
    DeveloperContent
)
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig

logger = logging.getLogger(__name__)

class LazyLLM:
    """
    Class to encapsulate LLM using lazy loading (only loaded when needed).
    Models:
        - gpt: openai/gpt-oss-20b
        - qwen3: Qwen/Qwen3-4B-Instruct-2507
    """
    def __init__(self, model_name: str = "gpt", device: str = None):
        """
        Init class but don't load model yet
        
        Args:
            model_name (str): HuggingFace model name
            device (str, optional): 'cpu' or 'cuda'.
        """
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None

    def _initialize_model(self):
        """Loads tokenizer and model in memory"""
        if self.model_name == "gpt":
            model_name_hf = "openai/gpt-oss-20b"
            print(f"Loading model {model_name_hf} in {self.device}...")
            self.encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_hf)
            self.model = AutoModelForCausalLM.from_pretrained(model_name_hf, torch_dtype="auto", device_map="auto")
        elif self.model_name == "qwen3":
            model_name_hf = "Qwen/Qwen3-4B-Instruct-2507"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_hf)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_hf,
                torch_dtype=torch.float16,      # Use FP16 to reduce memory usage
                device_map="auto",
                offload_folder="offload_dir",
                offload_state_dict=True
            )

    def run_prompt(self, prompt: str, instructions: str = None, max_new_tokens: int = 1024, temperature=0.7) -> Tuple[str, str]:
        """
        Get model response for a given prompt and instructions. Response will be in the form:
        <|channel|>analysis<|message|>ANALYSIS_TEXT<|end|><|start|>assistant<|channel|>final<|message|>TEXT<|return|>
        """
        # Init model if not already
        if self.model is None or self.tokenizer is None:
            self._initialize_model()
        
        if self.model_name == "gpt":
            # Build conversation. Reasoning effort can be selected SystemContent.new().with_reasoning_effort(ReasoningEffort.HIGH)
            if instructions is None or instructions == "":
                convo = Conversation.from_messages([
                    Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
                    Message.from_role_and_content(Role.USER, prompt)
                ])
            else:
                convo = Conversation.from_messages([
                    Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
                    Message.from_role_and_content(
                        Role.DEVELOPER,
                        DeveloperContent.new().with_instructions(instructions)
                    ),
                    Message.from_role_and_content(Role.USER, prompt)
                ])

            # Render conversation
            prefill_ids = self.encoding.render_conversation_for_completion(convo, Role.ASSISTANT)
            stop_token_ids = self.encoding.stop_tokens_for_assistant_actions()   # Stop tokens <|call|>, <|return|>

            # Adapt to using torch tensors
            input_ids = torch.tensor([prefill_ids], dtype=torch.long, device=self.model.device)

            # Generate
            outputs = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_token_ids,
                temperature=temperature,
                do_sample=False,
            )
            # Decode output
            generated_ids = outputs[0]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=False)

            # Extract final message only
            match = re.search(r"<\|channel\|>final<\|message\|>(.*?)(<\|return\|>|$)", response, re.DOTALL)
            if match:
                final_message = match.group(1).strip()
                final_message = re.sub(r'\s+', ' ', final_message)  # Replace multiple spaces/newlines with single space
            else:
                final_message = ""
                logger.error("Final messsage not found in model response.")
            logger.debug(f"Model response: {response}")
            return response, final_message
        elif self.model_name == "qwen3":
            messages = [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt},
            ]
            # Create prompt with chat template
            chat_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            logger.debug(f"Chat prompt: {chat_prompt}")
            # Tokenize inputs
            inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.model.device)

            # Generate answer
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.9
            )

            # Decode answer
            generated_text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            logger.debug(f"Generated text: {generated_text}")
            return chat_prompt + generated_text, generated_text
