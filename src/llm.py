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
    DeveloperContent
)
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

class LazyLLM:
    """
    Clase simple para usar un LLM con carga perezosa.
    Solo acepta:
      - prompt: el texto del usuario
      - instructions: instrucciones de sistema (opcional)

    Soporta dos modelos (seleccionados por `model_name`):
      - "gpt": usa openai/gpt-oss-20b y el encoding de Harmony
      - "qwen3": usa Qwen/Qwen3-4B-Instruct-2507
    """
    def __init__(self, model_name: str = "gpt", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.encoding = None  # solo para gpt

        # Historias de conversación
        self._gpt_history: List[Message] = []
        self._qwen_history: List[dict] = []
        self._mistral_history: List[dict] = []
        self._gemma_history: List[dict] = []

    def _initialize_model(self):
        """Carga tokenizer y modelo en memoria"""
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
        Reinicia/establece el estado de la conversación.

        Args:
            instructions: texto de instrucciones del sistema (opcional)
        """
        if self.model_name == "gpt":
            self._gpt_history = []
            # Añadimos SystemContent base. Si hay instrucciones, las agregamos como DeveloperContent
            self._gpt_history.append(Message.from_role_and_content(Role.SYSTEM, SystemContent.new()))
            if instructions:
                self._gpt_history.append(
                    Message.from_role_and_content(
                        Role.DEVELOPER,
                        DeveloperContent.new().with_instructions(instructions)
                    )
                )
        elif self.model_name == "qwen3":
            self._qwen_history = []
            # qwen3: añade instrucciones del sistema si las hay
            if instructions:
                self._qwen_history.append({"role": "system", "content": instructions})
        elif self.model_name == "mistral":
            self._mistral_history = []
            # mistral: almacenamos instrucciones del sistema si las hay
            if instructions:
                self._mistral_history.append({"role": "system", "content": instructions})
        elif self.model_name == "gemma":
            self._gemma_history = []
            # gemma: almacenamos instrucciones del sistema si las hay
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
        Envía un prompt al modelo.

        Args:
            prompt: prompt del usuario
            instructions: instrucciones del sistema (opcional) — si se pasa y no hay historia persistente, se usarán
            max_new_tokens: longitud máxima de generación
            temperature: temperatura de muestreo
            keep_history: si True, la respuesta se añade al historial interno

        Returns:
            (raw_full_response, final_message_text)
        """
        # Cargar modelo si no está cargado
        if self.model is None or self.tokenizer is None:
            self._initialize_model()

        if self.model_name == "gpt":
            # Si queremos mantener historial y aún no hay historial inicial, inicializarlo usando
            # las instrucciones persistentes o las instrucciones pasadas en esta llamada.
            if keep_history and len(self._gpt_history) == 0:
                # preferir instrucciones persistentes; si no, usar las instrucciones de esta llamada
                self.reset_conversation(instructions)

            # Construir conversación efímera o desde el historial
            if not keep_history:
                if not instructions:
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
            else:   # Keep_history
                if instructions:
                    self._gpt_history.append(Message.from_role_and_content(Role.DEVELOPER, DeveloperContent.new().with_instructions(instructions)))
                # Añadir mensaje del usuario al historial y reconstruir
                self._gpt_history.append(Message.from_role_and_content(Role.USER, prompt))
                convo = Conversation.from_messages(self._gpt_history)

            # Renderizar conversación usando el encoding Harmony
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

            # Log: número de tokens de entrada y de tokens generados
            try:
                # total tokens en la salida (manejar posibles shapes)
                total_tokens = outputs.shape[1] if outputs.dim() == 2 else outputs.shape[0]
                input_tokens = input_ids.shape[1] if input_ids.dim() == 2 else input_ids.numel()
                generated_tokens = max(0, total_tokens - input_tokens)
                logger.info(f"[gpt] input tokens={input_tokens}, generated tokens={generated_tokens}")
            except Exception:
                logger.debug("Could not compute token counts for gpt response.", exc_info=True)

            generated_ids = outputs[0]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=False)

            # Extraer el mensaje final del asistente
            match = re.search(r"<\|channel\|>final<\|message\|>(.*?)(<\|return\|>|$)", response, re.DOTALL)
            if match:
                final_message = match.group(1).strip()
                final_message = re.sub(r'\s+', ' ', final_message)
            else:
                final_message = ""
                logger.error("Final message not found in model response.")
            logger.debug(f"Model response: {response}")

            # Añadir la respuesta al historial si corresponde
            if keep_history:
                try:
                    self._gpt_history.append(Message.from_role_and_content(Role.ASSISTANT, final_message))
                except Exception:
                    logger.debug("Failed to append assistant message to gpt history (unexpected Message API).")
            return response, final_message

        elif self.model_name == "qwen3":  # qwen3
            # Si keep_history y no hay historia, inicializar
            if keep_history and len(self._qwen_history) == 0:
                self.reset_conversation(instructions)
            # Preparar mensajes (efímero o persistente)
            if keep_history:
                # no mutamos la historia si se quiere sólo un override temporal:
                if instructions:
                    # construir una copia temporal de la historia donde garantizamos
                    # que el system override está en primera posición
                    non_system = [m for m in self._qwen_history if m.get("role") != "system"]
                    temp_messages = [{"role": "system", "content": instructions}] + non_system
                    temp_messages.append({"role": "user", "content": prompt})
                    messages = temp_messages
                    # además, si quieres conservar la llamada en historial, añadimos user+assistant luego
                    self._qwen_history.append({"role": "user", "content": prompt})
                else:
                    # comportamiento normal: usar la historia como está
                    self._qwen_history.append({"role": "user", "content": prompt})
                    messages = list(self._qwen_history)
            else:
                msgs = []
                if instructions:
                    msgs.append({"role": "system", "content": instructions})
                msgs.append({"role": "user", "content": prompt})
                messages = msgs

            chat_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            logger.debug(f"Chat prompt: {chat_prompt}")

            inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.model.device)

            # Cuenta de tokens de entrada para qwen3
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
            
            # Log: número de tokens de entrada y de tokens generados (qwen3)
            try:
                total_tokens = outputs.shape[1] if outputs.dim() == 2 else outputs.shape[0]
                if input_tokens is None:
                    # fallback: calcular start_idx para estimar tokens generados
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
            # Si keep_history y no hay historia, inicializar
            if keep_history and len(self._mistral_history) == 0:
                self.reset_conversation(instructions)
            if keep_history:
                # Si se pasa instructions, construir copia temporal con override de system
                if instructions:
                    non_system = [m for m in self._mistral_history if m.get("role") != "system"]
                    temp_messages = [{"role": "system", "content": instructions}] + non_system
                    temp_messages.append({"role": "user", "content": prompt})
                    messages = temp_messages
                    # añadimos el user a la historia persistente si queremos conservar la llamada
                    self._mistral_history.append({"role": "user", "content": prompt})
                else:
                    # comportamiento normal: usar la historia como está
                    self._mistral_history.append({"role": "user", "content": prompt})
                    messages = list(self._mistral_history)
            else:
                msgs = []
                if instructions:
                    msgs.append({"role": "system", "content": instructions})
                msgs.append({"role": "user", "content": prompt})
                messages = msgs

            chat_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            logger.debug(f"Chat prompt: {chat_prompt}")

            inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.model.device)

            # Cuenta de tokens de entrada para mistral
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

            # Log: número de tokens de entrada y de tokens generados (mistral)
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
            # Soporte básico para google/gemma-3-1b-it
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

            # Intentar usar plantilla de chat del tokenizer si existe, si no, fallback simple
            try:
                chat_prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except Exception:
                # Fallback: concatenar roles de forma simple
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