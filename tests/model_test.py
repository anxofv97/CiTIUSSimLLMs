import re
import torch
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

encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
model_name = "openai/gpt-oss-20b"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

def run_prompt(prompt: str, instructions: str = None, max_new_tokens: int = 1024) -> str:
    """
    Get model response for a given prompt and instructions. Response will be in the form:
    <|channel|>analysis<|message|>ANALYSIS_TEXT<|end|><|start|>assistant<|channel|>final<|message|>TEXT<|return|>
    """
    # Build conversation. Reasoning effort can be selected SystemContent.new().with_reasoning_effort(ReasoningEffort.HIGH)
    if instructions is None or instructions == "":
        convo = Conversation.from_messages([
            Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
            Message.from_role_and_content(
                Role.DEVELOPER,
                DeveloperContent.new().with_instructions(instructions)
            ),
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
    prefill_ids = encoding.render_conversation_for_completion(convo, Role.ASSISTANT)
    stop_token_ids = encoding.stop_tokens_for_assistant_actions()   # Stop tokens <|call|>, <|return|>

    # Adapt to using torch tensors
    input_ids = torch.tensor([prefill_ids], dtype=torch.long, device=model.device)

    # Generate
    outputs = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=stop_token_ids
    )
    # Decode output
    generated_ids = outputs[0]
    response = tokenizer.decode(generated_ids, skip_special_tokens=False)

    # Extract final message only
    match = re.search(r"<\|channel\|>final<\|message\|>(.*?)(<\|return\|>|$)", response, re.DOTALL)
    final_message = match.group(1).strip() if match else ""

    return response, final_message

# Ejemplo de uso:
response = run_prompt("What is the capital of Japan? Respond in English", "Respond in Spanish")
print(response[0])
print("------------------------")
print(response[1])
