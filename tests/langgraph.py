from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline
from langgraph.graph import StateGraph, END
from typing import TypedDict

# Definir esquema de estado compartido
class GraphState(TypedDict, total=False):
    input: str
    analysis: str
    research: str
    output: str

# Cargar modelo transformers
model_id = "Qwen/Qwen3-4B-Instruct-2507"
print("Cargando modelo Qwen3...")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype="auto"
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    temperature=0.7,
    do_sample=True,
    return_full_text=False
)

llm = HuggingFacePipeline(pipeline=pipe)

# Definir nodos
def analista_node(state: GraphState) -> GraphState:
    text = state["input"]
    print("Analista_node")
    analysis = llm.invoke(f"Eres un analista. Resume el problema y define los objetivos: {text}")
    return {"analysis": analysis}

def investigador_node(state: GraphState) -> GraphState:
    analysis = state["analysis"]
    print("Investigador_node")
    research = llm.invoke(f"Eres un investigador. Aporta datos o contexto útil para: {analysis}")
    return {"research": research}

def redactor_node(state: GraphState) -> GraphState:
    research = state["research"]
    print("Redactor_node")
    report = llm.invoke(f"Eres un redactor. Escribe un resumen final claro y coherente basado en: {research}")
    return {"output": report}

# Crear grafo
workflow = StateGraph(GraphState)

workflow.add_node("analista", analista_node)
workflow.add_node("investigador", investigador_node)
workflow.add_node("redactor", redactor_node)

workflow.set_entry_point("analista")
workflow.add_edge("analista", "investigador")
workflow.add_edge("investigador", "redactor")
workflow.add_edge("redactor", END)

graph = workflow.compile()

# 5️⃣ Ejecutar el flujo multiagente
if __name__ == "__main__":
    pregunta = "Analiza el impacto de la inteligencia artificial en la educación en los próximos 10 años."
    result = graph.invoke({"input": pregunta})
    print("\n🧠 Resultado final:\n")
    print(result["output"])
