# Sim-LLMs

Este proyecto tiene como objetivo realizar una simulación de los hábitos de búsqueda de usuarios reales a la hora de comprobar la veracidad de un artículo. De esta manera se usarán diferentes baselines para comparar el rendimiento de modelos base contra modelos LLMs en las diferentes fases de es investigación realizada por usuarios.

Los modelos descargados por Hugging Face Transformers se guardarán en ~/.cache/huggingface/hub

## Requisitos

- Python 3.8+
- Dependencias listadas en `requirements.txt`

## Instalación

```bash
git clone https://gitlab.citius.gal/anxo.fernandez/Sim-llms.git
cd sim-llms
(OPTIONAL) python3 -m venv ENV_NAME
(OPTIONAL) source ENV_NAME/bin/activate
pip install -r requirements.txt
```

## Configuración para uso de gpt-oss
Para evitar el crash de memoria.
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
## Uso

Ejecuta el script principal:

```bash
python3 main.py
```

## Estructura del proyecto

```
sim-llms/
├── src/
├── tests/
├── main.py
├── README.md
├── logging_config.json
└── requirements.txt
```

## Licencia

Este proyecto está bajo la licencia MIT.