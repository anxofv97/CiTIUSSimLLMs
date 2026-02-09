# Sim-LLMs

This project aims to carry out a simulation of the search habits of real users when checking the veracity of an article. To this end, different baselines will be used to compare the performance of base models against LLM models across the different phases of the research process carried out by users.

Models downloaded via Hugging Face Transformers will be stored in ~/.cache/huggingface/hub.

## Requisites

- Python 3.8+
- Dependencies listed on `requirements.txt`
- (OPTIONAL) HF_TOKEN if using gemma model

## Instalation

```bash
git clone https://gitlab.citius.gal/anxo.fernandez/Sim-llms.git
cd sim-llms
(OPTIONAL) python3 -m venv ENV_NAME
(OPTIONAL) source ENV_NAME/bin/activate
pip install -r requirements.txt
export HF_TOKEN=TOKEN_VALUE
```
Note: For gemma usage, a HuggingFace token (HF_TOKEN) is required (also, the account associated with the token must have accepted T&Cs for the model)

## Configuration for gpt-oss use
To avoid memory crashes.
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
## Use

Run the main script:

```bash
python3 main.py
```

To run the exact code in the SIGIR paper, run the following script:
```bash
python3 main_sigir.py
```

## Project structure

```
sim-llms/
├── scraped_pages/
├── src/
│   ├── aux.py
│   ├── llm.py
│   ├── notify.py
│   ├── read_scraped.py
│   └── sim.py
├── user_study_data/
├── logging_config.json
├── main_sigir.py
├── main.py
├── prompts.py
├── README.md
├── scrape_pages.py
├── slurm.sh
└── requirements.txt
```

## License

This project is under the MIT license.