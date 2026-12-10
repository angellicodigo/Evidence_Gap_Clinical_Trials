# Evidence Gap Clinical Trials

An AI-driven pipeline for matching de-identified patient clinical notes to relevant interventional clinical trials using **NVIDIA Nemotron** (`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8`), the **NIH RxClass API**, and the **ClinicalTrials.gov API v2**. Developed in Dr. Benjamin Glicksberg's lab at the Icahn School of Medicine at Mount Sinai to support downstream drug-to-clinical-trial knowledge graph construction and evidence-gap analysis.

## Pipeline Overview

For each patient note JSON in the input directory, `main.py` orchestrates four sequential stages powered by a distributed **Ray + vLLM** actor pool:

1. **RxClass Selection (`RXCLASS`)**: Prompts Nemotron with the patient note and indexed RxClass leaf classes (`DISEASE`, `MOA`, `PE`) using JSON-constrained decoding (`SELECT_RXCLASS_SCHEMA`) to select the most clinically relevant RxClass.
2. **Drug Member Retrieval (`DRUGS`)**: Queries the NIH RxClass REST API (`getClassesMembers`) to retrieve ingredient-level (`IN`) drug members for the selected class and their extended class relationships.
3. **Clinical Trial Querying (`TRIALS`)**: Prompts Nemotron per drug member to generate structured ClinicalTrials.gov search queries (`term`, `condition`, `intervention` via `QUERY_TRIALS_SCHEMA`) and fetches completed interventional trials with posted results (`hasResults=True`, `studyType="INTERVENTIONAL"`).
4. **Relevance Evaluation (`EVALUATE`)**: Deduplicates retrieved trials per patient by NCT ID, attaches provenance (`extraction`, `rxclass`, `drug`, `rela`, `query`), and prompts Nemotron (`EVALUATE_RELEVANCE_SCHEMA`) to output a `0–100` `relevanceScore` and concise clinical `reasoning`. Results are aggregated per trial (`<NCT_ID>.json`) alongside per-patient logs (`pipeline.log`, `prompts.txt`, `raw_outputs.txt`).

## Directory Structure

```text
Evidence_Gap_Clinical_Trials/
├── .gitignore
├── DOCUMENTATION.md                                  # HPC (Minerva/LSF), model download, and Ray cluster setup guide
├── Pace Center Capstone Template - Summer 2026.pdf   # Summer 2026 capstone write-up and project background
├── README.md                                         # Project overview and repository guide
├── environment.yml                                   # Conda environment specification (nemotron-env)
├── main.py                                           # End-to-end 4-stage pipeline entrypoint
├── data/
│   └── RxClass/
│       ├── DISEASE.txt                               # Leaf RxClass Disease concepts (name<TAB>classId)
│       ├── MOA.txt                                   # Leaf RxClass Mechanism of Action concepts (name<TAB>classId)
│       ├── PE.txt                                    # Leaf RxClass Physiologic Effects concepts (name<TAB>classId)
│       └── generate.py                               # Script to regenerate RxClass .txt files via RxNav API
└── tools/
    ├── __init__.py
    ├── ClinicalTrialGov.py                           # ClinicalTrials.gov API v2 search, extraction, and download utilities
    ├── Ray.py                                        # Ray cluster initialization and Nemotron vLLM actors (B200 / L40)
    ├── RxClass.py                                    # NIH RxClass REST API client and relationship metadata
    ├── logger.py                                     # Per-patient pipeline logging and prompt/output dump utilities
    ├── prompts.py                                    # Chat prompt builders for RxClass selection, querying, and scoring
    └── tasks.py                                      # Batched vLLM inference tasks and JSON schemas
```

## Setup & Usage

1. **Create the Conda environment** from [`environment.yml`](environment.yml):
   ```bash
   conda env create -f environment.yml -y
   conda activate nemotron-env
   ```
   > **Note:** [`data/RxClass/generate.py`](data/RxClass/generate.py) also uses `networkx` if you plan to regenerate the RxClass lookup files.

2. **Follow [`DOCUMENTATION.md`](DOCUMENTATION.md)** for instructions on:
   - Downloading `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` from Hugging Face
   - Setting up the `~/.cache` symlink on HPC storage
   - Starting the Ray head node and adding GPU workers (`1x B200` or `4x L40s`) via LSF
   - Monitoring the cluster with the Ray Dashboard

3. **Configure cluster paths** before running:
   Update the hardcoded `/sc/arion/...` paths in [`main.py`](main.py), [`tools/Ray.py`](tools/Ray.py), [`tools/logger.py`](tools/logger.py), [`tools/prompts.py`](tools/prompts.py), and [`data/RxClass/generate.py`](data/RxClass/generate.py) to match your local or HPC directories, then run:
   ```bash
   python main.py
   ```
