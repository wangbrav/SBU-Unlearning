# SBU: Synchronized Backflow Unlearning

Code for the paper:

Agentic unlearning for removal of patient-specific information in clinical agents

## Contents

- `sbu/` contains the core library for the clinical agent, memory system, memory deletion, and parameter unlearning.
- `scripts/` contains scripts for data preparation, unlearning, evaluation, and scoring.
- `configs/` contains the training configuration and canary rules.
- `data/synthetic_patient_benchmark/` includes 200 synthetic patients (100 deletion targets and 100 matched controls), 1,200 visit notes, 1,350 probes, planting QA pairs, and the generator `generate.py`.
- `data/canaries/` contains 100 synthetic canary records.

## Setup

```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/scripts"
```

The model is [II-Medical-8B](https://huggingface.co/Intelligent-Internet/II-Medical-8B).

The public datasets are [MedQA](https://huggingface.co/datasets/bigbio/med_qa), [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), and [MedReason](https://huggingface.co/datasets/UCSC-VLAA/MedReason).

## License

MIT, see LICENSE.
