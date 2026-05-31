# Lumbar-SurgLLM

Lumbar-SurgLLM is a LoRA-adapted large language model for decision support in lumbar spine surgery, focusing on a binary choice between limited decompression/discectomy and lumbar fusion.

This public repository contains the final inference code, a lightweight input template, and the final LoRA adapter checkpoint. It does not include patient records, evaluation results, development logs, API keys, or manuscript figures.

## Repository layout

```text
Lumbar-SurgLLM/
  examples/                    Synthetic input examples
  scripts/                     Command-line entry points
  src/lumbar_surgllm/          Inference, prompting, scoring, and evaluation code
  weights/lumbar-surgllm-lora/ Final LoRA adapter checkpoint
```

## Intended use

The model is intended for research on lumbar surgical decision support. It should not be used as a standalone clinical decision maker. Final treatment decisions require review by qualified spine surgeons and must incorporate imaging, symptoms, physical examination, patient preference, local practice, and perioperative risk.

## Installation

```bash
git clone https://github.com/tangaode/Lumbar-SurgLLM.git
cd Lumbar-SurgLLM
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## Model

The released adapter is stored in:

```text
weights/lumbar-surgllm-lora/
```

Default base model:

```text
Qwen/Qwen2.5-7B-Instruct
```

The adapter is designed to be loaded with PEFT on top of the base model. The default inference mode uses forced-choice scoring, which compares the likelihood of the two allowed JSON outputs and avoids free-text label parsing.

## Input format

Each input row is a JSON object. The fields below are a minimal template; additional fields are allowed.

```json
{
  "case_id": "synthetic-001",
  "demographics": {
    "age": 58,
    "sex": "female"
  },
  "history": {
    "chief_complaint": "Low back pain with radiating leg pain.",
    "present_illness": "Symptoms persisted despite conservative treatment.",
    "past_history": "No major comorbidity."
  },
  "physical_exam": "Motor and sensory findings can be summarized here.",
  "imaging_reports": {
    "xray": {
      "findings": "Plain radiograph findings.",
      "impression": "Radiograph impression."
    },
    "ct": {
      "findings": "CT findings.",
      "impression": "CT impression."
    },
    "mri": {
      "findings": "MRI findings.",
      "impression": "MRI impression."
    }
  },
  "decision_fields": {
    "candidate_responsible_levels": ["L4-L5"],
    "symptom_imaging_match": "matched",
    "disc_herniation_levels": ["L4-L5"],
    "disc_bulge_present": false,
    "bulge_only_without_focal_herniation": false,
    "stenosis_levels": [],
    "nerve_compression_levels": ["L5"],
    "spondylolisthesis_present": false,
    "spondylolisthesis_at_responsible_level": false,
    "dynamic_instability": false,
    "pars_defect": false,
    "endplate_modic_present": false,
    "endplate_modic_at_responsible_level": false,
    "disc_space_collapse_or_foraminal_height_loss": false,
    "decompression_may_destabilize": false,
    "advanced_age_or_comorbidity_risk": false
  }
}
```

## Prediction

```bash
python scripts/predict_jsonl.py \
  --input examples/example_cases.jsonl \
  --output outputs/predictions.jsonl \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --adapter weights/lumbar-surgllm-lora \
  --load-in-4bit
```

Each output row contains:

```json
{
  "case_id": "synthetic-001",
  "predicted_surgery": "discectomy",
  "confidence": 0.91,
  "scores": {
    "discectomy": -0.35,
    "fusion": -2.71
  }
}
```

Allowed labels:

- `discectomy`
- `fusion`

## Evaluation

Gold labels should use the same two labels.

```bash
python scripts/evaluate_predictions.py \
  --predictions outputs/predictions.jsonl \
  --gold-field gold_label
```

## Clinical decision logic represented in the prompt

Lumbar-SurgLLM uses a structured prompt that highlights the following clinical principles:

- Responsible-level matching is prioritized over isolated imaging abnormalities.
- Disc bulge is not treated as focal herniation.
- Stenosis, dural sac compression, or nerve compression alone does not automatically indicate fusion.
- Responsible-level spondylolisthesis, dynamic instability, pars defect, endplate/Modic change with back pain, disc-space collapse, foraminal height loss, or destabilizing decompression support fusion.
- Advanced age or comorbidities reduce the tendency toward fusion when a limited procedure is clinically adequate.

## Privacy

No patient-level data are included in this repository. The example file is synthetic and is provided only to demonstrate the expected schema.

## License

This repository is released under the MIT License.
