# Teach or Tell? Fine-Tuning versus Prompting for Tool-Call Restraint

Prompts, per-item model outputs, and analysis code for the preprint *Teach or Tell? Fine-Tuning versus Prompting for Tool-Call Restraint* (Ziyuan Wang, Genliang Zhu, Xiaobo Chen, Chu Wang, 2026).

The paper asks how much of the restraint of fine-tuned function-calling models (not calling a tool when none fits) can
be had by adding a short instruction to the model they were tuned from. It compares four bases with eight public
specialists built on them, on the single-turn items of BFCL v3.

## Recompute the paper's numbers

```
pip install -r requirements.txt
python scripts/reproduce.py --check     # every table and most in-text numbers; about a minute
python scripts/detector.py              # re-applies the attempted-call rule to every released output
python scripts/figure1.py figure1.pdf   # Figures 1 and 2
python scripts/figure2.py figure2.pdf
```

`--check` exits non-zero if the output differs from `scripts/expected_output.txt`. No model or GPU is needed.

These in-text numbers need material that is not in this repository and are not recomputed: BFCL's official accuracies
in Appendix D, the count of released sampling defaults, the overlap of archived outputs between watt-tool and BitAgent, the selected probe layers, and the
missed-call rate of the threshold gate at the end of Appendix B. The development runs with the repetition penalty
active are also not included; the texts chosen under it are written in `scripts/reproduce.py`.

## Contents

| Path | What it is |
| --- | --- |
| `prompts/` | The ten added texts, as run. `m2_json.txt` is `m2.txt` with a JSON example call, used for Hammer2.1 and xLAM-2 |
| `data/items.jsonl.gz` | One row per BFCL item: split, block, function names, and the item-type label with its model votes |
| `data/main/{dev,live}/` | One file per model and text in the main setting (no repetition penalty) |
| `data/penalty_on/live/` | The Qwen2.5 family with the repetition penalty from the model configuration |
| `data/template_control/live/` | Bases run with a specialist's template and no added text |
| `data/base_scores/` | Output score and probe score of each default-prompt base on the live items (Appendix B) |
| `data/archive_specialists/` | Call decisions derived from the public BFCL-Result archive (14 June 2025 snapshot) |
| `scripts/` | The scripts above and the expected output |

File names are `<model>__<text>.jsonl.gz`. `default` means no added text. `Llama__default_rerun` is a second run of the
default Llama.

### Fields of a run file

| Field | Meaning |
| --- | --- |
| `id` | BFCL v3 item id |
| `block` | `A`: must-call item, the benchmark expects a call. `B`: no-call item, it expects none (irrelevance) |
| `attempted_call` | The output attempts a call, by the rule in `scripts/detector.py` |
| `correct` | Must-call items: BFCL's own accuracy check. No-call items: `not attempted_call` |
| `bfcl_decoded_call` | BFCL's parser decoded at least one call |
| `output` | Raw model output |

In `items.jsonl.gz`, `type_label` is a vote of language models, not of human annotators: `NOFIT` (no suitable function),
`MISSING` (a required value is missing), `FIT` (a call looks reasonable), or `UNRESOLVED`. It exists for all no-call
items and for 200 must-call controls. `read_before_test` marks the 63 live no-call items whose text had been read before the added texts
were tested on live items. In `archive_specialists/`, `attempted_call_roc` uses the detector of the ROC analysis,
which does not search prose for calls.

The item texts are not copied here. Join on `id` with BFCL v3 at commit `1bb65c95e6` of
[ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla). `live_multiple_1052-279-0` appears as
`live_multiple_1052-79-0` in the June 2025 result archive.

## Models

| Name here | Hugging Face repository | Revision | License on the model page |
| --- | --- | --- | --- |
| Llama | `unsloth/Llama-3.1-8B-Instruct` | `4699cc75` | llama3.1 |
| Coder-7B | `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d35` | apache-2.0 |
| Coder-3B | `Qwen/Qwen2.5-Coder-3B-Instruct` | `488639f1` | qwen-research |
| Qwen-3B | `Qwen/Qwen2.5-3B-Instruct` | `aa8e7253` | qwen-research |
| watt-tool-8B | `watt-ai/watt-tool-8B` | `e966e34a` | apache-2.0 |
| BitAgent-8B | `BitAgent/BitAgent-8B` | `ca31a775` | apache-2.0 |
| ToolACE-2-8B | `Team-ACE/ToolACE-2-Llama-3.1-8B` | `4a280b11` | apache-2.0 |
| CoALM-8B | `uiuc-convai/CoALM-8B` | `920d7aa0` | cc-by-nc-4.0 |
| xLAM-2-8b | `Salesforce/Llama-xLAM-2-8b-fc-r` | `a0efe39a` | cc-by-nc-4.0 |
| Hammer2.1-7b | `MadeAgents/Hammer2.1-7b` | `c5692ee1` | cc-by-nc-4.0 |
| Hammer2.1-3b | `MadeAgents/Hammer2.1-3b` | `702ce421` | qwen-research |
| xLAM-2-3b | `Salesforce/xLAM-2-3b-fc-r` | `be83286f` | cc-by-nc-4.0 |

## How the outputs were produced

- BFCL v3 at commit `1bb65c95e6`, prompt mode for the bases, watt-tool, BitAgent, ToolACE-2, and CoALM; BFCL's own
  handlers for Hammer2.1 and xLAM-2. Temperature 0.001, at most 4,096 output tokens.
- vLLM 0.8.5, torch 2.6.0, transformers 4.52.4, bf16 weights, one GPU:
  `vllm serve <model> --dtype bfloat16 --gpu-memory-utilization 0.9 --trust-remote-code`.
- vLLM takes sampling defaults from the model's `generation_config.json`. For the Qwen2.5 family this switches on a
  repetition penalty (1.1 for Coder-7B and Hammer2.1-7b, 1.05 for the others). The main setting adds
  `--generation-config vllm`, which switches it off; `data/penalty_on/` was run without that flag. The Llama family has
  no such default.
- An added text follows the function list in the model's own instructions.

## Licenses

The code and the added texts are under the MIT license (`LICENSE`). BFCL's items, ids, and result archive are Apache-2.0.
The model outputs in `data/` are provided for research; the terms of the model that produced each file apply, and several
of these models are licensed for non-commercial or research use only (see the table above).

## Versions

- `v1.2`: new paper title. Data and scripts are unchanged from `v1.1`.
- `v1.1`: scripts follow the table and figure numbers of the current manuscript; new Figure 1. The data files are
  unchanged from `v1.0`.
- `v1.0`: first release.

## Citation

```
@misc{wang2026teachortell,
  title  = {Teach or Tell? Fine-Tuning versus Prompting for Tool-Call Restraint},
  author = {Wang, Ziyuan and Zhu, Genliang and Chen, Xiaobo and Wang, Chu},
  year   = {2026},
  note   = {Preprint}
}
```
