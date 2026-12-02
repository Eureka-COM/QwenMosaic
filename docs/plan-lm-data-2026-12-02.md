# Plan: long-memory training data (lm-v0), 2026-12-02

Status: written before any data is built or any GPU is rented. The decision lines in section 6 are fixed before results.

## 0. Why

T2 (docs/results/t2-2026-12-02.md) settled the shape:

- Every short memory is Qwen's own frozen part: GDN in the 18 GDN layers, and the original attention over the last 256 tokens in the 6 attention layers.
- A Memory Mosaics long memory sits in every layer.
- Short tasks are at the teacher's level: KL 0.05, and MMLU/ARC/HellaSwag/JCQA match the teacher.

Far recall depends on what the long memory is trained on:

- 2k rows of generic text left it unused.
- 8k rows with invented facts (A256R) brought needle16 to 0.94 / 0.90 / 0.85.
- The invented facts also brought back some of the MMLU "A" bias. A256R's A share is 0.53, so the LoRA was pulled by rows unlike Qwen's use.

The long memory needs rows where the next token depends on text far back, in the form Qwen is used in: the chat template, documents with questions, and long conversations. This plan builds such rows, train on them while everything of Qwen stays frozen, and checks the result.

This set is the first part ("long documents") of the general dataset (`areas: own dataset`, repository eureka-open-corpus). Until that repository exists, the builder lives here under `corpus/lm/`. Rows keep plain text and tags, so they can later be cut with any tokenizer.

## 1. Sources (licence checked on the dataset pages, 2026-12-02)

| kind | source | licence | use |
|---|---|---|---|
| long documents, ja | globis-university/aozorabunko-clean (public-domain books) | CC BY 4.0 | documents + generated Q&A |
| long documents, ja | hpprc/jawiki (shard 0) | CC BY-SA 3.0 / GFDL | documents + generated Q&A |
| long documents, en | emozilla/pg19 (train shard 0) | Apache-2.0 | documents + generated Q&A |
| long document QA | Tongyi-Zhiwen/DocQA-RL-1.6K (train) | Apache-2.0 | as is (question + gold answer) |
| long answers | zai-org/LongWriter-6k | Apache-2.0 | as is (long outputs) |
| exact long tasks | nvidia/Nemotron-SFT-Long-Context-Transduction-v1 (part) | OpenMDW-1.1 | small share |
| chat, ja | llm-jp/oasst2-33k-ja | Apache-2.0 | short chat filler |
| evaluation only | SakanaAI/ChouBun (wiki_qa, edinet_qa) | Apache-2.0 | never trained on |

Left out for now because their pages state no licence:

- yuyijiong/longalign_distill_Qwen3-4B (Qwen-written answers)
- zai-org/LongAlign-10k
- ryankamiri/prolong-qwen
- Kendamarron/Japanese-LongWriter-3k

## 2. Generated question–answer rows (the main part)

For each long document (8k–15k Qwen tokens for 16k rows, or 5k–7k for 8k rows):

1. Pick K = 6 passages of about 600 tokens, spread over the document, with at least half in its first half.
2. A Qwen model writes one question and a short answer from each passage, given the passage alone. The model is Qwen3.5-9B in non-thinking mode for lm-v0; Qwen3.8-27B for the 27B run. The answer must be a span of the passage, and it is dropped if it is not found there after normalising. The question must not be answerable from general knowledge: drop it if the same model answers it right without the passage.
3. Build a chat row in the document's language, in one of two forms:
   - (a) the document, then all the questions, then the assistant's numbered answers;
   - (b) the document in the first turn, then one question per turn with the answer.

Each row keeps the passage positions, so recall can be scored by distance. Rows carry tags: source, licence, language, kind, tokens, generator, holdout. About 5% of documents per source are kept apart, by a hash of the document id, as the held-out evaluation set (`lm-eval`).

## 3. Training rows (stage 2 of the T2 shape)

Rows are packed by `mq_data.RowPacker`. Two additions:

- Chat rows are never cut: one that does not fit the rest of a row is skipped, and plain documents fill the gap.
- The packer returns the positions of the assistant's answer tokens (`--focus-answers N`), and the KL is taken there first, as with the recall facts.

Mix for 8k-row stage 2 (by documents):

| part | weight |
|---|---|
| generated Q&A rows | 5 |
| plain long documents (same sources, other documents) | 2 |
| DocQA-RL + LongWriter | 1.5 |
| Nemotron transduction | 0.5 |
| oasst2-ja chat | 1 |

## 4. Evaluation added to the suite

- `lm-eval`: the held-out generated rows. Teacher-forced answers are scored as exact when every answer token is the top prediction, and reported by distance (passage to question: <2k, 2–8k, >8k).
- ChouBun wiki_qa / edinet_qa: the same scoring on the gold answers, rows cut to 8k / 16k.
- Everything already in the suite: KL, ARC/HellaSwag/MMLU/JCQA, the MMLU A share, pairs, and needle16 at 4k/16k/32k. The 32k pairs need the chunked window attention for evaluation (section 5).

## 5. The run

On 0.8B with Vast 4× RTX 5090:

1. Generate the Q&A on all 4 GPUs (vLLM, Qwen3.5-9B, one process per GPU).
2. Run four stage-2 variants on 8k rows, 20M tokens each. All start from A256's stage 1, except B3, which has its own stage 1 without LoRA. A256R from T2 is the baseline: it is re-evaluated with the new tests and is not retrained.

| run | data | KL positions | LoRA |
|---|---|---|---|
| B1 | lm-v0 mix | answers first (`--focus-answers 1024`) | yes |
| B2 | lm-v0 mix + invented facts on 20% of rows | answers first | yes |
| B3 | lm-v0 mix | answers first | none (stage 1 with `--lora-r 0`, stage 2 `--train mem`) |
| B4 | lm-v0 mix | random (as before) | yes |

Before this run:

- Evaluation at 32k gets a chunked window attention, so the masks stay small.
- The builder and the packer additions are tested on CPU here.

## 6. Decision lines (fixed now)

lm-v0 counts as better than A256R if B1 or B3, against A256R:

- keeps MMLU letter within 0.03 of the teacher, with A share ≤ 0.45;
- keeps KL ≤ 0.06;
- gains ≥ 0.10 on lm-eval >8k, or on ChouBun;
- loses no more than 0.03 on needle16 32k.

If B3 meets the lines, the 27B run trains no LoRA.
