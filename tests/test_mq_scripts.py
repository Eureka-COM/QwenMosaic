"""The MosaicQwen stage scripts end to end on a tiny random model: stage 1 -> stage 2 ->
export -> reload, with resume, gradient checkpointing and the train-everything mode."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from conftest import tiny_qwen35

ROOT = Path(__file__).resolve().parents[1]
CONV = ["--short-heads", "2", "--long-heads", "2", "--head-dim", "16", "--window", "8", "--skip", "4", "--random-skip", "4"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    """A saved tiny Qwen3.5 text model, a matching tokenizer and a small text corpus."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    d = tmp_path_factory.mktemp("tiny")
    rng = random.Random(0)
    words = ["memory", "mosaic", "key", "value", "the", "a", "of", "reads", "writes", "token", "layer", "model",
             "long", "short", "window", "past", "next", "state", "kernel", "norm", "gate", "head", "is", "and"]
    docs = [" ".join(rng.choice(words) for _ in range(rng.randrange(40, 160))) for _ in range(300)]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.train_from_iterator(docs, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<|endoftext|>", "<pad>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|endoftext|>", pad_token="<pad>")
    model = tiny_qwen35()
    model.config.eos_token_id = tok.eos_token_id
    model.save_pretrained(d / "model")
    tok.save_pretrained(d / "model")
    with (d / "docs.jsonl").open("w") as f:
        for t in docs:
            f.write(json.dumps({"text": t}) + "\n")
    # documents about six topics (four of the words each), for the rows of related documents
    for name, seed, n in (("topics.jsonl", 1, 360), ("topics_fresh.jsonl", 2, 240)):
        r = random.Random(seed)
        with (d / name).open("w") as f:
            for i in range(n):
                own = words[4 * (i % 6): 4 * (i % 6) + 4]
                text = " ".join(r.choice(own) if r.random() < 0.85 else r.choice(words) for _ in range(r.randrange(20, 60)))
                f.write(json.dumps({"text": text, "topic": i % 6}) + "\n")
    return d


def _run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def _events(out):
    return [json.loads(line) for line in (Path(out) / "progress.jsonl").read_text().splitlines()]


def test_pipeline(tiny_dir, tmp_path):
    model, data = tiny_dir / "model", tiny_dir / "docs.jsonl"
    common = ["--model", model, "--data", data, "--seq-len", 48, "--bsz", 2, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu"]

    # stage 1: 6 of 12 steps (stopped by --steps), then resumed to the end
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", *common, *CONV, "--steps", 12, "--eval-every", 6, "--lr", "3e-3", "--warmup", 2, "--out", s1)
    ev = _events(s1)
    assert ev[0]["event"] == "start" and ev[-1]["event"] == "done" and ev[-1]["step"] == 12
    evals = [e for e in ev if e["event"] == "eval"]
    assert evals[-1]["rel_mse_mean"] < evals[0]["rel_mse_mean"]            # the memories learned
    steps = [e for e in ev if e["event"] == "step"]
    assert steps[-1]["loss"] < steps[0]["loss"]
    res = json.loads((s1 / "result.json").read_text())
    assert res["status"] == "done" and res["step"] == 12
    meta = json.loads((s1 / "delta" / "mq_config.json").read_text())
    assert meta["attention_parameters_left"] == 0 and meta["mq_config"]["layers"] == [3, 7]
    run = json.loads((s1 / "run.json").read_text())
    assert run["attention_parameters_in_student"] == 0
    assert run["backends"]["upstream_commit"].startswith("c2ca0e8")

    s1b = tmp_path / "s1b"
    _run("mq_stage1.py", *common, *CONV, "--steps", 16, "--eval-every", 100, "--resume", s1, "--out", s1b)
    evb = _events(s1b)
    assert evb[0]["resumed_from"] == str(s1) and evb[-1]["step"] == 16
    assert [e["step"] for e in evb if e["event"] == "step"][0] == 13

    # stage 2: memories + LoRA, shared teacher
    s2 = tmp_path / "s2"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 6, "--eval-every", 3, "--positions", 16,
         "--lora-r", 2, "--lr", "1e-3", "--out", s2)
    ev2 = _events(s2)
    assert ev2[-1]["event"] == "done"
    meta2 = json.loads((s2 / "delta" / "mq_config.json").read_text())
    assert meta2["lora"] and meta2["extra"]["train"] == "mem+lora"
    e2 = [e for e in ev2 if e["event"] == "eval"]
    assert e2[0]["kl"] > 0 and all(torch.isfinite(torch.tensor(e["kl"])) for e in e2)

    # stage 2 with gradient checkpointing, memories only
    s2c = tmp_path / "s2c"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 2, "--eval-every", 100, "--positions", 16,
         "--train", "mem", "--grad-checkpoint", "--out", s2c)
    assert _events(s2c)[-1]["event"] == "done"

    # stage 2 training every weight, with a separate teacher and the hidden-state term
    s2a = tmp_path / "s2a"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 2, "--eval-every", 100, "--positions", 16,
         "--train", "all", "--hidden-weight", "0.1", "--out", s2a)
    assert json.loads((s2a / "run.json").read_text())["teacher"] == "separate copy"

    # evaluation and export of the stage-2 model
    ev_out = tmp_path / "eval"
    _run("mq_eval.py", "--model", model, "--delta", s2 / "delta", "--data", data, "--seq-len", 48, "--eval-rows", 2,
         "--recall-distances", "8", "--recall-n", 1, "--no-samples", "--device", "cpu", "--out", ev_out)
    m = json.loads((ev_out / "metrics.json").read_text())
    assert m["kl"] >= 0 and "rel_mse" in m
    ex = tmp_path / "export"
    rep = json.loads(_run("mq_export.py", "--model", model, "--delta", s2 / "delta", "--out", ex, "--save-dtype", "fp32",
                          "--device", "cpu").strip().splitlines()[-1])
    assert rep["attention_parameters_left"] == 0 and rep["attention_parameters_after_reload"] == 0
    assert rep["attention_modules_after_reload"] == 0 and rep["reload_max_logit_diff"] < 1e-3
    keys = set()
    from safetensors import safe_open
    for f in ex.glob("model-*.safetensors"):
        with safe_open(str(f), "pt") as sf:
            keys |= set(sf.keys())
    assert not any("self_attn" in k or ".q_proj" in k or ".k_proj" in k for k in keys)
    assert any("short_memory.proj_kf" in k for k in keys) and any("long_memory.proj_out" in k for k in keys)
    assert not any("lora_" in k for k in keys)                              # merged


def test_pipeline_with_every_layer_replaced(tiny_dir, tmp_path):
    """--replace all: every layer (the Gated DeltaNet ones included) becomes a Mosaics block, and the
    same stage scripts, evaluation and export run on it."""
    model, data = tiny_dir / "model", tiny_dir / "docs.jsonl"
    common = ["--model", model, "--data", data, "--seq-len", 48, "--bsz", 2, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu"]
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", *common, *CONV, "--replace", "all", "--steps", 12, "--eval-every", 6, "--lr", "3e-3",
         "--warmup", 2, "--out", s1)
    meta = json.loads((s1 / "delta" / "mq_config.json").read_text())
    n_layers = json.loads((model / "config.json").read_text())
    n_layers = (n_layers.get("text_config") or n_layers)["num_hidden_layers"]
    assert meta["mq_config"]["replace"] == "all" and meta["mq_config"]["layers"] == list(range(n_layers))
    evals = [e for e in _events(s1) if e["event"] == "eval"]
    assert evals[-1]["rel_mse_mean"] < evals[0]["rel_mse_mean"]
    assert set(map(int, evals[-1]["rel_mse"])) == set(range(n_layers))      # every layer is matched to its original

    s2 = tmp_path / "s2"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 4, "--eval-every", 2, "--positions", 16,
         "--lora-r", 2, "--lr", "1e-3", "--grad-checkpoint", "--ce-weight", "0.5", "--out", s2)
    e2 = [e for e in _events(s2) if e["event"] == "eval"]
    assert e2 and all(torch.isfinite(torch.tensor(e["kl"])) for e in e2)

    ev_out = tmp_path / "eval"
    _run("mq_eval.py", "--model", model, "--delta", s2 / "delta", "--data", data, "--seq-len", 48, "--eval-rows", 2,
         "--recall-distances", "8", "--recall-n", 1, "--no-samples", "--device", "cpu", "--out", ev_out)
    assert json.loads((ev_out / "metrics.json").read_text())["kl"] >= 0
    ex = tmp_path / "export"
    rep = json.loads(_run("mq_export.py", "--model", model, "--delta", s2 / "delta", "--out", ex, "--save-dtype", "fp32",
                          "--device", "cpu").strip().splitlines()[-1])
    assert rep["attention_parameters_left"] == 0 and rep["attention_modules_after_reload"] == 0
    assert rep["reload_max_logit_diff"] < 1e-3
    from safetensors import safe_open
    keys = set()
    for f in ex.glob("model-*.safetensors"):
        with safe_open(str(f), "pt") as sf:
            keys |= set(sf.keys())
    assert not any("self_attn" in k or "linear_attn" in k for k in keys)    # neither attention nor Gated DeltaNet is left


def test_cluster_rows_hold_related_documents_and_keep_whole_clusters_out_of_training(tiny_dir):
    from transformers import AutoTokenizer
    from mmllm.mq_data import ClusterRowPacker, cluster_documents, context_row, load_source
    tok = AutoTokenizer.from_pretrained(tiny_dir / "model")
    src = load_source(str(tiny_dir / "topics.jsonl"))
    topic = [i % 6 for i in range(len(src.docs))]
    assign = cluster_documents(tok, src, cluster_size=60, seed=0)["assign"].tolist()
    assert assign == cluster_documents(tok, src, cluster_size=60, seed=0)["assign"].tolist()       # deterministic
    by = {}
    for c, t in zip(assign, topic):
        by.setdefault(c, []).append(t)
    purity = sum(max(ts.count(t) for t in set(ts)) for ts in by.values()) / len(topic)
    assert len(by) == 6 and purity > 0.9                                   # the clusters are the topics

    pk = ClusterRowPacker(tok, [src], seq_len=256, seed=0, cluster_size=20, holdout_frac=0.2)
    gr = pk.groups[src.name]
    assert gr["eval"] and gr["train"] and not set(gr["eval"]) & set(gr["train"])
    held_docs = {i for c in gr["eval"] for i in gr["members"][c]}
    assert 0.15 * len(src.docs) <= len(held_docs) <= 0.35 * len(src.docs)
    text_of = {tuple(pk._encode(src, d)): i for i, d in enumerate(src.docs)}

    def docs_of(row):                       # the complete documents of a row (the last one may be cut)
        out, cur = [], []
        for t in row:
            if t == pk.sep_id:
                out.append(text_of[tuple(cur)]); cur = []
            else:
                cur.append(t)
        return out

    rows = pk.batch(12)
    assert rows.shape == (12, 256)
    for row in rows.tolist():
        ds = docs_of(row)
        assert len(ds) >= 3 and not set(ds) & held_docs                    # training rows never read held-out clusters
        topics = [topic[i] for i in ds]
        assert max(topics.count(t) for t in set(topics)) / len(topics) > 0.8    # one topic per row
    for row in pk.eval_rows(4).tolist():
        assert set(docs_of(row)) <= held_docs
    assert torch.equal(pk.eval_rows(4), pk.eval_rows(4))
    d = pk.describe()
    assert d["rows"] == "cluster" and d["sources"][0]["held_out_clusters"] == len(gr["eval"])

    cases = pk.context_cases(3, max_tokens=256, target_tokens=(8, 24), context_doc_tokens=40, min_context_docs=2)
    assert len(cases) == 3
    for c in cases:
        assert 8 <= len(c["target"]) <= 24 and len(c["related"]) >= 2 and c["doc"] in held_docs
        assert all(d[-1] == pk.sep_id for d in c["related"] + c["unrelated"])
        row0, start0 = context_row(c, 0)
        row2, start2 = context_row(c, 2)
        full, start = context_row(c, len(c["related"]))
        assert (row0, start0) == (c["target"], 0) and len(full) <= 256
        assert row2 == c["related"][1] + c["related"][0] + c["target"] and row2[start2:] == c["target"]
        assert full[-len(row2):] == row2                                    # more context is added in front
        cl = gr["members"][c["cluster"]]
        rel = [text_of[tuple(d[:-1])] for d in c["related"] if tuple(d[:-1]) in text_of]
        assert set(rel) <= set(cl) and c["doc"] not in rel
        unrel = [text_of[tuple(d[:-1])] for d in c["unrelated"] if tuple(d[:-1]) in text_of]
        assert not set(unrel) & set(cl)


def test_pipeline_with_documents_and_a_cluster_memory(tiny_dir, tmp_path):
    """Plan section 10, step 2: rows of related documents, memories confined to the document, a cluster
    memory for the earlier documents, the next-token loss mixed in; then the context-growth evaluation."""
    model, data, fresh = tiny_dir / "model", tiny_dir / "topics.jsonl", tiny_dir / "topics_fresh.jsonl"
    common = ["--model", model, "--data", data, "--seq-len", 128, "--bsz", 1, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu", "--rows", "cluster", "--cluster-size", 30, "--holdout-frac", "0.2"]
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", *common, *CONV, "--replace", "all", "--bias", "doc_causal", "--cluster-heads", 2,
         "--steps", 10, "--eval-every", 5, "--lr", "3e-3", "--warmup", 2, "--out", s1)
    meta = json.loads((s1 / "delta" / "mq_config.json").read_text())
    cfg = meta["mq_config"]
    assert (cfg["attn_bias_type"], cfg["n_cluster_heads"], cfg["replace"]) == ("doc_causal", 2, "all")
    from transformers import AutoTokenizer
    assert cfg["eos_token_id"] == AutoTokenizer.from_pretrained(model).convert_tokens_to_ids("<|endoftext|>")
    run = json.loads((s1 / "run.json").read_text())
    assert run["data"]["rows"] == "cluster" and run["data"]["sources"][0]["held_out_clusters"] >= 1
    evals = [e for e in _events(s1) if e["event"] == "eval"]
    assert evals[-1]["rel_mse_mean"] < evals[0]["rel_mse_mean"]

    s2 = tmp_path / "s2"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 4, "--eval-every", 2, "--positions", 32,
         "--lora-r", 2, "--lr", "1e-3", "--grad-checkpoint", "--ce-weight", "0.5", "--out", s2)
    e2 = [e for e in _events(s2) if e["event"] == "eval"]
    assert e2 and all(torch.isfinite(torch.tensor(e["kl"])) for e in e2)
    assert json.loads((s2 / "delta" / "mq_config.json").read_text())["mq_config"]["n_cluster_heads"] == 2

    # a second student without documents or cluster memory (step 1's kind), for the comparison
    plain = tmp_path / "plain"
    _run("mq_stage1.py", "--model", model, "--data", data, "--seq-len", 128, "--bsz", 1, "--eval-rows", 2, "--device", "cpu",
         *CONV, "--replace", "all", "--steps", 4, "--eval-every", 100, "--out", plain)

    ctx = tmp_path / "ctx"
    _run("mq_context.py", "--model", model, "--data", fresh, "--docs", 240, "--student", f"docs={s2 / 'delta'}",
         "--student", f"all={plain / 'delta'}", "--seq-len", 256, "--n-per-source", 6, "--ks", "0,1,2", "--min-context-docs", 2,
         "--target-min", 8, "--target-max", 24, "--context-doc-tokens", 40, "--cluster-size", 40, "--pad-to", 64,
         "--device", "cpu", "--out", ctx)
    res = json.loads((ctx / "context.json").read_text())
    assert res["n_cases"] == 6 and res["ks"] == ["0", "1", "2", "max", "unrelated"]
    assert set(res["models"]) == {"teacher", "docs", "docs/no-cluster", "all"}
    for m in res["models"].values():
        assert set(m["loss"]) == set(res["ks"]) and m["G"]["lo"] <= m["G"]["mean"] <= m["G"]["hi"]
    assert "docs - all" in res["pairs"] and "G_over_teacher" in res["models"]["docs"]
    c = res["cases"][0]["loss"]
    # without its cluster memory the student cannot see the documents before the target: the context changes
    # nothing but the leaky-average key of the first tokens; with it the context changes the loss
    assert abs(c["docs/no-cluster"]["max"] - c["docs/no-cluster"]["unrelated"]) < abs(c["docs"]["max"] - c["docs"]["0"]) + 1e-3
    assert c["docs"]["max"] != c["docs"]["0"]

    # the usual evaluation and the export run on this model as on the others
    ev_out = tmp_path / "eval"
    _run("mq_eval.py", "--model", model, "--delta", s2 / "delta", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48,
         "--eval-rows", 2, "--recall-distances", "8", "--recall-n", 1, "--no-samples", "--device", "cpu", "--out", ev_out)
    assert json.loads((ev_out / "metrics.json").read_text())["kl"] >= 0
    ex = tmp_path / "export"
    rep = json.loads(_run("mq_export.py", "--model", model, "--delta", s2 / "delta", "--out", ex, "--save-dtype", "fp32",
                          "--device", "cpu").strip().splitlines()[-1])
    assert rep["attention_parameters_left"] == 0 and rep["attention_modules_after_reload"] == 0
    assert rep["reload_max_logit_diff"] < 1e-3


def test_vocab_loss_backward_is_the_same_gradient():
    """The loss over the vocabulary computed a chunk of positions at a time (27B: the card has no
    room for positions x vocabulary tensors) gives the gradient of the loss computed at once."""
    import torch.nn.functional as F
    from mmllm.mq_train import vocab_loss_backward
    torch.manual_seed(0)
    n, d, v = 37, 12, 50
    x, ht = torch.randn(n, d), torch.randn(n, d)
    target = torch.randint(0, v, (n,))
    for ce_w, with_extra, chunk, kl_w in ((0.0, False, 8, 1.0), (0.3, False, 5, 1.0), (0.0, True, 37, 1.0),
                                          (0.2, True, 100, 1.0), (1.0, False, 8, 0.0), (0.5, True, 16, 0.25)):
        body = torch.nn.Linear(d, d)                       # stands for the model below the head
        head_s, head_t = torch.nn.Linear(d, v, bias=False), torch.nn.Linear(d, v, bias=False)
        scale = 0.25

        def extra_of(h):
            return h.pow(2).mean() * 0.1 if with_extra else None

        # at once
        h = body(x)
        t_logp = F.log_softmax(head_t(ht), -1).detach()
        s_logp = F.log_softmax(head_s(h), -1)
        kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()
        ce = F.nll_loss(s_logp, target)
        loss = (kl_w * kl + ce_w * ce) * scale
        if with_extra:
            loss = loss + extra_of(h)
        loss.backward()
        ref = [p.grad.clone() for p in (*body.parameters(), *head_s.parameters())]
        for p in (*body.parameters(), *head_s.parameters()):
            p.grad = None
        # in chunks
        h = body(x)
        kl2, ce2 = vocab_loss_backward(head_s, head_t, h, ht, target, ce_weight=ce_w, kl_weight=kl_w, scale=scale,
                                       chunk=chunk, extra=extra_of(h))
        got = [p.grad for p in (*body.parameters(), *head_s.parameters())]
        assert abs(kl2 - kl.item()) < 1e-5 and abs(ce2 - ce.item()) < 1e-5
        for a, b in zip(ref, got):
            assert torch.allclose(a, b, atol=1e-6, rtol=1e-5), (ce_w, with_extra, chunk, (a - b).abs().max())
        assert all(p.grad is None for p in head_t.parameters())
    with pytest.raises(ValueError):
        vocab_loss_backward(head_s, head_t, body(x), ht, target, ce_weight=0.0, kl_weight=0.0)


def test_stage2_on_the_text_alone_with_every_weight_trained(tiny_dir, tmp_path):
    """--kl-weight 0 --ce-weight 1 --train all: no distillation; the converted model is trained on the
    next token with all its weights, and the KL to the original is still measured."""
    model, data = tiny_dir / "model", tiny_dir / "docs.jsonl"
    common = ["--model", model, "--data", data, "--seq-len", 48, "--bsz", 2, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu"]
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", *common, *CONV, "--replace", "all", "--steps", 4, "--eval-every", 4, "--out", s1)
    s2 = tmp_path / "s2"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 6, "--eval-every", 3, "--positions", 16,
         "--train", "all", "--kl-weight", "0", "--ce-weight", "1", "--lr", "1e-3", "--out", s2)
    ev = _events(s2)
    steps = [e for e in ev if e["event"] == "step"]
    assert steps and all(e["kl"] == e["kl"] and e["ce"] > 0 for e in steps)
    assert steps[-1]["ce"] < steps[0]["ce"]
    run = json.loads((s2 / "run.json").read_text())
    assert run["teacher"] == "separate copy"
    # Evaluation: the delta carries base weights, so the teacher must be a separate copy of the base model.
    # Its loss is then the same as in the evaluation of a delta that left the base alone.
    assert json.loads((s2 / "delta" / "mq_config.json").read_text())["base_tensors"] > 0
    assert json.loads((s1 / "delta" / "mq_config.json").read_text())["base_tensors"] == 0
    ev = ["--model", model, "--data", data, "--seq-len", 48, "--eval-rows", 2, "--recall-distances", "8", "--recall-n", 1,
          "--no-samples", "--device", "cpu"]
    _run("mq_eval.py", *ev, "--delta", s1 / "delta", "--out", tmp_path / "e1")
    _run("mq_eval.py", *ev, "--delta", s2 / "delta", "--out", tmp_path / "e2")
    m1 = json.loads((tmp_path / "e1" / "metrics.json").read_text())
    m2 = json.loads((tmp_path / "e2" / "metrics.json").read_text())
    assert (m1["teacher"], m2["teacher"]) == ("shared weights", "separate copy")
    assert abs(m1["nll_teacher"] - m2["nll_teacher"]) < 1e-4
    assert abs(m1["nll_student"] - m2["nll_student"]) > 1e-3        # the student did change


def test_chat_documents_without_a_chat_template_become_plain_text(tiny_dir):
    """A base model's tokenizer may have no chat template: chat data is then written out as plain turns."""
    from transformers import AutoTokenizer
    from mmllm.mq_data import RowPacker, Source
    tok = AutoTokenizer.from_pretrained(tiny_dir / "model")
    assert not getattr(tok, "chat_template", None)
    turns = [{"role": "user", "content": "memory key"}, {"role": "assistant", "content": "value token"}]
    src = Source(name="chat", docs=[turns] * 40, weight=1.0, is_chat=True)
    rows = RowPacker(tok, [src], seq_len=32).batch(2)
    assert rows.shape == (2, 32)
    text = tok.decode(rows[0])
    assert "memory" in text and "value" in text


def test_every_script_a_plan_names_accepts_what_the_runner_adds():
    """research/colab/runner.py appends --out and --max-minutes to every run (a plan of 2026-11-13 named a
    script without --max-minutes and its run stopped at the argument parser)."""
    scripts = set()
    for f in (ROOT / "research" / "colab" / "plans").glob("mq-*.json"):
        for run in json.loads(f.read_text())["runs"]:
            scripts.add(run["script"])
    assert scripts
    for s in sorted(scripts):
        src = (ROOT / s).read_text()
        assert '"--out"' in src and '"--max-minutes"' in src, s


@pytest.mark.parametrize("which", ["qwen35", "qwen3"])
def test_stage1_control_trains_a_fresh_mixer_beside_the_memories(tiny_dir, tmp_path, which):
    """scripts/mq_stage1_control.py: for every layer, the memories and a newly initialised mixer of the
    original's type are trained on the same batches towards the same target; both errors are reported
    per layer and by the type of the original layer. Also on a model with attention in every layer."""
    model = tiny_dir / "model"
    if which == "qwen3":
        from conftest import tiny_attention_only
        from transformers import AutoTokenizer
        model = tmp_path / "qwen3"
        tok = AutoTokenizer.from_pretrained(tiny_dir / "model")
        m = tiny_attention_only("qwen3")
        m.config.eos_token_id = tok.eos_token_id
        m.save_pretrained(model)
        tok.save_pretrained(model)
    out = tmp_path / "fit"
    _run("mq_stage1_control.py", "--model", model, "--data", tiny_dir / "docs.jsonl", *CONV, "--replace", "all",
         "--seq-len", 48, "--bsz", 2, "--tokens", 48 * 2 * 30, "--eval-every", 10, "--eval-rows", 2, "--log-every", 5,
         "--lr", "3e-3", "--control-lr", "3e-3,1e-5", "--warmup", 2, "--device", "cpu", "--out", out)
    res = json.loads((out / "result.json").read_text())
    n_layers = json.loads((model / "config.json").read_text())["num_hidden_layers"]
    assert res["status"] == "done" and res["step"] == 30
    # a control per learning rate, from the same new weights; "the control" is the one that ends lowest
    assert set(res["controls"]) == {"0.003", "1e-05"} and res["control_lr"] == "0.003"
    assert res["control"] == res["controls"]["0.003"]
    assert res["controls"]["0.003"]["mean"] < res["controls"]["1e-05"]["mean"]
    for k in ("mm", "control"):
        assert set(map(int, res[k]["layers"])) == set(range(n_layers))
        assert all(v == v and v >= 0 for v in res[k]["layers"].values())
    kinds = set(res["kinds"].values())
    assert kinds == ({"linear_attention", "full_attention"} if which == "qwen35" else {"full_attention"})
    assert all(k in res["mm"] and k in res["control"] for k in kinds)
    evals = [e for e in _events(out) if e["event"] == "eval"]
    assert evals[0]["step"] == 0 and evals[-1]["mm"] < evals[0]["mm"] and evals[-1]["control"] < evals[0]["control"]
    # the control starts from new weights: before training it does not reproduce the original mixer
    assert evals[0]["control"] > 0.5
    run = json.loads((out / "run.json").read_text())
    assert all(v > 0 for v in run["control_parameters_per_layer"].values())


def test_memories_started_from_the_original_mixers_weights(tiny_dir, tmp_path):
    """--init teacher-ov / teacher-ovk: values and output (and keys) come from the original mixer; every
    layer of both types is filled, the run trains as before, and before training the error is not worse
    than with upstream's random start."""
    model, data = tiny_dir / "model", tiny_dir / "docs.jsonl"
    common = ["--model", model, "--data", data, "--seq-len", 48, "--bsz", 2, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu", *CONV, "--replace", "all", "--steps", 6, "--eval-every", 3, "--no-optim-save"]
    first = {}
    for init in ("upstream", "teacher-ov", "teacher-ovk"):
        out = tmp_path / init
        _run("mq_stage1.py", *common, "--init", init, "--out", out)
        ev = [e for e in _events(out) if e["event"] == "eval"]
        first[init] = ev[0]["rel_mse_mean"]
        assert all(e["rel_mse_mean"] == e["rel_mse_mean"] for e in ev)
        run = json.loads((out / "run.json").read_text())
        assert run["init"] == init
        if init != "upstream":
            rep = run["init_report"]
            assert len(rep["layers"]) == 8 and all(m["filled"] > 0 for l in rep["layers"].values() for m in l["memories"].values())
            assert len(rep["value_scale"]) == 8
    # with the fitted gain the start is never worse than silence (error 1), whatever the values' size
    out = tmp_path / "gain"
    _run("mq_stage1.py", *common, "--init", "teacher-ov", "--init-gain", "--out", out)
    ev = [e for e in _events(out) if e["event"] == "eval"]
    assert ev[0]["rel_mse_mean"] <= 1.0 + 1e-3
    assert len(json.loads((out / "run.json").read_text())["init_report"]["gain"]) == 8


def test_low_rank_factors_reproduce_the_heads_output_map():
    from mmllm.teacher_init import _key_dirs, _low_rank
    torch.manual_seed(0)
    o, v = torch.randn(40, 8), torch.randn(8, 40)
    a, b = _low_rank(o, v, 8)
    assert torch.allclose(a @ b, o @ v, atol=1e-4)
    a, b = _low_rank(o, v, 3)
    u, s, wh = torch.linalg.svd(o @ v)
    assert torch.allclose(a @ b, (u[:, :3] * s[:3]) @ wh[:3], atol=1e-4)
    q, k = torch.randn(8, 40), torch.randn(8, 40)
    kd = _key_dirs(q, k, 16)
    sym = (q.T @ k + k.T @ q) / 2
    want = torch.linalg.eigh(sym)
    best = (want[1][:, want[0] > 1e-6] * want[0][want[0] > 1e-6]) @ want[1][:, want[0] > 1e-6].T
    assert torch.allclose(kd.T @ kd, best, atol=1e-3)


def test_progressive_replacement_ends_with_every_layer_replaced(tiny_dir, tmp_path):
    """--progressive: early steps run some layers as the original, the share falls to zero, and what is
    evaluated and saved is the fully converted model (no original layer in it)."""
    model, data = tiny_dir / "model", tiny_dir / "docs.jsonl"
    common = ["--model", model, "--data", data, "--seq-len", 48, "--bsz", 2, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu"]
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", *common, *CONV, "--replace", "all", "--steps", 4, "--eval-every", 4, "--out", s1)
    s2 = tmp_path / "s2"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 12, "--eval-every", 6, "--positions", 16,
         "--lora-r", 2, "--grad-checkpoint", "--progressive", "0.5", "--out", s2)
    steps = [e for e in _events(s2) if e["event"] == "step"]
    kept = [e["orig_layers"] for e in steps]
    assert kept[0] > 4 and all(k == 0 for k in kept[6:]) and all(e["kl"] == e["kl"] for e in steps)
    meta = json.loads((s2 / "delta" / "mq_config.json").read_text())
    assert meta["attention_parameters_left"] == 0 and meta["base_tensors"] == 0
    ex = json.loads(_run("mq_export.py", "--model", model, "--delta", s2 / "delta", "--out", tmp_path / "ex",
                         "--save-dtype", "fp32", "--device", "cpu").strip().splitlines()[-1])
    assert ex["attention_modules_after_reload"] == 0 and ex["reload_max_logit_diff"] < 1e-3


def test_keep_original_runs_those_layers_as_the_original():
    from conftest import tiny_qwen35
    from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen
    m = tiny_qwen35()
    mq = convert_to_mosaic_qwen(m, MQConfig(replace="all", n_short_heads=2, n_long_heads=2, head_dim=16, window=8, skip=4,
                                            random_skip=4))
    ids = torch.randint(8, 300, (1, 20))
    with torch.no_grad():
        with mq.teacher():
            t = m(input_ids=ids, use_cache=False).logits
        s = m(input_ids=ids, use_cache=False).logits
        mq.keep_original(range(8))
        allo = m(input_ids=ids, use_cache=False).logits
        mq.keep_original([0, 1, 2])
        part = m(input_ids=ids, use_cache=False).logits
        mq.keep_original(())
        back = m(input_ids=ids, use_cache=False).logits
    assert torch.allclose(allo, t, atol=1e-5) and torch.equal(back, s)
    assert not torch.allclose(part, t, atol=1e-3) and not torch.allclose(part, s, atol=1e-3)


def test_a_stopped_stage2_run_saves_before_it_ends(tiny_dir, tmp_path):
    """The runner stops a run with SIGTERM (/content/STOP). Stage 2 then ends at the next step and saves
    its weights, so a later run resumes from there instead of from the last periodic save."""
    import signal
    import subprocess
    import time
    model, data = tiny_dir / "model", tiny_dir / "docs.jsonl"
    common = ["--model", model, "--data", data, "--seq-len", 48, "--bsz", 2, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu"]
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", *common, *CONV, "--replace", "all", "--steps", 2, "--eval-every", 2, "--out", s1)
    s2 = tmp_path / "s2"
    cmd = [sys.executable, str(ROOT / "scripts" / "mq_stage2.py"), *map(str, common), "--delta-in", str(s1 / "delta"),
           "--steps", "100000", "--eval-every", "100000", "--positions", "16", "--lora-r", "2", "--out", str(s2)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 240
    while time.time() < deadline:
        f = s2 / "progress.jsonl"
        if f.exists() and sum(1 for l in f.read_text().splitlines() if '"event": "step"' in l) >= 3:
            break
        time.sleep(1)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=240)
    assert proc.returncode == 0, out[-2000:]
    res = json.loads((s2 / "result.json").read_text())
    assert res["status"] == "budget" and 1 <= res["step"] < 100000
    meta = json.loads((s2 / "delta" / "mq_config.json").read_text())
    assert meta["extra"]["step"] == res["step"]


def test_full_conversion_study_options(tiny_dir, tmp_path):
    """plan-full-conversion-0p8b.md: the fixed evaluation set, a constant learning rate, the block unit
    of stage 1, chosen layers, the long memory's plain key and the memories' own rate in stage 2."""
    model, data, topics = tiny_dir / "model", tiny_dir / "docs.jsonl", tiny_dir / "topics_fresh.jsonl"
    es = tmp_path / "evalset.pt"
    _run("mq_evalset.py", "--model", model, "--kind", f"docs={data}", "--kind", f"topics={topics}", "--trained", "docs",
         "--docs", 300, "--holdout", 20, "--rows", 3, "--seq-len", 48, "--out", es)
    blob = torch.load(es)
    assert set(blob["rows"]) == {"docs", "topics"} and tuple(blob["rows"]["docs"].shape) == (3, 48)
    assert blob["meta"]["kinds"]["docs"]["held_out_docs"] == 20
    common = ["--model", model, "--data", data, "--seq-len", 48, "--bsz", 2, "--eval-rows", 2, "--log-every", 1,
              "--device", "cpu", "--docs", 300, "--holdout-docs", 20, "--evalset", es, "--evalset-rows", 2]

    # stage 1, block unit, constant rate, layers 1 and 3 only, plain long key
    s1 = tmp_path / "s1b"
    _run("mq_stage1.py", *common, *CONV, "--replace", "layers:1,3", "--long-key-feature", "plain", "--unit", "block",
         "--lora-r", 2, "--lr-schedule", "constant", "--steps", 6, "--eval-every", 3, "--lr", "3e-3", "--warmup", 2,
         "--out", s1)
    ev = _events(s1)
    assert ev[-1]["event"] == "done"
    lrs = [e["lr"] for e in ev if e["event"] == "step"]
    assert lrs[-1] == lrs[2] == 3e-3                                   # held after the warm-up
    steps = [e for e in ev if e["event"] == "step"]
    assert steps[-1]["loss"] < steps[0]["loss"]
    ese = [e for e in ev if e["event"] == "evalset"]
    assert ese[-1]["final"] and set(ese[-1]["by_kind"]) == {"docs", "topics"}
    assert len(ese[-1]["by_kind"]["docs"]["row_kl"]) == 3 and len(ese[0]["kl_by_kind"]) == 2
    assert ese[-1]["kl_trained"] == ese[-1]["by_kind"]["docs"]["kl"]
    meta = json.loads((s1 / "delta" / "mq_config.json").read_text())
    assert meta["mq_config"]["layers"] == [1, 3] and meta["mq_config"]["long_key_feature"] == "plain"
    assert meta["lora"]                                               # the block's FFN LoRA is saved
    res = json.loads((s1 / "result.json").read_text())
    assert "by_kind" in res["eval"]["evalset"]

    # stage 2 from it, memories at their own rate
    s2 = tmp_path / "s2m"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--steps", 4, "--eval-every", 2, "--positions", 16,
         "--lora-r", 2, "--lr", "1e-3", "--lr-mem", "3e-3", "--lr-schedule", "constant", "--warmup", 1, "--out", s2)
    ev2 = _events(s2)
    assert ev2[-1]["event"] == "done"
    run = json.loads((s2 / "run.json").read_text())
    assert run["lr_mem"] == 3e-3 and run["mq_config"]["layers"] == [1, 3]

    # stage 2 without stage 1 (A0)
    s2z = tmp_path / "s2z"
    _run("mq_stage2.py", *common, *CONV, "--replace", "all", "--steps", 2, "--eval-every", 100, "--positions", 16,
         "--lora-r", 2, "--out", s2z)
    assert json.loads((s2z / "run.json").read_text())["mq_config"]["layers"] == list(range(8))

    # the comparison against the control (two controls: s1 twice is not needed, s2 and s2z are runs of one evaluation set)
    out = json.loads(_run("mq_compare.py", "--control", f"F0a={s2}", "--control", f"F0b={s2z}", "--run", f"A={s2}",
                          "--evalset", es))
    assert out["trained"] == ["docs"] and out["untrained"] == ["topics"]
    a = out["runs"]["A"]
    assert a["verdict"] in ("worked", "no effect", "worse", "between") and len(a["ci95"]) == 2


def test_mplus_gdn_injected_into_a_deltanet_short_memory(tiny_dir, tmp_path):
    """M+: the GDN layers' short memory is upstream's DeltaNet started from the GDN's weights; it
    starts nearer the original mixer than a random DeltaNet, the gain fit helps, stage 1 runs."""
    from mmllm.gdn_inject import inject, short_error, zero_long_outputs
    from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
    cfg = MQConfig(n_short_heads=2, n_long_heads=2, head_dim=16, window=8, skip=4, random_skip=0, replace="all",
                   layout="short_flat", long_key_feature="plain", linear_short="deltanet")
    mq = convert_to_mosaic_qwen(model, cfg)
    gdn = [i for i, l in mq.layers.items() if l.block_type == "linear_attention"]
    assert all(type(mq.layers[i].block.short_memory).__name__ == "DeltaNet" for i in gdn)
    assert all(type(mq.layers[i].block.short_memory).__name__ == "MosaicsMemory" for i in mq.layers if i not in gdn)
    rows = torch.randint(10, 300, (2, 24))
    rand = short_error(mq, model, rows, "cpu")["mean"]
    rep = inject(mq)
    assert sorted(rep) == gdn and zero_long_outputs(mq, gdn) == len(gdn)
    res = short_error(mq, model, rows, "cpu", fit=True)
    assert res["mean"] < rand                                    # nearer the original than random weights
    assert all(res["after_fit"][i] <= res["before"][i] + 1e-6 for i in gdn)   # the gain never makes it worse
    # the block's memories add exactly the short memory's output at first (the long memory is zero)
    blk = mq.layers[gdn[0]].block
    x = torch.randn(1, 24, model.config.hidden_size)
    st = mq.state
    pos = st.positions(1, 24, x.device)
    short, _ = blk.short_memory(blk.short_norm(x), None, pos, None)
    assert torch.allclose(mq.layers[gdn[0]].memory_residual(x), short, atol=1e-5)

    out = tmp_path / "s1"
    _run("mq_stage1.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--replace", "all", "--layout", "short_flat",
         "--long-key-feature", "plain", "--linear-short", "deltanet", "--init", "gdn", "--no-train-norms",
         "--steps", 3, "--eval-every", 100, "--out", out)
    ev = _events(out)
    init = [e for e in ev if e["event"] == "init"][0]
    assert init["long_zeroed"] == len(gdn) and "after_fit" in init["short_error"]
    assert json.loads((out / "delta" / "mq_config.json").read_text())["mq_config"]["linear_short"] == "deltanet"


def test_stage2_data_parallel_two_processes(tiny_dir, tmp_path):
    """torchrun with two processes on the CPU: each reads its own rows, the gradients are averaged,
    one process writes; the step counts the tokens of both."""
    import shutil
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--device", "cpu", *CONV, "--steps", 2, "--eval-every", 100, "--out", s1)
    out = tmp_path / "ddp"
    torchrun = shutil.which("torchrun") or "torchrun"
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29561",
                        str(ROOT / "scripts" / "mq_stage2.py"), "--model", str(tiny_dir / "model"), "--data",
                        str(tiny_dir / "docs.jsonl"), "--seq-len", "48", "--bsz", "2", "--eval-rows", "2", "--device", "cpu",
                        "--delta-in", str(s1 / "delta"), "--steps", "3", "--eval-every", "2", "--positions", "16",
                        "--lora-r", "2", "--log-every", "1", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    ev = _events(out)
    assert ev[-1]["event"] == "done"
    run = json.loads((out / "run.json").read_text())
    assert run["processes"] == 2 and run["tokens_per_step"] == 2 * 48 * 2
    assert json.loads((out / "result.json").read_text())["tokens"] == 3 * 2 * 48 * 2


def test_t1_gdn_short_memory_reproduces_the_original(tiny_dir, tmp_path):
    """T1: the GDN layers' short memory is a copy of the layer's own Gated DeltaNet. With their long
    memories at zero output, a model whose GDN layers are all converted gives the original logits;
    the delta round-trips; stage 1 runs with --linear-short gdn --init gdn."""
    from mmllm.gdn_inject import short_error, zero_long_outputs
    from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen
    from transformers import AutoModelForCausalLM
    load = lambda: AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
    ref = load()
    rows = torch.randint(10, 300, (2, 24))
    with torch.no_grad():
        want = ref(input_ids=rows).logits
    model = load()
    gdn = [i for i, t in enumerate(model.config.layer_types) if t == "linear_attention"]
    cfg = MQConfig(n_short_heads=2, n_long_heads=2, head_dim=16, window=8, skip=4, random_skip=0,
                   replace="layers:" + ",".join(map(str, gdn)), layout="short_flat", long_key_feature="plain",
                   linear_short="gdn")
    mq = convert_to_mosaic_qwen(model, cfg)
    assert all(type(mq.layers[i].block.short_memory).__name__ == "GDNShort" for i in gdn)
    assert zero_long_outputs(mq, gdn) == len(gdn)
    assert short_error(mq, model, rows, "cpu")["mean"] < 1e-8
    with torch.no_grad():
        got = model(input_ids=rows, use_cache=False).logits
    assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()
    # the copies are the student's own parameters, not the teacher's
    sm = mq.layers[gdn[0]].block.short_memory.gdn
    assert sm.in_proj_qkv.weight.data_ptr() != mq.state.orig[gdn[0]].linear_attn.in_proj_qkv.weight.data_ptr()
    assert any(p is sm.in_proj_qkv.weight for p in mq.memory_parameters())
    # save and load a delta
    with torch.no_grad():
        sm.in_proj_qkv.weight.add_(0.01)
    mq.save_delta(tmp_path / "d")
    m2 = convert_to_mosaic_qwen(load(), cfg)
    m2.load_delta(str(tmp_path / "d"))
    assert torch.equal(m2.layers[gdn[0]].block.short_memory.gdn.in_proj_qkv.weight, sm.in_proj_qkv.weight)

    out = tmp_path / "s1"
    _run("mq_stage1.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--replace", "all", "--layout", "short_flat",
         "--long-key-feature", "plain", "--linear-short", "gdn", "--init", "gdn", "--no-train-norms",
         "--steps", 3, "--eval-every", 100, "--out", out)
    init = [e for e in _events(out) if e["event"] == "init"][0]
    assert init["long_zeroed"] == 6 and init["short_error"]["mean"] < 1e-6
    assert json.loads((out / "delta" / "mq_config.json").read_text())["mq_config"]["linear_short"] == "gdn"
    # the long-memory ablation script runs on that delta: with the long memories already at zero, nothing changes
    es = tmp_path / "evalset.pt"
    _run("mq_evalset.py", "--model", tiny_dir / "model", "--kind", f"docs={tiny_dir / 'docs.jsonl'}",
         "--kind", f"topics={tiny_dir / 'topics_fresh.jsonl'}", "--trained", "docs", "--docs", 300, "--holdout", 20,
         "--rows", 2, "--seq-len", 48, "--out", es)
    r = json.loads(_run("mq_ablate_long.py", "--model", tiny_dir / "model", "--delta", out / "delta", "--evalset", es,
                        "--rows", 2, "--device", "cpu").strip().splitlines()[-1])
    assert set(r) >= {"as_trained", "long_zeroed", "delta_kl_trained"}
    # stage 2 with the copied GDNs frozen: they come out unchanged, the long memories move
    from safetensors.torch import load_file
    s2 = tmp_path / "s2"
    _run("mq_stage2.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--delta-in", out / "delta", "--freeze-gdn-short",
         "--steps", 3, "--eval-every", 100, "--out", s2)
    def sd(d):
        meta = json.loads((d / "mq_config.json").read_text())
        w = {}
        for s in meta["shards"]:
            w.update(load_file(str(d / s)))
        return w
    a, b = sd(out / "delta"), sd(s2 / "delta")
    gdn_keys = [k for k in a if ".short_memory.gdn." in k]
    long_keys = [k for k in a if ".long_memory." in k]
    assert gdn_keys and long_keys
    assert all(torch.equal(a[k], b[k]) for k in gdn_keys)
    assert any(not torch.equal(a[k], b[k]) for k in long_keys)


def test_r2_options_sinks_lora_scope_keep_best_ablation(tiny_dir, tmp_path):
    """R2: the short memory's sinks change what it reads; --lora-scope attention trains only the LoRA of
    the attention layers; --keep-best writes best_delta; the ablation reports GDN and attention layers apart."""
    from safetensors.torch import load_file
    from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen
    from transformers import AutoModelForCausalLM
    # sinks: the first token is read by a far query only when sinks are on
    model = AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
    rows = torch.randint(10, 300, (1, 40))
    outs = []
    for sinks in (0, 2):
        cfg = MQConfig(n_short_heads=2, n_long_heads=0, head_dim=16, window=8, skip=4, random_skip=0, replace="attention",
                       short_sinks=sinks)
        m = AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
        convert_to_mosaic_qwen(m, cfg)
        with torch.no_grad():
            outs.append(m(input_ids=rows, use_cache=False).logits)
    assert torch.allclose(outs[0][:, :8], outs[1][:, :8], atol=1e-5)     # inside the window nothing changes
    assert not torch.allclose(outs[0][:, 20:], outs[1][:, 20:], atol=1e-5)

    es = tmp_path / "evalset.pt"
    _run("mq_evalset.py", "--model", tiny_dir / "model", "--kind", f"docs={tiny_dir / 'docs.jsonl'}",
         "--kind", f"topics={tiny_dir / 'topics_fresh.jsonl'}", "--trained", "docs", "--docs", 300, "--holdout", 20,
         "--rows", 2, "--seq-len", 48, "--out", es)
    common = ["--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
              "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV]
    s1 = tmp_path / "s1"
    _run("mq_stage1.py", *common, "--replace", "all", "--layout", "short_flat", "--long-key-feature", "plain",
         "--linear-short", "gdn", "--init", "gdn", "--freeze-gdn-short", "--short-sinks", 2, "--unit", "block",
         "--lora-r", 4, "--steps", 3, "--eval-every", 100, "--out", s1)
    assert json.loads((s1 / "delta" / "mq_config.json").read_text())["mq_config"]["short_sinks"] == 2
    s2 = tmp_path / "s2"
    _run("mq_stage2.py", *common, "--delta-in", s1 / "delta", "--freeze-gdn-short", "--lora-scope", "attention",
         "--keep-best", "--lora-r", 4, "--evalset", es, "--evalset-rows", 2, "--steps", 4, "--eval-every", 2, "--out", s2)
    assert (s2 / "best_delta" / "mq_config.json").exists()

    def sd(d):
        meta = json.loads((d / "mq_config.json").read_text())
        w = {}
        for s in meta["shards"]:
            w.update(load_file(str(d / s)))
        return w
    a, b = sd(s1 / "delta"), sd(s2 / "delta")
    kinds = AutoModelForCausalLM.from_pretrained(tiny_dir / "model").config.layer_types
    lora = [k for k in b if "lora_" in k]
    gdn_lora = [k for k in lora if kinds[int(k.split("layers.")[1].split(".")[0])] == "linear_attention"]
    att_lora = [k for k in lora if kinds[int(k.split("layers.")[1].split(".")[0])] == "full_attention"]
    assert gdn_lora and att_lora
    assert all(k not in a or torch.equal(a[k], b[k]) for k in gdn_lora if "lora_B" in k)
    assert any(b[k].abs().sum() > 0 for k in att_lora if "lora_B" in k)

    r = json.loads(_run("mq_ablate_long.py", "--model", tiny_dir / "model", "--delta", s2 / "delta", "--evalset", es,
                        "--rows", 2, "--device", "cpu").strip().splitlines()[-1])
    assert {"long_zeroed", "long_zeroed_gdn", "long_zeroed_attn"} <= set(r)


def test_t1_gdn_shared_no_copy(tiny_dir, tmp_path):
    """--gdn-shared: the GDN layers' short memory runs the original module (no copy): same logits as the
    original with the long memories at zero, no GDN weights among the student's parameters or in the delta."""
    from mmllm.gdn_inject import zero_long_outputs
    from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen
    from transformers import AutoModelForCausalLM
    load = lambda: AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
    rows = torch.randint(10, 300, (2, 24))
    with torch.no_grad():
        want = load()(input_ids=rows).logits
    model = load()
    gdn = [i for i, t in enumerate(model.config.layer_types) if t == "linear_attention"]
    cfg = MQConfig(n_short_heads=2, n_long_heads=2, head_dim=16, window=8, skip=4, random_skip=0,
                   replace="layers:" + ",".join(map(str, gdn)), layout="short_flat", long_key_feature="plain",
                   linear_short="gdn", gdn_shared=True)
    mq = convert_to_mosaic_qwen(model, cfg)
    zero_long_outputs(mq, gdn)
    with torch.no_grad():
        got = model(input_ids=rows, use_cache=False).logits
    assert torch.allclose(got, want, atol=1e-4)
    sm = mq.layers[gdn[0]].block.short_memory
    assert sm.module is mq.state.orig[gdn[0]].linear_attn and not list(sm.parameters())
    mq.save_delta(tmp_path / "d")
    from safetensors.torch import load_file
    meta = json.loads((tmp_path / "d" / "mq_config.json").read_text())
    keys = [k for s in meta["shards"] for k in load_file(str(tmp_path / "d" / s))]
    assert not [k for k in keys if "linear_attn" in k or ".gdn." in k]
    m2 = convert_to_mosaic_qwen(load(), cfg)
    m2.load_delta(str(tmp_path / "d"))


def test_t1_gdn_horizon_caps_the_decay(tiny_dir, tmp_path):
    """gdn_horizon: the GDN short memory runs with g capped at ln(0.01)/H (checked against the original model with
    its kernel patched by hand); a horizon far beyond the row changes nothing; the setting survives the delta."""
    import math, sys
    from mmllm.gdn_inject import zero_long_outputs
    from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen
    from transformers import AutoModelForCausalLM
    load = lambda: AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
    rows = torch.randint(10, 300, (2, 24))
    base = load()
    gdn = [i for i, t in enumerate(base.config.layer_types) if t == "linear_attention"]
    mod = sys.modules[type(base.model.layers[gdn[0]].linear_attn).__module__]
    H = 3
    orig = mod.torch_chunk_gated_delta_rule
    calls = []
    def capped(*a, **kw):
        calls.append(1)
        kw["g"] = kw["g"].clamp(max=math.log(0.01) / H)
        return orig(*a, **kw)
    with torch.no_grad():
        plain = base(input_ids=rows).logits
        mod.torch_chunk_gated_delta_rule = capped
        try:
            want = base(input_ids=rows).logits
        finally:
            mod.torch_chunk_gated_delta_rule = orig
    assert calls and not torch.allclose(want, plain, atol=1e-3)

    def student(h, shared):
        cfg = MQConfig(n_short_heads=2, n_long_heads=2, head_dim=16, window=8, skip=4, random_skip=0,
                       replace="layers:" + ",".join(map(str, gdn)), layout="short_flat", long_key_feature="plain",
                       linear_short="gdn", gdn_shared=shared, gdn_horizon=h)
        m = load()
        mq = convert_to_mosaic_qwen(m, cfg)
        zero_long_outputs(mq, gdn)
        return m, mq
    for shared in (False, True):
        m, mq = student(H, shared)
        with torch.no_grad():
            got = m(input_ids=rows, use_cache=False).logits
        assert torch.allclose(got, want, atol=1e-4), shared
        assert mod.torch_chunk_gated_delta_rule is orig        # put back after each call
    m, mq = student(10**9, False)
    with torch.no_grad():
        assert torch.allclose(m(input_ids=rows, use_cache=False).logits, plain, atol=1e-4)
    m, mq = student(H, False)
    mq.save_delta(tmp_path / "d")
    meta = json.loads((tmp_path / "d" / "mq_config.json").read_text())
    assert json.dumps(meta).count('"gdn_horizon": 3') == 1


def test_t1_gdn_horizon_through_the_scripts(tiny_dir, tmp_path):
    """--gdn-horizon reaches the delta from stage 1 and is kept by stage 2 (which rebuilds from the delta)."""
    out, s2 = tmp_path / "s1", tmp_path / "s2"
    _run("mq_stage1.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--replace", "all", "--layout", "short_flat",
         "--long-key-feature", "plain", "--linear-short", "gdn", "--init", "gdn", "--no-train-norms", "--gdn-horizon", 5,
         "--freeze-gdn-short", "--unit", "block", "--steps", 3, "--eval-every", 100, "--out", out)
    assert json.loads((out / "delta" / "mq_config.json").read_text())["mq_config"]["gdn_horizon"] == 5
    _run("mq_stage2.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--delta-in", out / "delta", "--freeze-gdn-short",
         "--steps", 2, "--eval-every", 100, "--out", s2)
    assert json.loads((s2 / "delta" / "mq_config.json").read_text())["mq_config"]["gdn_horizon"] == 5
    s3 = tmp_path / "s3"                    # a long-row stage from the stage-2 delta (vast_s3.sh)
    _run("mq_stage2.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 96, "--bsz", 1,
         "--positions", 64, "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--delta-in", s2 / "delta",
         "--freeze-gdn-short", "--lr-schedule", "cosine", "--steps", 2, "--eval-every", 100, "--out", s3)
    assert json.loads((s3 / "delta" / "mq_config.json").read_text())["mq_config"]["gdn_horizon"] == 5


def test_long_focus_parts_and_stage2_options(tiny_dir, tmp_path):
    """RecallInserter keeps the row length and points at the answers; pick_positions puts the answers and the
    long-dependency positions first; stage 2 runs with --recall-facts and --long-focus."""
    from transformers import AutoTokenizer
    from mmllm.mq_longfocus import RecallInserter, pick_positions
    tok = AutoTokenizer.from_pretrained(tiny_dir / "model")
    row = list(range(10, 10 + 600))
    ins = RecallInserter(tok, n_facts=3, seed=1)
    new, focus = ins.apply(row)
    assert len(new) == len(row) and focus and all(0 <= p < len(row) - 1 for p in focus)
    assert min(focus) > 0.5 * len(row)
    sc = torch.zeros(599); sc[[100, 200, 300]] = torch.tensor([2.0, 0.1, 1.0])
    pos, nr, nl = pick_positions(600, 20, torch.Generator().manual_seed(0), focus[:2], sc, n_long=5, min_score=0.5)
    assert pos[:2].tolist() == focus[:2] and pos[2:4].tolist() == [100, 300] and nr == 2 and nl == 2
    assert len(set(pos.tolist())) == 20
    out, s2 = tmp_path / "s1", tmp_path / "s2"
    _run("mq_stage1.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--replace", "all", "--layout", "short_flat",
         "--long-key-feature", "plain", "--linear-short", "gdn", "--init", "gdn", "--no-train-norms", "--gdn-horizon", 5,
         "--freeze-gdn-short", "--unit", "block", "--steps", 2, "--eval-every", 100, "--out", out)
    _run("mq_stage2.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 320, "--bsz", 2,
         "--positions", 32, "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--delta-in", out / "delta",
         "--freeze-gdn-short", "--recall-facts", 1, "--long-focus", 8, "--long-window", 32, "--long-min", 0.0,
         "--steps", 2, "--eval-every", 100, "--out", s2)
    steps = [json.loads(l) for l in (s2 / "progress.jsonl").read_text().splitlines() if '"event": "step"' in l]
    assert steps and steps[-1]["focus_recall"] > 0 and steps[-1]["focus_long"] > 0


def test_t2_attention_short_memory_reproduces_the_original(tiny_dir, tmp_path):
    """attn_short=orig (T2): with every layer converted (GDN copied, attention copied), the long memories at zero
    and the window covering the row, the model reproduces the original logits; a short window changes them;
    the setting survives the delta; stage 1 (block, frozen short memories) and stage 2 run."""
    from mmllm.gdn_inject import zero_long_outputs
    from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen
    from transformers import AutoModelForCausalLM
    load = lambda: AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
    rows = torch.randint(10, 300, (2, 24))
    with torch.no_grad():
        want = load()(input_ids=rows).logits

    def student(window, shared=False):
        cfg = MQConfig(n_short_heads=2, n_long_heads=2, head_dim=16, window=window, skip=4, random_skip=0,
                       replace="all", layout="short_flat", long_key_feature="plain",
                       linear_short="gdn", attn_short="orig", gdn_shared=shared)
        m = load()
        mq = convert_to_mosaic_qwen(m, cfg)
        zero_long_outputs(mq)
        return m, mq
    for shared in (False, True):
        m, mq = student(0, shared)
        with torch.no_grad():
            assert torch.allclose(m(input_ids=rows, use_cache=False).logits, want, atol=1e-4), shared
    m, mq = student(64)
    with torch.no_grad():
        assert torch.allclose(m(input_ids=rows, use_cache=False).logits, want, atol=1e-4)     # window > row
    m, mq = student(4)
    with torch.no_grad():
        assert not torch.allclose(m(input_ids=rows, use_cache=False).logits, want, atol=1e-3)
    mq.save_delta(tmp_path / "d")
    assert json.loads((tmp_path / "d" / "mq_config.json").read_text())["mq_config"]["attn_short"] == "orig"
    out, s2 = tmp_path / "s1", tmp_path / "s2"
    _run("mq_stage1.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--replace", "all", "--layout", "short_flat",
         "--long-key-feature", "plain", "--linear-short", "gdn", "--attn-short", "orig", "--window", 16,
         "--init", "gdn", "--no-train-norms", "--freeze-gdn-short", "--unit", "block", "--steps", 2,
         "--eval-every", 100, "--out", out)
    init = [json.loads(l) for l in (out / "progress.jsonl").read_text().splitlines() if '"event": "init"' in l]
    assert init and init[0]["long_zeroed"] > 0
    _run("mq_stage2.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--delta-in", out / "delta", "--freeze-gdn-short",
         "--steps", 2, "--eval-every", 100, "--out", s2)
    assert json.loads((s2 / "delta" / "mq_config.json").read_text())["mq_config"]["attn_short"] == "orig"


def test_lm_data_rows_and_focus_answers(tiny_dir, tmp_path):
    """corpus/lm (docs/plan-lm-data-2026-12-02.md): the generator's JSON is parsed and checked against the passage;
    chat rows are never cut with --focus-answers, the focus positions predict exactly the assistant tokens, and
    stage 2 takes the KL there."""
    sys.path.insert(0, str(ROOT / "corpus" / "lm"))
    import build
    from transformers import AutoTokenizer
    from mmllm.mq_data import RowPacker, load_source
    assert build.parse_qa('```json\n{"question": "Who reads?", "answer": "the model"}\n```') == ("Who reads?", "the model")
    assert build.parse_qa("no json") is None
    assert build.norm("「赤い 苺」。") == build.norm("赤い苺") and build.norm("The Model.") == "themodel"
    rng = random.Random(0)
    d = {"lang": "en", "title": "t", "text": "x " * 50}
    qas = [{"q": f"q{i}", "a": f"a{i}", "tok_start": i} for i in range(4)]
    for _ in range(4):
        r = build.build_qa_row(d, list(qas), rng)
        assert r["messages"][-1]["role"] == "assistant" and len(r["qa"]) == 4
    tok = AutoTokenizer.from_pretrained(tiny_dir / "model")
    words = "memory mosaic key value the a of reads writes token layer model".split()
    chats = tmp_path / "chats.jsonl"
    with chats.open("w") as f:
        for i in range(40):
            doc = " ".join(rng.choice(words) for _ in range(rng.randrange(60, 120)))
            msgs = [{"role": "user", "content": doc + " question"}, {"role": "assistant", "content": "kernel norm gate"}]
            f.write(json.dumps({"messages": msgs}) + "\n")
    srcs = [load_source(f"{chats}:messages@2"), load_source(str(tiny_dir / "docs.jsonl"))]
    pk = RowPacker(tok, srcs, 200, seed=0, holdout=2, whole_chats=True)
    ans = set(tok("kernel norm gate", add_special_tokens=False).input_ids)
    x = pk.batch(4)
    assert sum(len(f) for f in pk.last_focus) > 0
    for b, f in enumerate(pk.last_focus):
        row = x[b].tolist()
        assert all(row[p + 1] in ans for p in f)
        assert len(f) % 3 == 0              # answers are never cut at the row's end
    # without --focus-answers the rows are cut as before and no focus is kept
    pk0 = RowPacker(tok, srcs, 200, seed=0, holdout=2)
    pk0.batch(2)
    assert pk0.last_focus == [[], []]
    out, s2 = tmp_path / "s1", tmp_path / "s2"
    _run("mq_stage1.py", "--model", tiny_dir / "model", "--data", tiny_dir / "docs.jsonl", "--seq-len", 48, "--bsz", 2,
         "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV, "--replace", "all", "--layout", "short_flat",
         "--long-key-feature", "plain", "--linear-short", "gdn", "--init", "gdn", "--no-train-norms",
         "--freeze-gdn-short", "--unit", "block", "--lora-r", 0, "--steps", 2, "--eval-every", 100, "--out", out)
    _run("mq_stage2.py", "--model", tiny_dir / "model", "--data", f"{chats}:messages@2", "--data", tiny_dir / "docs.jsonl",
         "--seq-len", 200, "--bsz", 2, "--positions", 16, "--eval-rows", 2, "--log-every", 1, "--device", "cpu", *CONV,
         "--delta-in", out / "delta", "--freeze-gdn-short", "--focus-answers", 8, "--train", "mem", "--steps", 2,
         "--eval-every", 100, "--out", s2)
    from safetensors import safe_open
    with safe_open(str(next((s2 / "delta").glob("*.safetensors"))), "pt") as f:
        assert not [k for k in f.keys() if "lora" in k]          # long memories only: no LoRA anywhere
    steps = [json.loads(l) for l in (s2 / "progress.jsonl").read_text().splitlines() if '"event": "step"' in l]
    assert steps and steps[-1]["focus_recall"] > 0


def test_t2_attention_blocks_match_the_full_mask(tiny_dir):
    """Rows longer than AttnShort.CHUNK_FROM are attended in query blocks; the result (and its gradient) equals the
    T x T masked attention."""
    from mmllm.mosaic_qwen import AttnShort, MQConfig, convert_to_mosaic_qwen
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(tiny_dir / "model", dtype=torch.float32).eval()
    cfg = MQConfig(n_short_heads=2, n_long_heads=2, head_dim=16, window=7, skip=4, random_skip=0, replace="all",
                   layout="short_flat", long_key_feature="plain", linear_short="gdn", attn_short="orig")
    convert_to_mosaic_qwen(m, cfg)
    sm = next(x for x in m.modules() if isinstance(x, AttnShort))
    x = torch.randn(2, 70, m.config.hidden_size, requires_grad=True)
    full, _ = sm(x, None, None)
    g_full = torch.autograd.grad(full.square().sum(), x)[0]
    old = (AttnShort.CHUNK_FROM, AttnShort.BLOCK)
    AttnShort.CHUNK_FROM, AttnShort.BLOCK = 16, 10
    try:
        blk, _ = sm(x, None, None)
        g_blk = torch.autograd.grad(blk.square().sum(), x)[0]
    finally:
        AttnShort.CHUNK_FROM, AttnShort.BLOCK = old
    assert torch.allclose(full, blk, atol=1e-5) and torch.allclose(g_full, g_blk, atol=1e-4)


def test_tiled_block_mask_matches_the_dense_one():
    """MQ_DENSE_MASK_LIMIT: the tiled block mask (long rows at evaluation) is the same as the dense build."""
    from mmllm import official
    T = 1024
    tokens = torch.empty(1, T, dtype=torch.long)
    lens = torch.tensor([T])
    old = official._mask._DENSE_MASK_LIMIT
    try:
        for kind, kw in (("long", {"skip": 64}), ("short", {"window": 256})):
            official._mask._DENSE_MASK_LIMIT = 1 << 20
            dense = official.memory_mask(kind, False, tokens, lens, "causal", **kw)
            official._mask._DENSE_MASK_LIMIT = 256
            tiled = official.memory_mask(kind, False, tokens, lens, "causal", **kw)
            bm = lambda m: getattr(m, "block_mask", m)
            q = torch.arange(T).view(-1, 1); k = torch.arange(T).view(1, -1)
            assert torch.equal(bm(dense).mask_mod(0, 0, q, k), bm(tiled).mask_mod(0, 0, q, k))
            def active(m):            # per query block, the key blocks it reads (partial or full)
                out = []
                for qb in range(m.kv_num_blocks.shape[-1]):
                    s = set(m.kv_indices[0, 0, qb, : m.kv_num_blocks[0, 0, qb]].tolist())
                    if m.full_kv_num_blocks is not None:
                        s |= set(m.full_kv_indices[0, 0, qb, : m.full_kv_num_blocks[0, 0, qb]].tolist())
                    out.append(s)
                return out
            assert active(bm(dense)) == active(bm(tiled)), kind
    finally:
        official._mask._DENSE_MASK_LIMIT = old
