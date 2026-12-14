import numpy as np
from clause_trap.evaluator import evaluate, tune_thresholds
from clause_trap.model import fuse_probabilities


def test_thresholds_and_metrics():
    labels = np.array([[1,0],[0,1],[0,0]])
    probs = np.array([[.49,.1],[.1,.8],[.1,.2]])
    thresholds = tune_thresholds(labels, probs)
    result = evaluate(labels, probs, thresholds)
    assert result["binary"]["f1"] == 1
    assert result["macro_f1"] == 1


def test_fusion():
    assert np.allclose(fuse_probabilities([[1,0]], [[0,1]], .35), [[.35,.65]])


def test_peft_adapter_save_reload_without_network(tmp_path):
    import pytest
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import torch
    from transformers import DistilBertConfig, DistilBertForSequenceClassification
    from peft import LoraConfig, TaskType, get_peft_model, PeftModel
    cfg = DistilBertConfig(vocab_size=32, n_layers=1, n_heads=2, dim=16, hidden_dim=32,
                          num_labels=8, problem_type="multi_label_classification")
    base = DistilBertForSequenceClassification(cfg)
    base.save_pretrained(tmp_path / "base")
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_lin", "v_lin"],
                    task_type=TaskType.SEQ_CLS, modules_to_save=["pre_classifier", "classifier"]))
    from clause_trap.trainer import WeightedTrainer, hard_example_weights
    from transformers import TrainingArguments
    trainer = WeightedTrainer(model=model, args=TrainingArguments(output_dir=str(tmp_path/"work"),
        use_cpu=True, report_to="none", remove_unused_columns=False), pos_weight=np.ones(8))
    data = {"input_ids": torch.tensor([[1,2,3]]), "attention_mask": torch.ones(1,3,dtype=torch.long),
            "labels": torch.zeros(1,8), "sample_weight": torch.tensor([2.5])}
    loss = trainer.compute_loss(model, data)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for n,p in model.named_parameters() if "lora_" in n)
    assert np.array_equal(hard_example_weights(np.array([[.9],[.1]]),np.array([[0],[0]])), [2.5,1])
    model.eval()
    model.save_pretrained(tmp_path/"adapter")
    restored = PeftModel.from_pretrained(DistilBertForSequenceClassification.from_pretrained(tmp_path/"base"), tmp_path/"adapter").eval()
    with torch.no_grad():
        inputs = {k:v for k,v in data.items() if k in ("input_ids","attention_mask")}
        assert torch.allclose(model(**inputs).logits, restored(**inputs).logits, atol=1e-6)
