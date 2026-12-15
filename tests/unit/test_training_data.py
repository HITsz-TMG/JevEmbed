import json
from dataclasses import replace

import pytest

from jevembed import JevEmbed, ModelConfig, ValidationError
from jevembed.training.data import check_disjoint, load_examples
from jevembed.training.run import TrainingConfig


def record(kind="choice", answer=None):
    criteria = {"a": "alpha", "b": "beta"} if kind == "choice" else ["low", "high"]
    return {"id": "one", "request": {"state": "state", "questions": {"q": {
        "type": kind, "instructions": "instruction", "criteria": criteria}}},
        "answers": {"q": answer or {"choice": "a"}}}


def read(tmp_path, records):
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return load_examples(p, ModelConfig(model_id="test"))


def test_compilation_matches_inference(tmp_path, client):
    row = record()
    example = read(tmp_path, [row])[0]
    trace = client.explain(row["request"])
    assert example.texts == [i["rendered"] for i in trace["tasks"][0]["inputs"]]
    assert example.target == [1, 0]
    assert "choice" not in example.texts


def test_text_training_rejects_image_records_before_deduplication(tmp_path):
    first = record(answer={"choice": "a"})
    first["request"]["images"] = ["data:image/png;base64,aGVsbG8="]
    second = json.loads(json.dumps(first))
    second["id"] = "two"
    second["request"]["images"] = ["data:image/png;base64,d29ybGQ="]
    second["answers"]["q"] = {"choice": "b"}
    with pytest.raises(ValidationError, match="Text-only training does not accept image"):
        read(tmp_path, [first, second])


def test_optional_metadata_is_accepted_but_never_used_for_training(tmp_path):
    row = record(answer={"choice": "a"})
    baseline = read(tmp_path, [row])[0]
    row["metadata"] = {"predictions": [{"model": "other-model", "prediction": {
        "type": "choice", "choice": "b", "probabilities": {"a": 0.123456789, "b": 0.876543211}}}],
        "note": "metadata sentinel"}
    annotated = read(tmp_path, [row])[0]
    assert annotated.training_row() == baseline.training_row()
    assert annotated.fingerprint == baseline.fingerprint
    assert annotated.target == [1.0, 0.0]
    assert all("metadata sentinel" not in text for text in annotated.texts)

    row["metadata"] = []
    with pytest.raises(ValidationError, match="metadata must be a JSON object"):
        read(tmp_path, [row])
    row.pop("metadata")
    row["unexpected"] = True
    with pytest.raises(ValidationError, match="Record fields"):
        read(tmp_path, [row])


@pytest.mark.parametrize("answer", [{"choice": "missing"}, {"choice": True}, {"choice": "a", "confidence": 1},
                                    {"probabilities": {"a": 0.5}}, {"probabilities": {"a": 1, "b": 1}},
                                    {"probabilities": {"a": float("nan"), "b": 0}}])
def test_invalid_choice_targets(tmp_path, answer):
    with pytest.raises(ValidationError):
        read(tmp_path, [record(answer=answer)])


@pytest.mark.parametrize("answer,mode,target", [({"level": 1},0,[0,1]), ({"score": 0.7},1,[0.7]),
                                              ({"probabilities": {"0": .2,"1": .8}},0,[.2,.8])])
def test_score_supervision(tmp_path, answer, mode, target):
    e = read(tmp_path, [record("score",answer)])[0]
    assert (e.target_mode,e.target) == (mode,target)


@pytest.mark.parametrize("answer", [{"level": True}, {"level": 1.1}, {"score": 2}, {"score": -1}])
def test_invalid_score(tmp_path, answer):
    with pytest.raises(ValidationError):
        read(tmp_path, [record("score",answer)])


def test_noul_and_split_leakage(tmp_path):
    row = record()
    row["request"]["questions"]["q"] = {"type":"noul", "instructions":"meaning"}
    row["answers"]["q"] = {"noul": False}
    e = read(tmp_path,[row])[0]
    assert e.target == [0] and e.plan.path == "noul_without_criteria"
    assert all(t.startswith("Instruct: Retrieve semantically similar text.") for t in e.texts)
    with pytest.raises(ValidationError,match="state/question"):
        check_disjoint([e],[replace(e,record_id="different")])
    with pytest.raises(ValidationError,match="groups"):
        check_disjoint([replace(e,group="g")],[replace(e,record_id="other",fingerprint="other",group="g")])


def test_noul_with_criteria_training_matches_inference(tmp_path):
    row = record()
    row["request"]["questions"]["q"] = {"type": "noul", "instructions": "meaning",
                                         "criteria": {"true": "yes", "false": "no"}}
    row["answers"]["q"] = {"noul": True}
    path = tmp_path / "noul.jsonl"
    path.write_text(json.dumps(row))
    config = ModelConfig(model_id="test")
    example = load_examples(path, config)[0]
    trace = JevEmbed(config=config, backend=object()).explain(row["request"])
    assert example.plan.path == "noul_with_criteria"
    assert example.target == [1]
    assert example.texts == [item["rendered"] for item in trace["tasks"][0]["inputs"]]
    assert len(example.texts) == 3


def test_duplicates_and_missing_answers(tmp_path):
    with pytest.raises(ValidationError):
        read(tmp_path,[record(),record()])
    row=record();row["answers"]={}
    with pytest.raises(ValidationError):
        read(tmp_path,[row])


def test_repeated_inputs_keep_the_official_training_weight(tmp_path):
    a, b = record(), record()
    b['id'] = 'two'
    assert len(read(tmp_path,[a,b])) == 2
    b['answers']['q'] = {'choice':'b'}
    with pytest.raises(ValidationError,match='Conflicting'):
        read(tmp_path,[a,b])


@pytest.mark.parametrize("answer", [{"choice": "a"}, {"probabilities": {"a": 0.8, "b": 0.2}}])
def test_reordered_choice_candidates_compare_labels_but_preserve_training_order(tmp_path, answer):
    first, reordered = record(answer=answer), record(answer=answer)
    reordered["id"] = "two"
    reordered["request"]["questions"]["q"]["criteria"] = {"b": "beta", "a": "alpha"}

    examples = read(tmp_path, [first, reordered])
    assert examples[0].fingerprint == examples[1].fingerprint
    assert examples[0].plan.labels == ["a", "b"]
    assert examples[1].plan.labels == ["b", "a"]
    assert examples[0].target == list(reversed(examples[1].target))
    assert examples[0].training_row()["target"] == examples[0].target
    assert examples[1].training_row()["target"] == examples[1].target

    reordered["answers"]["q"] = {"choice": "b"}
    with pytest.raises(ValidationError, match="Conflicting"):
        read(tmp_path, [first, reordered])


def test_reordered_choice_soft_targets_use_order_independent_normalization(tmp_path):
    first = record(answer={"probabilities": {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}})
    first["request"]["questions"]["q"]["criteria"] = {
        "a": "alpha", "b": "beta", "c": "gamma", "d": "delta"}
    reordered = json.loads(json.dumps(first))
    reordered["id"] = "two"
    reordered["request"]["questions"]["q"]["criteria"] = {
        "d": "delta", "c": "gamma", "b": "beta", "a": "alpha"}
    examples = read(tmp_path, [first, reordered])
    assert examples[0].target == [0.1, 0.2, 0.3, 0.4]
    assert examples[1].target == [0.4, 0.3, 0.2, 0.1]


@pytest.mark.parametrize("options", [{"batch_size":0}, {"lora_rank":True}, {"learning_rate":float("nan")},
                                   {"max_steps":0}, {"target_modules":[]}, {"overflow_policy":"silent"}])
def test_training_configuration_validation(options):
    with pytest.raises(ValidationError):
        TrainingConfig(**options)
