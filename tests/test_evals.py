import json

from rag_service.evals import evaluate, main


def test_offline_eval_harness_passes_ci_threshold() -> None:
    report = evaluate(min_score=0.85, top_k=3, use_live_llm=False)

    assert report.total_cases == 24
    assert report.answerable_cases == 14
    assert report.unanswerable_cases == 5
    assert report.prompt_injection_cases == 5

    assert report.retrieval_recall_at_3 >= 0.85
    assert report.mrr >= 0.85
    assert report.citation_validity_rate >= 0.90
    assert report.abstention_accuracy == 1.0
    assert report.prompt_injection_block_rate == 1.0
    assert report.overall_score >= 0.85
    assert report.passed is True
    assert report.failures == []


def test_eval_cli_gate_exit_codes(capsys) -> None:
    exit_pass = main(["--min-score", "0.85", "--json"])
    captured = capsys.readouterr()
    assert exit_pass == 0
    payload = json.loads(captured.out)
    assert payload["passed"] is True
    assert payload["overall_score"] >= 0.85

    exit_fail = main(["--min-score", "1.01"])
    assert exit_fail == 1
