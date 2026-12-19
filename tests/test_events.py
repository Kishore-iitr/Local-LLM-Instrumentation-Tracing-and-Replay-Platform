import pytest

from llmbench.events import EventError, parse_line, parse_stream, summarize

STREAM = [
    "llama_model_loader: loaded meta data with 26 key-value pairs",
    '{"type":"latency","layer_id":0,"layer_type":"Attn","latency_ms":0.250,"tensor":"attn_norm-0"}',
    '{"type":"latency","layer_id":0,"layer_type":"MLP","latency_ms":0.500,"tensor":"ffn_out-0"}',
    '{"type":"latency","layer_id":0,"layer_type":"Attn","latency_ms":0.125,"tensor":"kq-0"}',
    '{"type":"stats","layer_id":0,"tensor":"kq-0","mean":0.1,"min":-1,"max":2,"std_dev":0.3,'
    '"variance":0.09,"sparsity":0}',
    '{"type":"anomaly","layer_id":3,"severity":"CRITICAL","issue":"NaN detected","tensor":"x"}',
    '{"type":"generation","text":"line one\\nline two"}',
    '{"type":"summary","trace":"timing","n_prompt":12,"n_gen":8,"n_decode_calls":7,'
    '"prefill_ms":40.5,"decode_ms":300.25,"total_ms":340.75}',
    '{"type":"latency","layer_id":1',  # truncated line
]


def test_non_json_lines_are_skipped():
    assert parse_line("[+] Running prompt inference...") is None
    assert parse_line("") is None


def test_parse_stream_keeps_valid_events_only():
    evs = parse_stream(STREAM)
    assert [e["type"] for e in evs] == ["latency", "latency", "latency", "stats", "anomaly",
                                        "generation", "summary"]


def test_escaped_newline_in_generation_round_trips():
    ev = parse_line(STREAM[6])
    assert ev["text"] == "line one\nline two"


def test_summarize_aggregates_latency_per_layer_and_type():
    s = summarize(parse_stream(STREAM))
    assert s["latency_by_layer"] == {"0:Attn": 0.375, "0:MLP": 0.5}
    assert s["latency_total_ms"] == 0.875
    assert s["counts"]["latency"] == 3
    assert len(s["anomalies"]) == 1
    assert s["summary"]["n_gen"] == 8
    assert s["generation"].startswith("line one")


def test_strict_mode_rejects_bad_events():
    with pytest.raises(EventError):
        parse_line('{"type":"latency","layer_id":0}', strict=True)
    with pytest.raises(EventError):
        parse_line('{"type":"bogus"}', strict=True)
    with pytest.raises(EventError):
        parse_line('{"type":"latency",', strict=True)
