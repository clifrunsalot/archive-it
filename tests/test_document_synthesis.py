import io
import json
import logging
import os
import re
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

import document_synthesis as synthesis
from app_logging import LOGGER
from document_answers import SynthesisValidationError, parse_findings
from document_library import DocumentLibrary, DocumentQueryError


@pytest.fixture
def sync_ollama_transport(monkeypatch):
    # These tests inspect the synchronous SDK payload; deadline cancellation has separate tests.
    monkeypatch.setattr(
        "document_answers.invoke_with_deadline",
        lambda model, prompt, seconds: model.invoke(prompt),
    )


@pytest.fixture
def documents(tmp_path):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    ids = []
    for index in range(2):
        path = tmp_path / f"lease-{index}.txt"
        path.write_text(f"Monthly rent ${1200 + index * 100}. Pets require written consent.")
        ids.append(library.ingest(path))
    return library, ids


def responding(prompt):
    records = json.loads(prompt.to_messages()[-1].content.split("(JSON):\n", 1)[1])
    labels = sorted({
        label for record in records
        for label in ([record["label"]] if "label" in record else
                      [label for finding in record["findings"] for label in finding["citations"]])
    })
    return findings_message("Terms and uncertainties", labels)


def findings_message(text, labels):
    return AIMessage(content=json.dumps({
        "status": "findings", "findings": [{"text": text, "citations": labels}],
    }))


def inventory_message(records, names=None):
    if names is None:
        pairs = [(record, record["text"][:60]) for record in records]
    else:
        pairs = [(records[0], name) for name in names]
    return AIMessage(content=json.dumps({
        "status": "findings", "findings": [{
            "text": name, "conditions": "", "assessment": "established", "uncertainty": "",
            "evidence": [{"label": record["label"], "quote": record["text"][:100]}],
        } for record, name in pairs],
    }))


def test_comparison_reads_selected_extractions_without_index(documents):
    library, ids = documents
    model = Mock(side_effect=responding)
    result = synthesis.synthesize(library, RunnableLambda(model), "compare", "Compare terms", ids)
    assert model.call_count == 3
    assert {r["document_id"] for r in result.evidence} == set(ids)
    assert result.coverage["all_extracted_text_processed"]
    assert not result.coverage["exhaustive"]
    assert not result.coverage["original_completeness_verified"]
    assert len(result.coverage["documents"]) == 2
    assert all(len(call.args[0].to_string().encode()) <= synthesis.MAX_PROMPT_BYTES
               for call in model.call_args_list)


def test_timeline_renders_separate_numbered_phases_in_supported_time_order(documents):
    library, ids = documents
    path = Path(library.snapshots(ids[:1])[0].source_path)
    path.write_text(
        "Pre-operative checklist: One day before surgery, wash with Hibiclens. "
        "Three weeks before surgery, schedule pre-admission testing. "
        "Post-operative care: Three days after surgery, shower. "
        "Immediately after surgery, walk with assistance."
    )
    library.ingest(path)
    calls = []

    def extract(prompt):
        calls.append(prompt)
        source = json.loads(
            prompt.to_messages()[-1].content.split("Source passages (JSON):\n", 1)[1]
        )[0]
        options = source["quote_options"]

        candidates = [
            ("wash with Hibiclens", "Wash with Hibiclens", "One day before surgery"),
            ("schedule pre-admission testing", "Schedule pre-admission testing",
             "Three weeks before surgery"),
            ("shower", "Shower", "Three days after surgery"),
            ("walk with assistance", "Walk with assistance", "Immediately after surgery"),
        ]
        findings = [{
            "timing": timing, "activity": activity,
            "quote_id": next(option["quote_id"] for option in options if phrase in option["text"]),
        } for phrase, activity, timing in candidates
            if any(phrase in option["text"] for option in options)]
        return AIMessage(content=json.dumps({
            "status": "findings" if findings else "no_relevant_evidence",
            "findings": findings,
        }))

    result = synthesis.synthesize(
        library, RunnableLambda(extract), "timeline",
        "List pre- and post-operation activities in sequence", ids[:1],
    )

    pre = result.answer.split("Post-operation", 1)[0]
    post = "Post-operation" + result.answer.split("Post-operation", 1)[1]
    assert pre.index("Schedule pre-admission testing") < pre.index("Wash with Hibiclens")
    assert "1. Schedule pre-admission testing" in pre
    assert "2. Wash with Hibiclens" in pre
    assert post.index("1. Walk with assistance") < post.index("2. Shower")
    assert "[1]" in result.answer
    assert result.coverage["activity_count"] == 4
    assert result.coverage["activity_ordering"].startswith("stated relative timing")
    assert calls


def test_timeline_temperature_is_bound_to_model_and_separates_checkpoints(documents, monkeypatch):
    library, ids = documents
    path = Path(library.snapshots(ids[:1])[0].source_path)
    path.write_text("Pre-operative checklist: Three weeks before surgery, schedule testing.")
    identifier = library.ingest(path)
    model = ChatOllama(model="qwen3.5:4b", temperature=0.7)
    seen = []

    def generate(run, bound_model, prompt, allowed, max_chars, **kwargs):
        seen.append((bound_model.bound.temperature, run.profile))
        return '{"status":"no_relevant_evidence","findings":[]}'

    monkeypatch.setattr(synthesis.SynthesisRun, "generate", generate)
    synthesis.synthesize(
        library, model, "timeline", "List activities before and after surgery",
        [identifier], temperature=0,
    )

    assert seen[0][0] == 0
    profile = json.loads(seen[0][1])
    model_profile = json.loads(profile["model"])
    assert model_profile["temperature"] == 0


def test_timeline_binds_a_phase_and_quote_constrained_schema(
    documents, monkeypatch, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, _ = documents
    client = get_llm("qwen3.5:4b")
    text = "Pre-operative checklist: Three weeks before surgery, schedule pre-admission testing."
    source = {
        "label": 4, "document_id": "doc", "version_id": 1, "segment": 1,
        "location": {"page": 1, "char_start": 0, "char_end": len(text)},
        "source_path": "source.pdf", "text": text,
        "activity_quote_options": [{"quote_id": 1, "text": text}],
        "activity_phase_context": {
            "phase": "pre_operation", "label": 4, "quote": "Pre-operative checklist",
        },
        "activity_timing_context": {
            "label": 4, "quote": text, "timing": "Three weeks before surgery",
            "phase": "pre_operation",
        },
    }
    sources = {4: source}
    schema = synthesis.activity_schema(sources)
    response = {
        "status": "findings",
        "findings": [{
            "timing": "Three weeks before surgery",
            "activity": "Schedule pre-admission testing", "quote_id": 1,
        }],
    }
    chat = Mock(return_value=iter([{
        "model": client.model,
        "message": {"role": "assistant", "content": json.dumps(response)},
        "done": True, "done_reason": "stop",
    }]))
    monkeypatch.setattr(client._client, "chat", chat)
    run = synthesis.SynthesisRun(library, None, 60, 2)

    result = run.generate(
        client.bind(reasoning=False, format=synthesis.OUTPUT_SCHEMA),
        synthesis.activity_prompt("List activities", "input", [source]),
        {4}, synthesis.MAX_ENUMERATION_NOTE_CHARS, stage="timeline", batch=1,
        stats={"requests": 0}, schema=schema, max_findings=synthesis.ACTIVITY_MAX_FINDINGS,
        response_parser=lambda value: synthesis.parse_activity_batch(value, sources, 24000),
        reject_reasoning=True,
    )

    assert json.loads(result)["findings"][0]["phase"] == "pre_operation"
    assert chat.call_args.kwargs["format"] == schema
    assert chat.call_args.kwargs["think"] is False


def test_timeline_prompt_combines_phase_and_timing_context():
    source = {
        "label": 4,
        "activity_quote_options": [{"quote_id": 1, "text": "Walk with assistance."}],
        "activity_phase_context": {
            "phase": "post_operation", "label": 4, "quote": "Post-operative care",
        },
        "activity_timing_context": {
            "label": 4, "quote": "Overnight Stay", "timing": "Overnight Stay",
            "phase": "post_operation",
        },
    }

    content = synthesis.activity_prompt("List activities", "input", [source]).to_messages()[
        -1
    ].content
    evidence = json.loads(content.split("Source passages (JSON):\n", 1)[1])

    assert evidence[0]["quote_options"][0]["section_context"] == {
        "phase": "post_operation",
        "timing": "Overnight Stay",
        "headings": ["Post-operative care", "Overnight Stay"],
    }
    assert "section_context" not in evidence[0]


def test_timeline_compact_findings_verify_quote_phase_and_timing():
    source = {
        1: {"text": (
            "Pre-operative checklist\nThree weeks before surgery:\n"
            "Contact your insurer.\nPost-operative care\nWalk with help."
        ), "activity_quote_options": [
            {"quote_id": 1, "text": "Contact your insurer."},
            {"quote_id": 2, "text": "Walk with help."},
        ], "activity_phase_context": {
            "phase": "pre_operation", "label": 1, "quote": "Pre-operative checklist",
        }, "activity_timing_context": {
            "label": 1, "quote": "Three weeks before surgery:",
            "timing": "Three weeks before surgery", "phase": "pre_operation",
        }}
    }
    item = {
        "phase": "pre_operation", "timing": "Three weeks before surgery",
        "activity": "Contact your insurer", "quote_id": 1,
    }

    def parse(finding):
        return json.loads(synthesis.parse_activity_batch(
            json.dumps({"status": "findings", "findings": [finding]}), source, 24000,
        ))["findings"][0]

    finding = parse(item)
    assert any(item["quote"] == "Contact your insurer." for item in finding["evidence"])
    with pytest.raises(SynthesisValidationError, match="invalid_supporting_quote_id"):
        parse({**item, "quote_id": 99})
    assert parse({**item, "timing": "Four weeks before surgery"})["timing"] == (
        "Three weeks before surgery"
    )
    with pytest.raises(SynthesisValidationError, match="activity_phase_not_in_source"):
        parse({**item, "quote_id": 2})


def test_timeline_timing_validation_is_case_insensitive():
    sources = {
        1: {
            "text": "Walk with assistance.",
            "activity_quote_options": [{"quote_id": 1, "text": "Walk with assistance."}],
            "activity_phase_context": {
                "phase": "post_operation", "label": 2, "quote": "Post-operative care",
            },
            "activity_timing_context": {
                "label": 2, "quote": "Overnight Stay", "timing": "Overnight Stay",
                "phase": "post_operation",
            },
        },
        2: {"text": "Post-operative care\nOvernight Stay", "activity_context_only": True},
    }
    result = synthesis.parse_activity_batch(json.dumps({
        "status": "findings",
        "findings": [{
            "phase": "post_operation", "timing": "Overnight stay",
            "activity": "Walk with assistance", "quote_id": 1,
        }],
    }), sources, 24000)

    assert json.loads(result)["findings"][0]["timing"].casefold() == "overnight stay"


def test_timeline_quote_phase_overrides_stale_heading_context():
    sources = {
        1: {
            "document_id": "doc", "version_id": 1,
            "text": "Contact your insurer before surgery.",
            "activity_quote_options": [{"quote_id": 1, "text": "Contact your insurer before surgery."}],
            "activity_phase_context": {
                "phase": "post_operation", "label": 2, "quote": "Post-operative care",
            },
        },
        2: {
            "document_id": "doc", "version_id": 1, "text": "Post-operative care",
            "activity_context_only": True,
        },
    }
    response = json.dumps({
        "status": "findings",
        "findings": [{
            "timing": "Not specified", "activity": "Contact your insurer", "quote_id": 1,
        }],
    })

    finding = json.loads(synthesis.parse_activity_batch(response, sources, 24000))["findings"][0]

    assert finding["phase"] == "pre_operation"
    assert all(item["label"] != 2 for item in finding["evidence"])


def test_timeline_keeps_valid_findings_despite_a_contradictory_status():
    source = {
        1: {
            "document_id": "doc", "version_id": 1,
            "text": "Post-operative care\nAfter surgery, transfer to PACU.",
            "activity_quote_options": [{"quote_id": 1, "text": "After surgery, transfer to PACU."}],
            "activity_phase_context": {
                "phase": "post_operation", "label": 1, "quote": "Post-operative care",
            },
        },
    }
    response = json.dumps({
        "status": "no_relevant_evidence",
        "findings": [{
            "timing": "After surgery", "activity": "Transfer to PACU", "quote_id": 1,
        }],
    })

    finding = json.loads(synthesis.parse_activity_batch(response, source, 24000))["findings"][0]

    assert finding["phase"] == "post_operation"
    assert finding["activity"] == "Transfer to PACU"


def test_activity_scope_prompt_drops_only_trailing_formatting_clauses():
    question = (
        "Generate a list of scheduled activities for pre- and post-operation. "
        "Order by sequence number. Instead of making paragraphs, convert them into a numbered list. "
        "Under pre-operation, number each activity in chronological order."
    )

    assert synthesis.activity_scope_question(question) == (
        "Generate a list of scheduled activities for pre- and post-operation."
    )
    assert synthesis.activity_scope_question("List only medication activities before surgery.") == (
        "List only medication activities before surgery."
    )


def test_timeline_activity_timing_overrides_section_timing_context():
    text = (
        "Pre-operative checklist\nAdvance Directive: If you have an advance directive, "
        "bring a copy to the hospital "
        "on the day of surgery."
    )
    sources = {
        1: {
            "document_id": "doc", "version_id": 1, "text": text,
            "activity_quote_options": [{"quote_id": 1, "text": text}],
            "activity_phase_context": {
                "phase": "pre_operation", "label": 1, "quote": "Pre-operative checklist",
            },
            "activity_timing_context": {
                "phase": "pre_operation", "label": 2, "quote": "Three weeks before surgery",
                "timing": "Three weeks before surgery",
            },
        },
        2: {
            "document_id": "doc", "version_id": 1, "text": "Three weeks before surgery",
            "activity_context_only": True,
        },
    }
    response = json.dumps({
        "status": "findings",
        "findings": [{
            "timing": "Three weeks before surgery",
            "activity": "Bring a copy of the advance directive to the hospital",
            "quote_id": 1,
        }],
    })

    finding = json.loads(synthesis.parse_activity_batch(response, sources, 24000))["findings"][0]

    assert finding["timing"] == "the day of surgery"


def test_timeline_uses_the_matching_direct_time_instead_of_the_section_default():
    context = {
        "phase": "pre_operation", "label": 1,
        "quote": "What to Do the Day/Night before Surgery:",
        "timing": "the Day/Night before Surgery",
    }

    timing, quote = synthesis._supported_timing(
        "pre_operation", "the evening before surgery", context,
        "You will receive a call the evening before surgery with the arrival time "
        "for the day of surgery.",
    )

    assert timing == "the evening before surgery"
    assert quote == "the evening before surgery"
    assert synthesis.activity_time_offset("post_operation", "Overnight stay") == 0.5
    assert synthesis.activity_time_offset("post_operation", "Day of surgery") == 0.25
    assert synthesis.activity_time_offset("post_operation", "after 72 hours") == 3
    assert synthesis.activity_time_offset(
        "pre_operation", "three days prior    to surgery",
    ) == -3
    assert synthesis.activity_time_offset(
        "post_operation", "30 minutes after taking pain medication",
    ) is None
    assert synthesis.activity_time_offset("pre_operation", "30 days before") == -30
    assert synthesis.activity_time_offset(
        "pre_operation", "30 days before discharge",
    ) is None
    assert synthesis.activity_time_offset("post_operation", "After surgery") == 0


def test_timeline_keeps_complete_direct_timing_and_discards_negative_placeholders():
    quote = (
        "You may be asked to arrive at the hospital up to two hours before "
        "the scheduled surgery time."
    )
    timing, timing_quote = synthesis._supported_timing(
        "pre_operation", "two hours before the scheduled surgery t.", None, quote,
    )

    assert timing == "two hours before the scheduled surgery time"
    assert timing_quote == timing

    findings = json.dumps({"status": "findings", "findings": [{
        "phase": "post_operation", "timing": "Day of surgery",
        "activity": (
            "No distinct patient activities described; only general instructions "
            "regarding anticoagulants and medication adherence are mentioned."
        ), "conditions": "",
        "assessment": "established", "uncertainty": "",
        "evidence": [{"label": 1, "quote": "Post-operative care."}],
    }]})
    rendered, activities = synthesis.render_activity_timeline(
        [findings], {1: {
            "text": "Post-operative care.", "document_id": "doc", "version_id": 1,
            "segment": 1, "source_path": "source.pdf", "location": {"page": 1},
        }},
        scheduled_only=True,
    )

    assert "No distinct patient activities described" not in rendered
    assert activities == []


def test_timeline_accepts_home_care_headings_as_postoperative_phase_evidence():
    text = (
        "Caring For Your Incision:\n"
        "You may shower (not bathe) after 72 hours, unless instructed by your surgeon."
    )
    record = {
        "label": 1, "document": "doc", "document_id": "doc", "version_id": 1,
        "segment": 1, "source_path": "source.pdf", "location": {"page": 1},
        "text": text,
    }
    record = synthesis.add_activity_context([record])[0]
    record = synthesis.add_activity_quote_options([record])[0]
    quote = next(option for option in record["activity_quote_options"]
                 if "You may shower" in option["text"])
    response = json.dumps({
        "status": "no_relevant_evidence",
        "findings": [{
            "timing": "after 72 hours", "activity": "Shower",
            "quote_id": quote["quote_id"],
        }],
    })

    canonical = synthesis.parse_activity_batch(response, {1: record}, 24000)
    rendered, activities = synthesis.render_activity_timeline(
        [canonical], {1: record}, scheduled_only=True,
    )

    assert activities[0]["phase"] == "post_operation"
    assert activities[0]["timing"] == "after 72 hours"
    assert "1. Shower" in rendered


def test_timeline_accepts_timing_derived_from_a_section_heading():
    heading = "Post Anesthesia Care Unit (PACU) – Recovery:"
    sources = {
        1: {
            "document_id": "doc", "version_id": 1,
            "text": "You will be transferred to the PACU.",
            "activity_quote_options": [{
                "quote_id": 1, "text": "You will be transferred to the PACU.",
            }],
            "activity_phase_context": {
                "phase": "post_operation", "label": 2, "quote": heading,
            },
            "activity_timing_context": {
                "phase": "post_operation", "label": 2,
                "quote": heading, "timing": "After surgery",
            },
        },
        2: {"document_id": "doc", "version_id": 1, "text": heading},
    }
    response = json.dumps({
        "status": "no_relevant_evidence",
        "findings": [{
            "timing": "After surgery",
            "activity": "Transfer to PACU", "quote_id": 1,
        }],
    })

    finding = json.loads(synthesis.parse_activity_batch(response, sources, 24000))[
        "findings"
    ][0]

    assert finding["phase"] == "post_operation"
    assert finding["timing"] == "After surgery"
    assert any(item["quote"] == heading for item in finding["evidence"])


def test_timeline_scheduled_query_keeps_activities_with_direct_time_anchors():
    record = {
        "activity_quote_options": [{
            "quote_id": 1,
            "text": "Shower 72 hours after surgery if cleared by your care team.",
        }],
    }

    assert synthesis.activity_has_timing_evidence(record)


def test_timeline_scheduled_only_omits_untimed_and_placeholder_items():
    sources = {
        label: {
            "document_id": "doc", "version_id": 1, "segment": 1,
            "source_path": "source.pdf", "location": {"page": label, "char_start": 0},
            "text": quote,
        }
        for label, quote in (
            (1, "Schedule pre-admission testing three weeks before surgery."),
            (2, "Follow general recovery advice."),
            (3, "None."),
        )
    }
    findings = [json.dumps({
        "status": "findings",
        "findings": [
            {
                "phase": "pre_operation", "timing": "Three weeks before surgery",
                "activity": "Schedule pre-admission testing", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 1, "quote": sources[1]["text"]}],
            },
            {
                "phase": "post_operation", "timing": "Not specified",
                "activity": "Follow general recovery advice", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 2, "quote": sources[2]["text"]}],
            },
            {
                "phase": "post_operation", "timing": "After surgery",
                "activity": "None", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 3, "quote": sources[3]["text"]}],
            },
        ],
    })]

    answer, activities = synthesis.render_activity_timeline(
        findings, sources, scheduled_only=True,
    )

    assert "Schedule pre-admission testing" in answer
    assert "Follow general recovery advice" not in answer
    assert "\nNone" not in answer
    assert len(activities) == 1


def test_timeline_excludes_contents_and_deduplicates_equivalent_times():
    assert synthesis.is_activity_contents({"text": "Table of Contents\nWhat to Do 3 Weeks before Surgery"})
    assert synthesis.is_activity_contents({"text": (
        "Follow Up Visit\nPain Management\nPain Medication Side Effects\n"
        "Caring for Your Incision\nActivity\nHome Safety\nSigns of Infection\n"
        "Pre-Operative Exercises\nPost-Operative Exercises\nResource Telephone Numbers\n3"
    )})
    assert not synthesis.is_activity_contents({"text": (
        "Pre-operative checklist\nComplete lab tests before surgery.\n"
        "Contact your insurer to confirm coverage.\nBring your medication list.\n"
        "Arrive at the hospital in the morning.\n10"
    )})
    sources = {
        1: {
            "document_id": "doc", "version_id": 1, "segment": 1,
            "source_path": "source.pdf", "location": {"page": 1, "char_start": 0},
            "text": "Complete pre-admission testing.",
        },
        2: {
            "document_id": "doc", "version_id": 1, "segment": 1,
            "source_path": "source.pdf", "location": {"page": 1, "char_start": 40},
            "text": "Complete pre-admission testing again.",
        },
        3: {
            "document_id": "doc", "version_id": 1, "segment": 1,
            "source_path": "source.pdf", "location": {"page": 1, "char_start": 80},
            "text": "Monitor vital signs.",
        },
        4: {
            "document_id": "doc", "version_id": 1, "segment": 1,
            "source_path": "source.pdf", "location": {"page": 1, "char_start": 100},
            "text": "Repeat the washing process with Hibiclens.",
        },
        5: {
            "document_id": "doc", "version_id": 1, "segment": 1,
            "source_path": "source.pdf", "location": {"page": 1, "char_start": 140},
            "text": "Apply the Hibiclens soap to a washcloth.",
        },
    }
    findings = [json.dumps({
        "status": "findings",
        "findings": [
            {
                "phase": "pre_operation", "timing": "Three weeks before surgery",
                "activity": "Complete Pre-Admission Testing", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 1, "quote": "Complete pre-admission testing."}],
            },
            {
                "phase": "pre_operation", "timing": "3 weeks before surgery",
                "activity": "Complete Pre-Admission Testing", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 2, "quote": "Complete pre-admission testing again."}],
            },
            {
                "phase": "post_operation", "timing": "After surgery",
                "activity": "Monitor vital signs", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 3, "quote": "Monitor vital signs."}],
            },
            {
                "phase": "pre_operation", "timing": "Morning of Surgery",
                "activity": "Wash with Hibiclens", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 4, "quote": "Repeat the washing process with Hibiclens."}],
            },
            {
                "phase": "pre_operation", "timing": "Morning of Surgery",
                "activity": "Repeat the washing process with Hibiclens", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 4, "quote": "Repeat the washing process with Hibiclens."}],
            },
            {
                "phase": "pre_operation", "timing": "Morning of Surgery",
                "activity": "Apply the Hibiclens soap to a washcloth", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 5, "quote": "Apply the Hibiclens soap to a washcloth."}],
            },
        ],
    })]

    answer, activities = synthesis.render_activity_timeline(findings, sources)

    assert answer.count("Complete Pre-Admission Testing") == 1
    assert "Monitor vital signs" not in answer
    assert answer.count("Hibiclens") == 1
    assert "Apply the Hibiclens soap" not in answer
    assert len(activities) == 2


def test_timeline_quote_options_keep_action_sentences_only():
    records = synthesis.add_activity_quote_options([{
        "label": 1,
        "text": (
            "The guide explains the hospital program.\n\n"
            "Contact your insurer before surgery.\n\n"
            "The hospital has a recovery unit.\n\n"
            "you received before surgery."
        ),
    }])

    assert [option["text"] for option in records[0]["activity_quote_options"]] == [
        "Contact your insurer before surgery."
    ]


def test_timeline_quote_options_keep_wrapped_bullet_text_together():
    record = {
        "label": 1,
        "text": (
            "o   Remove electrical cords and other\n"
            "       obstructions from walkways to\n"
            "       prevent falls\n"
        ),
    }

    options = synthesis.add_activity_quote_options([record])[0]["activity_quote_options"]

    assert len(options) == 1
    assert "Remove electrical cords and other" in options[0]["text"]
    assert "obstructions from walkways to" in options[0]["text"]
    assert "prevent falls" in options[0]["text"]


def test_timeline_splits_child_preparation_actions_into_separate_options():
    record = {
        "label": 1,
        "text": (
            "\uf0a7   Prepare Your Home:\n"
            "       o   Clean your home\n"
            "       o   Do laundry and put it away\n"
        ),
    }

    options = synthesis.add_activity_quote_options([record])[0]["activity_quote_options"]

    assert len(options) == 2
    assert "Clean your home" in options[0]["text"]
    assert "Do laundry and put it away" in options[1]["text"]


def test_timeline_splits_multiple_instructions_inside_a_bullet():
    record = {
        "label": 1,
        "text": (
            "Caring For Your Incision:\n"
            "o   You may shower after 72 hours, unless instructed by your surgeon. "
            "You may not take a bath or go swimming until your incision is fully healed."
        ),
    }

    options = synthesis.add_activity_quote_options([record])[0]["activity_quote_options"]

    assert len(options) == 2
    assert "You may shower after 72 hours" in options[0]["text"]
    assert "You may not take a bath or go swimming" in options[1]["text"]
    assert synthesis.ACTIVITY_NON_EVENT.match("Follow the instructions listed here.")


def test_timeline_separates_distinct_arrival_call_and_arrival_times():
    record = {
        "label": 1,
        "text": (
            "o   Determine Your Hospital Arrival Time:\n"
            "You will receive a call from the hospital the evening before surgery.\n"
            "You may be asked to arrive at the hospital up to two hours before the scheduled surgery time."
        ),
    }

    options = synthesis.add_activity_quote_options([record])[0]["activity_quote_options"]

    assert any("call from the hospital the evening before surgery" in o["text"] for o in options)
    assert any("arrive at the hospital up to two hours before" in o["text"] for o in options)


def test_timeline_separates_arrival_call_time_from_arrival_day():
    record = {
        "label": 1,
        "text": (
            "Pre-operative checklist\nWhat to Do the Day/Night before Surgery:\n"
            "You will receive a call from the hospital the evening before instructing you "
            "on what time you will need to arrive at the hospital on the day of surgery."
        ),
    }

    options = synthesis.add_activity_quote_options([record])[0]["activity_quote_options"]
    call = next(option for option in options if "receive a call" in option["text"])

    assert call["text"].endswith("evening before")
    assert synthesis.ACTIVITY_TIMING_MENTION.search(call["text"])
    assert "day of surgery" not in call["text"].casefold()


def test_timeline_prompt_assigns_the_timing_heading_for_each_quote():
    record = {
        "label": 1, "document": "doc", "document_id": "doc", "version_id": 1,
        "segment": 1, "source_path": "source.pdf", "location": {"page": 1},
        "text": (
            "Pre-operative checklist\nWhat to Do 3 Days before Surgery:\n"
            "Hydrate by drinking water for three days prior to surgery.\n"
            "What to Do the Day/Night before Surgery:\n"
            "Determine your hospital arrival time."
        ),
    }
    record = synthesis.add_activity_context([record])[0]
    record = synthesis.add_activity_quote_options([record])[0]
    content = synthesis.activity_prompt("List activities", "input", [record]).to_messages()[
        -1
    ].content
    evidence = json.loads(content.split("Source passages (JSON):\n", 1)[1])[0]
    hydration = next(
        option for option in evidence["quote_options"] if "hydrate" in option["text"].casefold()
    )
    arrival = next(
        option for option in evidence["quote_options"]
        if "determine your hospital" in option["text"].casefold()
    )

    assert hydration["section_context"]["timing"] == "3 Days before Surgery"
    assert arrival["section_context"]["timing"] == "the Day/Night before Surgery"


def test_timeline_keeps_recovery_room_context_with_the_exercise():
    record = {
        "label": 1,
        "text": (
            "Post-Operative Hip or Knee Replacement Exercises\n"
            "The first exercise, ankle pumps, should be performed at least every hour "
            "whenever you are awake. Start in the recovery room."
        ),
    }

    options = synthesis.add_activity_quote_options([record])[0]["activity_quote_options"]

    assert any(
        "ankle pumps" in option["text"].casefold()
        and "start in the recovery room" in option["text"].casefold()
        for option in options
    )
    assert not any(
        option["text"].strip().casefold() == "start in the recovery room."
        for option in options
    )


def test_timeline_excludes_exercise_repetition_counts_as_separate_activities():
    record = {
        "label": 1, "text": "Perform 10 repetitions, 3 times per day.",
    }

    options = synthesis.add_activity_quote_options([record])[0]["activity_quote_options"]

    assert options == []


def test_scheduled_timeline_keeps_explicit_recurring_activity_frequency():
    text = (
        "Post-Operative Hip or Knee Replacement Exercises\n"
        "The first exercise, ankle pumps, should be performed at least every hour "
        "whenever you are awake.\n\nStart in the recovery room."
    )
    record = {
        "label": 1, "document": "doc", "document_id": "doc", "version_id": "v1",
        "segment": 1, "source_path": "handbook.pdf",
        "location": {"char_start": 0, "char_end": len(text)}, "text": text,
    }
    record = synthesis.add_activity_context([record])[0]
    record = synthesis.add_activity_quote_options([record])[0]
    option = next(
        option for option in record["activity_quote_options"]
        if "ankle pumps" in option["text"].casefold()
    )
    response = json.dumps({
        "status": "findings",
        "findings": [{
            "timing": "at least every hour",
            "activity": "Perform ankle pumps",
            "quote_id": option["quote_id"],
        }],
    })

    shower_text = "Post-operative care\nYou may shower after 72 hours."
    shower_record = {
        "label": 2, "document": "doc", "document_id": "doc", "version_id": "v1",
        "segment": 1, "source_path": "handbook.pdf",
        "location": {"char_start": 1000, "char_end": 1000 + len(shower_text)},
        "text": shower_text,
    }
    shower_record = synthesis.add_activity_context([shower_record])[0]
    shower_record = synthesis.add_activity_quote_options([shower_record])[0]
    shower_option = shower_record["activity_quote_options"][0]
    shower_response = json.dumps({
        "status": "findings",
        "findings": [{
            "timing": "after 72 hours",
            "activity": "Shower",
            "quote_id": shower_option["quote_id"],
        }],
    })
    parsed = synthesis.parse_activity_batch(response, {1: record}, 24000)
    parsed_shower = synthesis.parse_activity_batch(
        shower_response, {2: shower_record}, 24000,
    )
    rendered, activities = synthesis.render_activity_timeline(
        [parsed, parsed_shower], {1: record, 2: shower_record}, scheduled_only=True,
    )

    assert activities[0]["activity"] == "Perform ankle pumps"
    assert activities[0]["timing"] == "every hour"
    assert activities[1]["activity"] == "Shower"
    assert (
        "1. Perform ankle pumps — Timing: every hour, starting in the recovery room."
        in rendered
    )
    assert "2. Shower — Timing: after 72 hours." in rendered


def test_scheduled_timeline_recovers_a_single_explicit_timed_action(documents):
    library, ids = documents
    path = Path(library.snapshots(ids[:1])[0].source_path)
    path.write_text(
        "Caring for your incision\n"
        "You may shower (not bathe) after 72 hours, unless instructed by your surgeon."
    )
    identifier = library.ingest(path)
    result = synthesis.synthesize(
        library,
        RunnableLambda(lambda _: AIMessage(content=json.dumps({
            "status": "no_relevant_evidence", "findings": [],
        }))),
        "timeline", "List scheduled activities for pre- and post-operation",
        [identifier],
    )

    assert "1. You may shower (not bathe) — Timing: after 72 hours." in result.answer
    assert result.coverage["direct_timing_fallback_passages"] == 1


@pytest.mark.parametrize(("model_activity", "model_timing"), [
    ("Start exercise", "every hour"),
    ("ankle pumps", "Not specified"),
])
def test_scheduled_timeline_recovers_an_hourly_recovery_room_exercise(
    documents, model_activity, model_timing,
):
    library, ids = documents
    path = Path(library.snapshots(ids[:1])[0].source_path)
    path.write_text(
        "Post-Operative Hip or Knee Replacement Exercises\n"
        "The first exercise, ankle pumps, should be performed at  lease every hour "
        "whenever you are awake.  Start in the recovery room.\n\n"
        "During your hospital stay, at physical therapist will assist you in per forming "
        "the following exercise."
    )
    identifier = library.ingest(path)

    def omit_specific_exercise(prompt):
        body = json.loads(
            prompt.to_messages()[-1].content.split("Source passages (JSON):\n", 1)[1]
        )
        option = next((
            option for record in body for option in record["quote_options"]
            if "ankle pumps" in option["text"].casefold()
        ), None)
        if option is None:
            response = {"status": "no_relevant_evidence", "findings": []}
        else:
            response = {
                "status": "findings",
                "findings": [{
                    "timing": model_timing, "activity": model_activity,
                    "quote_id": option["quote_id"],
                }],
            }
        return AIMessage(content=json.dumps(response))

    result = synthesis.synthesize(
        library,
        RunnableLambda(omit_specific_exercise),
        "timeline", "List scheduled activities for pre- and post-operation",
        [identifier],
    )

    assert "1. Perform ankle pumps — Timing: every hour, starting in the recovery room." in result.answer
    assert "Start — Timing" not in result.answer
    assert result.coverage["direct_timing_fallback_passages"] == 1


def test_synthesis_checkpoints_nonempty_parser_results_with_no_relevant_status(
    documents, sync_ollama_transport,
):
    from langchain_core.prompts import ChatPromptTemplate

    library, _ = documents
    response = AIMessage(content=json.dumps({
        "status": "no_relevant_evidence", "findings": [{"quote_id": 1}],
    }))
    invoke = Mock(return_value=response)
    model = RunnableLambda(invoke)
    prompt = ChatPromptTemplate.from_messages([("human", "{question}")]).invoke({
        "question": "Find the timed action.",
    })

    def parse(text):
        body = json.loads(text)
        return json.dumps({
            "status": "findings" if body["findings"] else "no_relevant_evidence",
            "findings": body["findings"],
        })

    run = synthesis.SynthesisRun(library, "timeline-profile", 60, 10)
    stats = {"requests": 0, "last_no_relevant": 0}
    arguments = {
        "stage": "timeline", "batch": "1", "stats": stats,
        "response_parser": parse, "cache_empty": False,
    }

    first = run.generate(model, prompt, {1}, 1000, **arguments)
    second = run.generate(model, prompt, {1}, 1000, **arguments)

    assert json.loads(first)["status"] == "findings"
    assert second == first
    assert invoke.call_count == 1
    assert run.reused == 1
    assert stats["no_relevant_results"] == 0


def test_recurring_activity_keeps_its_relative_section_timing():
    text = (
        "Pre-operative checklist\nWhat to Do Three Weeks before Surgery:\n"
        "Perform exercises twice a day."
    )
    record = {
        "label": 1, "document": "doc", "document_id": "doc", "version_id": "v1",
        "segment": 1, "source_path": "handbook.pdf",
        "location": {"char_start": 0, "char_end": len(text)}, "text": text,
    }
    record = synthesis.add_activity_context([record])[0]
    record = synthesis.add_activity_quote_options([record])[0]
    option = next(
        option for option in record["activity_quote_options"]
        if "exercises twice a day" in option["text"].casefold()
    )
    response = json.dumps({
        "status": "findings",
        "findings": [{
            "timing": "twice a day",
            "activity": "Perform exercises twice a day",
            "quote_id": option["quote_id"],
        }],
    })

    parsed = synthesis.parse_activity_batch(response, {1: record}, 24000)
    _, activities = synthesis.render_activity_timeline(
        [parsed], {1: record}, scheduled_only=True,
    )

    assert activities[0]["timing"] == "Three Weeks before Surgery"
    assert synthesis.activity_time_offset(
        activities[0]["phase"], activities[0]["timing"],
    ) == -21


def test_timeline_pack_keeps_source_passages_independent():
    records = [{
        "label": label, "document": "doc", "text": f"Activity {label}.",
        "activity_quote_options": [{"quote_id": label, "text": f"Activity {label}."}],
    } for label in (1, 2)]

    batches = synthesis.pack_activity_records(records, "List activities")

    assert [[record["label"] for record in batch] for batch in batches] == [[1], [2]]


def test_timeline_pack_caps_quote_options_per_model_request():
    record = {
        "label": 1, "document": "doc", "text": "Contact your insurer.",
        "activity_timing_context": {
            "label": 1, "quote": "Three weeks before surgery",
            "timing": "Three weeks before surgery", "phase": "pre_operation",
        },
        "activity_quote_options": [
            {"quote_id": index, "text": f"Contact your insurer about item {index}."}
            for index in range(17)
        ],
    }

    batches = synthesis.pack_activity_records([record], "List activities")

    assert [len(batch[0]["activity_quote_options"]) for batch in batches] == [2] * 8 + [1]
    assert [
        option["quote_id"] for batch in batches for option in batch[0]["activity_quote_options"]
    ] == list(range(17))


def test_timeline_limits_directly_timed_quotes_to_two_per_request():
    record = {
        "label": 1, "document": "doc", "text": "Shower after 72 hours.",
        "activity_quote_options": [
            {"quote_id": index, "text": f"Shower after 72 hours, option {index}."}
            for index in range(5)
        ],
    }

    batches = synthesis.pack_activity_records([record], "List activities")

    assert [len(batch[0]["activity_quote_options"]) for batch in batches] == [2, 2, 1]


def test_timeline_splits_contextual_passages_with_multiple_direct_timings():
    record = {
        "label": 1, "document": "doc", "text": "Several tasks at different times.",
        "activity_timing_context": {
            "label": 1, "quote": "Pre-operative checklist",
            "timing": "Three weeks before surgery", "phase": "pre_operation",
        },
        "activity_quote_options": [
            {"quote_id": index, "text": f"Contact the clinic {index} days before surgery."}
            for index in range(5)
        ],
    }

    batches = synthesis.pack_activity_records([record], "List activities")

    assert [len(batch[0]["activity_quote_options"]) for batch in batches] == [2, 2, 1]


def test_timeline_accepts_context_from_an_earlier_batch_of_the_same_version(documents):
    library, ids = documents
    path = Path(library.snapshots(ids[:1])[0].source_path)
    path.write_text(
        "Pre-operative checklist\nThree weeks before surgery\n"
        + " ".join(f"Background item {index}." for index in range(150))
        + "\nContact your insurer."
    )
    library.ingest(path)
    calls = []

    def extract(prompt):
        records = json.loads(
            prompt.to_messages()[-1].content.split("Source passages (JSON):\n", 1)[1]
        )
        calls.append(records)
        options = [option for record in records for option in record["quote_options"]]
        activity_quote = next(
            (option for option in options if "Contact your insurer." in option["text"]), None,
        )
        if activity_quote is None:
            response = {"status": "no_relevant_evidence", "findings": []}
        else:
            response = {
                "status": "findings", "findings": [{
                    "timing": "Three weeks before surgery",
                    "activity": "Contact your insurer", "quote_id": activity_quote["quote_id"],
                }],
            }
        return AIMessage(content=json.dumps(response))

    result = synthesis.synthesize(
        library, RunnableLambda(extract), "timeline",
        "List pre-operation activities in sequence", ids[:1],
        max_prompt_bytes=8000, resume=False,
    )

    assert len(calls) == 1
    assert "1. Contact your insurer" in result.answer
    assert "Three weeks before surgery" in result.answer
    assert result.coverage["activity_count"] == 1
    assert {item["label"] for item in result.items[0]["evidence"]} == {1, 2}


def test_timeline_processes_passages_independently_and_resumes_findings(
    documents, monkeypatch, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, ids = documents
    path = Path(library.snapshots(ids[:1])[0].source_path)
    path.write_text(
        "Background. " * 125 + "\n\n"
        "Morning of Surgery\nCheck in at reception."
    )
    library.ingest(path)
    client = get_llm("qwen3.5:4b")
    empty = {"status": "no_relevant_evidence", "findings": []}

    def chat_response(**kwargs):
        body = kwargs["messages"][-1]["content"]
        records = json.loads(body.split("Source passages (JSON):\n", 1)[1])
        options = [option for record in records for option in record["quote_options"]]

        def find_id(phrase):
            return next((option["quote_id"] for option in options
                         if phrase.casefold() in option["text"].casefold()), None)

        pre_id = find_id("Check in at reception")
        corrective = "Corrective retry" in kwargs["messages"][0]["content"]
        if corrective and (len(records) > 1 or pre_id is None):
            response = empty
        elif len(records) > 1:
            response = {
                "status": "findings", "findings": [{
                    "timing": "Not specified",
                    "activity": "Invalid candidate", "quote_id": 999999,
                }],
            }
        elif pre_id is not None:
            response = {
                "status": "findings", "findings": [{
                    "timing": "Morning of Surgery",
                    "activity": "Check in at reception", "quote_id": pre_id,
                }],
            }
        else:
            response = empty
        return iter([{
            "model": client.model,
            "message": {"role": "assistant", "content": json.dumps(response)},
            "done": True, "done_reason": "stop",
        }])

    chat = Mock(side_effect=chat_response)
    monkeypatch.setattr(client._client, "chat", chat)
    args = (library, client, "timeline", "List pre- and post-operation activities in sequence", ids[:1])

    result = synthesis.synthesize(*args)
    assert result.coverage["model_requests"] == 1
    assert result.coverage["activity_count"] == 1
    assert "1. Check in at reception" in result.answer
    assert any("Morning of Surgery" in source["quote"]
               for source in result.items[0]["evidence"])

    resumed = synthesis.synthesize(*args)
    assert resumed.answer == result.answer
    assert resumed.coverage["reused_checkpoints"] >= 1
    assert resumed.coverage["model_requests"] == 0


def test_timeline_splits_oversized_quote_options_before_model_request(documents):
    library, ids = documents
    path = Path(library.snapshots(ids[:1])[0].source_path)
    path.write_text(
        "Post-operative care\nAfter surgery, walk with assistance.\n"
        + "\n".join(
            f"Contact your care team about preparation item {index}."
            for index in range(10)
        )
    )
    library.ingest(path)
    calls = []

    def extract(prompt):
        body = prompt.to_messages()[-1].content
        records = json.loads(body.split("Source passages (JSON):\n", 1)[1])
        calls.append(records)
        options = [option for record in records for option in record["quote_options"]]
        activity_quote = next(
            (option for option in options if "walk with assistance" in option["text"]), None,
        )
        response = ({"status": "no_relevant_evidence", "findings": []}
                    if activity_quote is None else {
                        "status": "findings", "findings": [{
                            "timing": "After surgery", "activity": "Walk with assistance",
                            "quote_id": activity_quote["quote_id"],
                        }],
                    })
        return AIMessage(content=json.dumps(response))

    result = synthesis.synthesize(
        library, RunnableLambda(extract), "timeline",
        "List post-operation activities in sequence", ids[:1],
        max_prompt_bytes=2000, resume=False,
    )

    assert len(calls) > 1
    assert "1. Walk with assistance — Timing: After surgery." in result.answer
    assert result.coverage["unvalidated_activity_passages"] == 0


def test_synthesis_prompt_capture_is_opt_in(documents):
    library, ids = documents
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    previous_handlers, previous_level = LOGGER.handlers[:], LOGGER.level
    LOGGER.handlers = [handler]
    LOGGER.setLevel(logging.INFO)
    try:
        synthesis.synthesize(
            library, RunnableLambda(responding), "summarize", "Private question", ids[:1],
            resume=False,
        )
        assert "Private question" not in stream.getvalue()
        assert "Monthly rent $1200" not in stream.getvalue()

        synthesis.synthesize(
            library, RunnableLambda(responding), "summarize", "Private question", ids[:1],
            resume=False, log_prompts=True,
        )
        assert "Private question" in stream.getvalue()
        assert "Monthly rent $1200" in stream.getvalue()
    finally:
        LOGGER.handlers = previous_handlers
        LOGGER.setLevel(previous_level)


def test_final_synthesis_accepts_eight_findings_but_input_notes_remain_bounded(documents):
    library, ids = documents
    calls = []

    def respond(prompt):
        calls.append(prompt)
        records = json.loads(prompt.to_messages()[-1].text.split("(JSON):\n", 1)[1])
        if "label" in records[0]:
            return responding(prompt)
        labels = [label for record in records for finding in record["findings"]
                  for label in finding["citations"]]
        return AIMessage(content=json.dumps({
            "status": "findings",
            "findings": [{"text": f"Compared rule {number}", "citations": labels} for number in range(8)],
        }))

    result = synthesis.synthesize(library, RunnableLambda(respond), "compare", "Rules", ids)
    assert len(calls) == 3 and len(result.answer.splitlines()) == 8


def test_synthesis_notes_separate_text_from_original_citation_ids():
    records = [{
        "document": "original", "text": "Rent USD 1200.\nParking USD 50. [4] [10]\nTerm starts August. [5] [11]",
        "relevant": True,
    }]
    for operation in ("summarize", "compare"):
        prompt = synthesis.prompt_for(operation, "Terms", "Combine notes", records)
        supplied = json.loads(prompt.to_messages()[-1].text.split("(JSON):\n", 1)[1])
        assert supplied == [{
            "document": "D1", "relevant": True, "findings": [
                {"text": "Rent USD 1200.\nParking USD 50.", "citations": [4, 10]},
                {"text": "Term starts August.", "citations": [5, 11]},
            ],
        }]
        assert "Valid citation IDs: [4, 5, 10, 11]" in prompt.to_string()
    assert records[0]["text"].endswith("[5] [11]")


def test_synthesis_instructions_require_all_supporting_sources_and_separate_conditions():
    prompt = synthesis.prompt_for("summarize", "Summarize payments and services", "final", [
        {"label": 1, "text": "A deposit is payable once."},
        {"label": 2, "text": "Electricity is paid monthly."},
    ])
    instructions = prompt.to_messages()[0].text
    assert "Separate topics; cite ALL sources for every claim" in instructions
    assert "Keep conditions/frequencies with their original obligations" in instructions
    assert "Copy dates verbatim" in instructions
    assert "never spell out numeric dates or add omitted years" in instructions
    assert "Select support before text" in instructions
    assert "which document controls" in instructions
    assert '"citations":[1]' not in instructions


def test_synthesis_prompt_omits_location_counters_without_mutating_original_evidence():
    records = [
        {"label": 2, "location": {"line_start": 3, "char_start": 0},
         "text": "Tenant pays electricity."},
    ]
    prompt = synthesis.prompt_for("summarize", "Summarize", "final", records)
    supplied = json.loads(prompt.to_messages()[-1].text.split("(JSON):\n", 1)[1])
    assert supplied == [{"label": 2, "text": "Tenant pays electricity."}]
    assert records[0]["location"] == {"line_start": 3, "char_start": 0}


def test_summary_schema_prevents_inline_citations_in_finding_text():
    pattern = synthesis.FINAL_SCHEMA["properties"]["findings"]["items"]["properties"]["text"]["pattern"]
    assert re.fullmatch(pattern, "Supported fact with a date 06/01/2026.")
    assert re.fullmatch(pattern, "Supported fact [1].") is None
    assert re.fullmatch(pattern, "[1] Supported fact.") is None


def test_comparison_can_reuse_note_text_without_copying_inline_citations(documents):
    library, ids = documents

    def copy_notes(prompt):
        records = json.loads(prompt.to_messages()[-1].text.split("(JSON):\n", 1)[1])
        if "label" in records[0]:
            return findings_message("Monthly rent is stated.", [record["label"] for record in records])
        return AIMessage(content=json.dumps({
            "status": "findings",
            "findings": [finding for record in records for finding in record["findings"]],
        }))

    model = Mock(side_effect=copy_notes)
    result = synthesis.synthesize(
        library, RunnableLambda(model), "compare", "Compare charges and dates", ids,
    )
    assert model.call_count == 3
    assert {record["document_id"] for record in result.evidence} == set(ids)
    assert result.answer.count("Monthly rent is stated.") == 2


def test_enumeration_keeps_each_item_and_reads_all_extracted_text(documents):
    library, ids = documents
    source = Path(library.snapshots([ids[0]])[0].source_path)
    Path(source).write_text(
        "Amenities include a swimming pool, fitness room, package lockers, and a dog park."
    )
    library.ingest(source)
    model = Mock()

    def enumerate_items(prompt):
        prompt_text = prompt.to_string()
        assert "one finding per item" in prompt_text
        records = json.loads(prompt.to_messages()[-1].content.split("(JSON):\n", 1)[1])
        return inventory_message(records, ("Swimming pool", "Fitness room", "Package lockers", "Dog park"))

    model.side_effect = enumerate_items
    result = synthesis.synthesize(
        library, RunnableLambda(model), "enumerate", "List every amenity", [ids[0]],
    )

    assert model.call_count == 1
    assert all(f"{item} [1]" in result.answer for item in (
        "Swimming pool", "Fitness room", "Package lockers", "Dog park",
    ))
    assert result.coverage["all_extracted_text_processed"]
    assert result.coverage["enumeration_scope"] == "all_current_extracted_text"
    assert result.coverage["enumeration_item_limit_per_batch"] == 16
    assert result.coverage["model_generated_matches_may_be_incomplete"]
    assert not result.coverage["exhaustive"]
    assert {record["document_id"] for record in result.evidence} == {ids[0]}
    assert len(result.items) == 4
    assert all(item["support"][0]["quote"] in source.read_text() for item in result.items)
    assert result.coverage["quote_provenance_verified"]
    assert not result.coverage["semantic_relevance_verified"]


def test_enumeration_recovers_from_truncated_multi_record_batches(documents):
    library, ids = documents
    source = Path(library.snapshots([ids[0]])[0].source_path)
    source.write_text(" ".join(
        f"Charge {number} is ${number * 10}.00. " + "General lease provisions apply. " * 12
        for number in range(1, 7)
    ))
    library.ingest(source)
    calls = []

    def enumerate_or_truncate(prompt):
        records = json.loads(prompt.to_messages()[-1].content.split("(JSON):\n", 1)[1])
        calls.append(len(records))
        if len(records) > 1:
            return AIMessage(content="{", response_metadata={"done_reason": "length"})
        return inventory_message(records, ("Supported charge",))

    result = synthesis.synthesize(
        library, RunnableLambda(enumerate_or_truncate), "enumerate",
        "What are the costs mentioned?", [ids[0]],
    )

    assert len(calls) > 2
    assert 1 in calls
    assert result.coverage["all_extracted_text_processed"]
    assert result.coverage["model_generated_matches_may_be_incomplete"]
    assert result.coverage["input_batches"] == 1


def test_enumeration_no_match_is_not_reported_as_document_absence(documents):
    library, ids = documents

    def no_match(_prompt):
        return AIMessage(content=json.dumps({
            "status": "no_relevant_evidence", "findings": [],
        }))

    result = synthesis.synthesize(
        library, RunnableLambda(no_match), "enumerate", "List swimming pool hours", [ids[0]],
    )

    assert "No matching items were identified" in result.answer
    assert f"for {Path(library.snapshots([ids[0]])[0].source_path).name};" in result.answer
    assert ids[0] not in result.answer
    assert "not proof of absence from the original" in result.answer
    assert result.evidence == []
    assert result.coverage["no_relevant_input_batches"] == 1
    assert result.coverage["no_relevant_document_ids"] == ids[:1]
    assert result.coverage["inventory_item_count"] == 0
    assert (result.coverage["thinking"], result.coverage["thinking_rule"]) == (
        "off", "Item reviews always run with thinking off.")


def test_amenity_enumeration_filters_model_items_through_explicit_source_language(documents):
    library, ids = documents
    source = Path(library.snapshots([ids[0]])[0].source_path)
    Path(source).write_text(
        "Residents have access to the fitness center. "
        "Reserved parking is available for an additional fee. "
        "Security deposit $500. "
        "Pets are prohibited in common spaces which may include a pool or sauna, if applicable."
    )
    library.ingest(source)
    text = Path(source).read_text()

    def model(_prompt):
        candidates = [
            ("Fitness center", "", "Residents have access to the fitness center."),
            ("Reserved parking", "available for an additional fee",
             "Reserved parking is available for an additional fee."),
            ("Security deposit", "$500", "Security deposit $500."),
            ("Pool", "if applicable",
             "Pets are prohibited in common spaces which may include a pool or sauna, if applicable."),
        ]
        return AIMessage(content=json.dumps({
            "status": "findings",
            "findings": [{
                "text": name, "conditions": conditions,
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": 1, "quote": quote}],
            } for name, conditions, quote in candidates if quote in text],
        }))

    result = synthesis.synthesize(
        library, RunnableLambda(model), "enumerate", "List every amenity", [ids[0]],
    )

    assert [item["name"] for item in result.items] == ["Fitness center", "Reserved parking"]
    assert "Security deposit" not in result.answer
    assert "Pool" not in result.answer and "Sauna" not in result.answer


def test_amenity_enumeration_recovers_ambiguous_provided_group_from_source(documents):
    library, ids = documents
    source = Path(library.snapshots([ids[0]])[0].source_path)
    Path(source).write_text(
        "Recreational Facility means swimming pool, sauna, exercise areas, tennis court. "
        "All or a part of these facilities have been provided as an amenity by Landlord."
    )
    library.ingest(source)
    model = Mock(return_value=AIMessage(content=json.dumps({
        "status": "no_relevant_evidence", "findings": [],
    })))

    result = synthesis.synthesize(
        library, RunnableLambda(model), "enumerate", "List every amenity", [ids[0]],
    )

    assert len(result.items) == 1
    assert result.items[0]["name"] == "Recreational facilities"
    assert "individual facilities unspecified" in result.items[0]["uncertainty"].casefold()
    assert "swimming pool" not in result.answer.casefold()


def test_enumeration_prompt_is_separate_from_summary_instructions():
    records = [{"label": 7, "document": "lease", "text": "Resident access to fitness room."}]
    enumeration = synthesis.prompt_for(
        "enumerate", "List every amenity", "input", records,
    ).to_string()
    summary = synthesis.prompt_for(
        "summarize", "Summarize the lease", "input", records,
    ).to_string()
    assert "strict category filter" in enumeration
    assert "never discard supported facts" not in enumeration
    assert "individual facilities unspecified" in enumeration
    assert "stated fees and optional enrollment" in enumeration
    assert "available for an additional fee" in enumeration
    assert "do not stop after the first match" in enumeration
    assert "do not list its possible members or return no matches" in enumeration
    assert "never discard supported facts" in summary.lower()
    assert "strict category filter" not in summary


def test_enumeration_presentation_uses_compact_sources_and_item_rows(documents):
    from document_query import render_answer

    library, ids = documents
    result = synthesis.synthesize(
        library, RunnableLambda(lambda prompt: inventory_message(
            json.loads(prompt.to_messages()[-1].content.split("(JSON):\n", 1)[1]),
            ["Fitness center"],
        )),
        "enumerate", "List every item", ids[:1],
    )
    for presentation in ("prose", "list", "ascii_table", "csv"):
        output = render_answer(result, presentation)
        assert "Fitness center [1]" in output
        assert "lease-0.txt" in output
        assert library.snapshots(ids[:1])[0].source_path not in output
        assert "characters_processed" not in output
        assert "exhaustive" in output
        assert len(output) < 2000
    assert "document_id" in result.coverage["documents"][0]


def test_enumeration_splits_truncated_batch_and_preserves_citations(documents, monkeypatch, caplog):
    library, ids = documents
    snapshot = library.snapshots([ids[0]])[0]
    records = [{
        "label": label, "document_id": snapshot.document_id, "version_id": snapshot.version_id,
        "segment": label, "source_path": snapshot.source_path, "source": "lease.txt",
        "location": {"page": label}, "text": f"Amenity item number {label} is available.",
        "quality": {key: snapshot.extraction[key] for key in ("status", "issues", "ocr_used")},
        "latest_attempt_status": snapshot.latest_attempt_status,
    } for label in range(1, 5)]
    monkeypatch.setattr(synthesis, "records_for", lambda _snapshots, **kwargs: records)
    model = Mock()

    def respond(prompt):
        records = json.loads(prompt.to_messages()[-1].content.split("(JSON):\n", 1)[1])
        if len(records) > 2:
            return AIMessage(content="", response_metadata={"done_reason": "length"})
        return inventory_message(records)

    model.side_effect = respond
    result = synthesis.synthesize(
        library, RunnableLambda(model), "enumerate", "List every amenity", [ids[0]],
    )

    assert model.call_count == 4
    assert result.coverage["model_requests"] == 4
    for label in range(1, 5):
        assert f"[{label}]" in result.answer
    assert "batch split after truncated output" in caplog.text


def test_enumeration_single_passage_truncation_fails_once(documents):
    library, ids = documents
    model = Mock(return_value=AIMessage(
        content="", response_metadata={"done_reason": "length"},
    ))

    with pytest.raises(DocumentQueryError, match="small source passage"):
        synthesis.synthesize(
            library, RunnableLambda(model), "enumerate", "List every amenity", [ids[0]],
        )

    assert model.call_count == 2


def test_enumeration_rejects_hidden_reasoning_without_retry_or_checkpoint(
    documents, monkeypatch, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, ids = documents
    client = get_llm("deepseek-r1:8b")
    chat = Mock(return_value=iter([{
        "model": "deepseek-r1:8b",
        "message": {"role": "assistant", "content": findings_message("Pool", [1]).text,
                    "thinking": "PRIVATE REASONING"},
        "done": True, "done_reason": "stop",
    }]))
    monkeypatch.setattr(client._client, "chat", chat)
    with pytest.raises(DocumentQueryError, match="despite disabled thinking"):
        synthesis.synthesize(library, client, "enumerate", "List amenities", ids[:1])
    assert chat.call_count == 1
    assert chat.call_args.kwargs["think"] is False
    assert client.reasoning is True
    with library.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0] == 0


@pytest.mark.parametrize("stage", ["input", "reduce", "final"])
@pytest.mark.parametrize("name,budgets", [
    ("deepseek-r1:8b", [2048, 4096]),
    ("qwen3.5:4b", [2048, 2048]),
])
def test_synthesis_truncation_retry_preserves_schema_and_uses_effective_budget(
    documents, monkeypatch, stage, name, budgets, caplog, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, _ = documents
    client = get_llm(name)
    schema = synthesis.FINAL_SCHEMA if stage == "final" else synthesis.OUTPUT_SCHEMA
    chat = Mock(side_effect=[
        [{"model": name, "message": {"role": "assistant", "content": "",
                                   "thinking": "SECRET reasoning"},
          "done": True, "done_reason": "length"}],
        [{"model": name, "message": {"role": "assistant", "content":
                                   findings_message("Rent USD 1200.", [7]).text,
                                   "thinking": "SECRET reasoning"},
          "done": True, "done_reason": "stop"}],
    ])
    monkeypatch.setattr(client._client, "chat", chat)
    model = client.bind(reasoning=name.startswith("deepseek-r1:"), format=schema)
    run = synthesis.SynthesisRun(library, None, 600, 80)
    stats = {"requests": 0}
    with caplog.at_level(logging.DEBUG, logger="archive_it"):
        answer = run.generate(
            model, synthesis.prompt_for("summarize", "Rent?", stage,
                                        [{"label": 7, "text": "Rent USD 1200."}]),
            {7}, 1800, stage=stage, batch=1, stats=stats, schema=schema,
        )
    assert answer == "Rent USD 1200. [7]"
    assert stats["requests"] == run.calls == 2
    assert [call.kwargs["options"]["num_predict"] for call in chat.call_args_list] == budgets
    expected = json.loads(json.dumps(schema))
    expected["properties"]["findings"]["items"]["properties"]["citations"]["items"] = {
        "type": "integer", "enum": [7],
    }
    assert all(call.kwargs["format"] == expected for call in chat.call_args_list)
    assert stats.get("reasoning_responses", 0) == (2 if name.startswith("deepseek-r1:") else 0)
    assert "SECRET" not in caplog.text and "SECRET" not in answer
    assert client.num_predict == 2048 and client.reasoning is True


@pytest.mark.skipif(os.getenv("RUN_OLLAMA_TESTS") != "1", reason="Opt-in local Ollama inference")
def test_live_deepseek_manual_lease_summary(tmp_path):
    from chatbot_tech_doc import get_llm

    source = tmp_path / "manual-lease.txt"
    source.write_text(
        "MANUAL TEST LEASE\n\n"
        "The landlord is Example Property Management.\n"
        "The landlord's mailing address is 123 Example Street, Springfield, IL 62704.\n\n"
        "The tenant pays monthly rent of USD 1200.\n"
        "Parking costs an additional USD 50 per month.\n"
        "The refundable security deposit is USD 500, payable once.\n\n"
        "The tenant pays electricity and internet charges.\n"
        "The landlord pays water charges.\n\n"
        "The lease starts on January 1, 2027 and ends on December 31, 2027.\n\n"
        "Administrative contact listing:\n"
        "Example Property Management. No mailing address is recorded in this contact listing."
    )
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    result = synthesis.synthesize(
        library, get_llm("deepseek-r1:8b"), "summarize",
        "summarize the rent, parking, deposit, utilities, and lease dates.",
        [identifier], resume=False,
    )
    answer = result.answer.lower()
    for fact in ("1200", "50", "500", "electricity", "internet", "water", "2027"):
        assert fact in answer, f"Missing {fact}: {result.answer}"
    assert "january" in answer or "2027-01-01" in answer
    assert "december" in answer or "2027-12-31" in answer
    assert "refundable" in answer and ("once" in answer or "one-time" in answer)
    assert result.coverage["all_extracted_text_processed"]
    assert result.coverage["model_requests"] == 1
    assert result.coverage["synthesis_strategy"] == "direct"
    assert synthesis.cited_labels(result.answer)


@pytest.mark.parametrize("question", [
    "What are the main points in the addendum 'Electric Vehicle Charging Stations'?",
    'Summarize the "Electric Vehicle Charging Stations" addendum.',
])
def test_named_addendum_summary_excludes_other_sections(documents, monkeypatch, question):
    library, ids = documents
    snapshot = library.snapshots(ids[:1])[0]
    pages = [
        "CONTENTS\nELECTRIC VEHICLE CHARGING STATIONS ADDENDUM\nOTHER ADDENDUM",
        "Property\nELECTRIC VEHICLE (“EV”) CHARGING STATIONS\nADDENDUM\n"
        "Charging costs $10.\nAVAILABILITY AND ACCESS\nResidents can enroll.",
        "Electric Vehicle Charging Stations Addendum\nSignature Details\nSigned.",
        "Property\nFREEZING WEATHER INSTRUCTIONS\nKeep heat on.",
    ]
    snapshot.extraction["segments"] = [
        {"text": text, "location": {"page": number}}
        for number, text in enumerate(pages, 1)
    ]
    monkeypatch.setattr(library, "snapshots", lambda _: [snapshot])
    model = Mock(side_effect=responding)
    result = synthesis.synthesize(library, RunnableLambda(model), "summarize", question, ids[:1])
    assert model.call_count == 1
    prompt = model.call_args.args[0].to_string()
    assert "Charging costs $10." in prompt and "Signature Details" in prompt
    assert "Keep heat on" not in prompt and "CONTENTS" not in prompt
    assert {r["location"]["page"] for r in result.evidence} == {2, 3}
    assert result.coverage["summary_scope"] == "named_section"
    assert not result.coverage["all_extracted_text_processed"]
    assert result.coverage["all_scoped_text_processed"]
    assert result.coverage["documents"][0]["characters_processed"] < sum(map(len, pages))


def test_named_section_requirements_return_verbatim_text_without_model_calls(documents):
    library, ids = documents
    source = Path(library.snapshots(ids[:1])[0].source_path)
    source.write_text(
        "# FREEZING WEATHER INSTRUCTIONS\n"
        "1. Keep the heat on at least 55 degrees.\n"
        "2. Leave the cabinet doors under sinks open.\n"
        "3. Drip all faucets during subfreezing weather.\n"
        "____________________ (Tenant) Date\n"
        "FREEZING WEATHER INSTRUCTIONS\nSignature Details\nSigner IP Address 192.0.2.1\n"
        "# NEXT SECTION\nUnrelated text.\n"
    )
    library.ingest(source)
    model = Mock()

    result = synthesis.synthesize(
        library, RunnableLambda(model), "summarize",
        'What are the requirements under the section "FREEZING WEATHER INSTRUCTIONS"?',
        ids[:1],
    )

    model.assert_not_called()
    assert result.coverage["synthesis_strategy"] == "source_excerpt"
    assert result.coverage["model_requests"] == 0
    assert result.coverage["summary_scope"] == "named_section"
    assert result.coverage["all_scoped_text_processed"]
    assert all(f"{number}." in result.answer for number in range(1, 4))
    assert "Signer IP Address" not in result.answer
    assert "NEXT SECTION" not in result.answer


def test_named_section_liability_returns_verbatim_text_without_model_calls(documents):
    library, ids = documents
    source = Path(library.snapshots(ids[:1])[0].source_path)
    source.write_text(
        "# MOLD ADDENDUM\n"
        "Tenant is liable for damage caused by the tenant's failure to report visible mold.\n"
        "Tenant must promptly notify management of suspected mold.\n"
        "____________________ (Tenant) Date\n"
        "# NEXT SECTION\nUnrelated text.\n"
    )
    library.ingest(source)
    model = Mock()

    result = synthesis.synthesize(
        library, RunnableLambda(model), "summarize",
        'What would a tenant be liable for under the section "MOLD ADDENDUM"?',
        ids[:1],
    )

    model.assert_not_called()
    assert result.coverage["synthesis_strategy"] == "source_excerpt"
    assert "Tenant is liable for damage caused by the tenant's failure to report visible mold." in result.answer
    assert "Tenant must promptly notify management of suspected mold." in result.answer
    assert "NEXT SECTION" not in result.answer
    assert "(Tenant) Date" not in result.answer


@pytest.mark.parametrize("body", [
    "RENT ADDENDUM\nRent monthly.",
    "EV ADDENDUM\nCharging terms.\nOTHER ADDENDUM\nRules.\nEV ADDENDUM\nMore terms.",
])
def test_named_scope_missing_or_ambiguous_never_runs_model(documents, monkeypatch, body):
    library, ids = documents
    snapshot = library.snapshots(ids[:1])[0]
    snapshot.extraction["segments"] = [{"text": body, "location": {"page": 1}}]
    monkeypatch.setattr(library, "snapshots", lambda _: [snapshot])
    model = Mock()
    with pytest.raises(DocumentQueryError, match="Named section is"):
        synthesis.synthesize(library, RunnableLambda(model), "summarize",
                             "Summarize the addendum 'EV'", ids[:1])
    model.assert_not_called()


def test_named_markdown_scope_preserves_nested_headings_and_offsets(documents, monkeypatch):
    library, ids = documents
    snapshot = library.snapshots(ids[:1])[0]
    text = "# Other\nUnrelated.\n# Charging\nTerms.\n## Fees\nPay $10.\n# Pets\nNo pets."
    snapshot.extraction["segments"] = [{"text": text, "location": {"line_start": 1}}]
    records = synthesis.records_for([snapshot])
    scoped = synthesis.section_records(records, [snapshot], "Charging")
    assert "".join(r["text"] for r in scoped) == "# Charging\nTerms.\n## Fees\nPay $10.\n"
    for record in scoped:
        location = record["location"]
        assert text[location["char_start"]:location["char_end"]] == record["text"]
    assert scoped[0]["location"]["line_start"] == 3


def test_short_summary_uses_original_sources_in_one_call(documents, tmp_path):
    library, ids = documents
    source = tmp_path / "lease-0.txt"
    source.write_text("Monthly rent $1200.\n\nThe lease starts on January 1, 2027.")
    library.ingest(source)
    prompts = []

    def respond(prompt):
        prompts.append(prompt.to_string())
        records = json.loads(prompt.to_messages()[-1].text.split("(JSON):\n", 1)[1])
        assert all("label" in record for record in records)
        assert all("document" not in record for record in records)
        assert "January 1, 2027" in records[1]["text"]
        return findings_message("Lease starts January 1, 2027.", [2])

    result = synthesis.synthesize(
        library, RunnableLambda(respond), "summarize", "Summarize rent and dates", ids[:1],
    )
    assert "Lease starts January 1, 2027. [2]" == result.answer
    assert [record["label"] for record in result.evidence] == [2]
    assert result.evidence[0]["document_id"] == ids[0]
    assert len(prompts) == 1
    assert result.coverage["synthesis_strategy"] == "direct"
    assert all(len(prompt.encode()) <= synthesis.MAX_PROMPT_BYTES for prompt in prompts)


@pytest.mark.parametrize("claim", [
    "The lease starts 2027-01-01.", "The lease starts January 1, 2027.",
    "The lease starts\nJanuary 1 2027.",
])
def test_summary_date_requires_the_cited_passage_not_just_any_supplied_source(claim):
    from document_answers import validate_cited_dates

    sources = {1: {"text": "Rent USD 1200."}, 3: {"text": "Starts 2027-01-01."}}
    with pytest.raises(SynthesisValidationError, match="date_not_in_cited_sources"):
        validate_cited_dates(claim + " [1]", sources)
    validate_cited_dates(claim + " [3]", sources)
    validate_cited_dates(claim + " [1] [3]", sources)


@pytest.mark.parametrize("source,claim", [
    ("Jul 1, 2026", "July 1, 2026"),
    ("Jul. 1 2026", "2026-07-01"),
    ("07/31/2026", "July 31, 2026"),
    ("31/07/2026", "2026-07-31"),
    ("07/01/2026", "7/1/2026"),
    ("31/07/26", "31/7/26"),
])
def test_date_notation_supported_only_by_cited_passage(source, claim):
    from document_answers import validate_cited_dates

    sources = {1: {"text": source}, 2: {"text": "No dates here."}}
    validate_cited_dates(claim + " [1]", sources)
    with pytest.raises(SynthesisValidationError, match="date_not_in_cited_sources"):
        validate_cited_dates(claim + " [2]", sources)


@pytest.mark.parametrize("source,claim", [
    ("07/01/2026", "July 1, 2026"),
    ("07/01/2026", "January 7, 2026"),
    ("07/01/26", "07/01/2026"),
    ("07/01/2026", "07/02/2026"),
    ("No dates here.", "07/01/2026"),
    ("Jul 1, 2026", "Jul 2, 2026"),
])
def test_date_validation_does_not_guess_or_accept_unsupported_dates(source, claim):
    from document_answers import validate_cited_dates

    with pytest.raises(SynthesisValidationError, match="date_not_in_cited_sources"):
        validate_cited_dates(claim + " [1]", {1: {"text": source}})


@pytest.mark.parametrize("text", ["2026-02-30", "02/30/2026", "Feb. 30, 2026"])
def test_invalid_calendar_dates_are_rejected(text):
    from document_answers import calendar_dates

    with pytest.raises(SynthesisValidationError, match="invalid_calendar_date"):
        calendar_dates(text)


@pytest.mark.parametrize("repair", [True, False])
def test_direct_summary_corrects_misplaced_date_citation_or_publishes_nothing(
    documents, tmp_path, monkeypatch, repair, caplog, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, ids = documents
    source = tmp_path / "lease-0.txt"
    source.write_text("Rent USD 1200.\n\nLease begins 2027-01-01 and ends 2027-12-31.")
    library.ingest(source)
    client = get_llm("deepseek-r1:8b")
    assert isinstance(client, ChatOllama)
    text = "Lease begins 2027-01-01 and ends 2027-12-31."
    chat = Mock(side_effect=[
        [{"model": client.model, "message": {"role": "assistant",
          "content": findings_message(text, [label]).text},
          "done": True, "done_reason": "stop"}]
        for label in (1, 2 if repair else 1)
    ])
    monkeypatch.setattr(client._client, "chat", chat)
    if repair:
        result = synthesis.synthesize(library, client, "summarize", "Lease dates?", ids[:1])
        assert result.answer == text + " [2]"
        assert result.coverage["model_requests"] == 2
        again = synthesis.synthesize(library, client, "summarize", "Lease dates?", ids[:1])
        assert again.coverage["model_requests"] == 0
    else:
        with pytest.raises(DocumentQueryError, match="date_not_in_cited_sources"):
            synthesis.synthesize(library, client, "summarize", "Lease dates?", ids[:1])
    assert chat.call_count == 2
    assert "date_not_in_cited_sources" in caplog.text
    with closing(library.connect()) as connection:
        assert connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0] == int(repair)


def test_date_validation_rejects_tampered_checkpoint(documents):
    library, _ = documents
    run = synthesis.SynthesisRun(library, "date-profile", 600, 80)
    sources = {1: {"text": "Rent USD 1200."}, 2: {"text": "Lease starts 2027-01-01."}}
    prompt = synthesis.prompt_for("summarize", "Dates?", "final", [
        {"label": label, "text": record["text"]} for label, record in sources.items()
    ])
    model = RunnableLambda(lambda _: findings_message("Starts 2027-01-01.", [2]))
    run.generate(model, prompt, {1, 2}, 1800, stage="final", batch=1,
                 stats={"requests": 0}, date_sources=sources)
    with closing(library.connect()) as connection, connection:
        connection.execute("UPDATE synthesis_checkpoints SET text='Starts 2027-01-01. [1]'")
    with pytest.raises(DocumentQueryError, match="checkpoint is invalid.*date_not_in_cited_sources"):
        run.generate(model, prompt, {1, 2}, 1800, stage="final", batch=1,
                     stats={"requests": 0}, date_sources=sources)


@pytest.mark.parametrize("text", ["Bounded terms. ", "Unicode terms: \u20ac \u65e5\u672c\u8a9e. "])
@pytest.mark.parametrize("extra_bytes,strategy", [(0, "direct"), (-1, "hierarchical")])
def test_direct_summary_threshold_counts_utf8_and_reserves_retry_space(
    documents, tmp_path, monkeypatch, text, extra_bytes, strategy,
):
    library, ids = documents
    source = tmp_path / "lease-0.txt"
    source.write_text(text * 10)
    library.ingest(source)
    question = "Summarize terms"
    records = synthesis.records_for(library.snapshots(ids[:1]))
    inputs = [{key: record[key] for key in ("label", "location", "text")}
              | {"document": record["document_id"]} for record in records]
    final_stage = ("Produce the requested summary. Cite passage label IDs, never document aliases. "
                   "At most 4000 characters.")
    size = len(synthesis.prompt_for("summarize", question, final_stage, inputs).to_string().encode())
    monkeypatch.setattr(synthesis, "MAX_PROMPT_BYTES", size + synthesis.RETRY_RESERVE_BYTES + extra_bytes)
    model = Mock(side_effect=responding)
    result = synthesis.synthesize(library, RunnableLambda(model), "summarize", question, ids[:1])
    assert result.coverage["synthesis_strategy"] == strategy
    assert model.call_count == (1 if strategy == "direct" else 2)
    first = model.call_args_list[0].args[0]
    supplied = json.loads(first.to_messages()[-1].text.split("(JSON):\n", 1)[1])
    assert "".join(record["text"] for record in supplied) == text * 10
    assert all(len(call.args[0].to_string().encode()) <=
               synthesis.MAX_PROMPT_BYTES - synthesis.RETRY_RESERVE_BYTES
               for call in model.call_args_list)


def test_direct_summary_no_evidence_keeps_per_document_notices(documents):
    library, ids = documents
    model = Mock(return_value=AIMessage(content='{"status":"no_relevant_evidence","findings":[]}'))
    result = synthesis.synthesize(library, RunnableLambda(model), "summarize", "Pool rules", ids)
    assert model.call_count == 1
    assert result.answer.count("not proof of absence") == 2
    assert result.coverage["no_relevant_input_batches"] == 2
    assert set(result.coverage["no_relevant_document_ids"]) == set(ids)
    assert {record["document_id"] for record in result.evidence} == set(ids)


def test_direct_summary_must_cite_each_selected_document(documents):
    library, ids = documents
    model = Mock(return_value=findings_message("Rent", [1]))
    with pytest.raises(DocumentQueryError, match="selected document"):
        synthesis.synthesize(library, RunnableLambda(model), "summarize", "Rent", ids)
    assert model.call_count == 1


def test_direct_summary_cancellation_persists_no_partial_checkpoint(
    documents, monkeypatch, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, ids = documents
    model = get_llm("deepseek-r1:8b")
    assert isinstance(model, ChatOllama)
    chat = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(model._client, "chat", chat)
    with pytest.raises(KeyboardInterrupt):
        synthesis.synthesize(library, model, "summarize", "Rent", ids[:1])
    assert chat.call_count == 1
    with closing(library.connect()) as connection:
        assert connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0] == 0


def test_direct_summary_retry_obeys_invocation_budget(documents):
    library, ids = documents
    model = Mock(return_value=findings_message("Invalid", [999]))
    with pytest.raises(DocumentQueryError, match="budget reached"):
        synthesis.synthesize(library, RunnableLambda(model), "summarize", "Rent", ids[:1], max_calls=1)
    assert model.call_count == 1


@pytest.mark.parametrize("configured_budget", [2048, 8192, 16384])
@pytest.mark.parametrize("reason", ["length", "stop"])
def test_deepseek_summary_final_retry_keeps_larger_budget_for_all_validation_failures(
    documents, monkeypatch, configured_budget, reason, caplog, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, ids = documents
    client = get_llm("deepseek-r1:8b").model_copy(update={"num_predict": configured_budget})
    assert isinstance(client, ChatOllama)

    def response(content, done="stop"):
        return [{"model": client.model, "message": {
            "role": "assistant", "content": content, "thinking": "SECRET reasoning",
        }, "done": True, "done_reason": done}]

    chat = Mock(side_effect=[
        response("{}", reason),
        response(findings_message("Rent USD 1200.", [1]).text),
    ])
    monkeypatch.setattr(client._client, "chat", chat)
    result = synthesis.synthesize(library, client, "summarize", "Rent?", ids[:1])
    expected_retry = max(configured_budget, 4096)
    assert [call.kwargs["options"]["num_predict"] for call in chat.call_args_list] == [
        configured_budget, expected_retry,
    ]
    assert all(call.kwargs["think"] is True for call in chat.call_args_list)
    assert result.coverage["model_reasoning_responses"] == 2
    assert (result.coverage["model"], result.coverage["thinking"]) == ("deepseek-r1:8b", "on")
    assert "SECRET" not in result.answer and "SECRET" not in caplog.text
    assert client.num_predict == configured_budget


def test_deepseek_repeated_direct_truncation_persists_no_checkpoint(
    documents, monkeypatch, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm

    library, ids = documents
    client = get_llm("deepseek-r1:8b")
    assert isinstance(client, ChatOllama)
    chat = Mock(side_effect=[
        *[[{"model": client.model, "message": {"role": "assistant", "content": ""},
            "done": True, "done_reason": "length"}]] * 2,
    ])
    monkeypatch.setattr(client._client, "chat", chat)
    with pytest.raises(DocumentQueryError, match="stage=final.*truncated_output.*one corrective retry"):
        synthesis.synthesize(library, client, "summarize", "Rent?", ids[:1])
    assert [call.kwargs["options"]["num_predict"] for call in chat.call_args_list] == [2048, 4096]
    with closing(library.connect()) as connection:
        assert connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0] == 0


def test_enumeration_does_not_use_summary_output_limit(documents, monkeypatch):
    library, ids = documents
    original_records = synthesis.records_for(library.snapshots(ids[:1]))
    records = [
        dict(original_records[0], label=index, text=f"Amenity {index}")
        for index in range(1, 17)
    ]
    monkeypatch.setattr(synthesis, "records_for", lambda _, **kwargs: records)
    monkeypatch.setattr(
        synthesis, "pack", lambda records, *_: [[record] for record in records],
    )

    def respond(prompt):
        record = json.loads(prompt.to_messages()[-1].content.split("(JSON):\n", 1)[1])[0]
        return inventory_message([record], [
            f"Item {record['label']}-{index}: " + "x" * 120 for index in range(8)
        ])

    result = synthesis.synthesize(
        library, RunnableLambda(respond), "enumerate", "List all items", ids[:1],
    )
    assert synthesis.MAX_ANSWER_CHARS < len(result.answer) < synthesis.MAX_ENUMERATION_ANSWER_CHARS
    assert result.coverage["all_extracted_text_processed"]
    monkeypatch.setattr(synthesis, "MAX_ENUMERATION_ANSWER_CHARS", 100)
    with pytest.raises(DocumentQueryError, match="output budget"):
        synthesis.synthesize(
            library, RunnableLambda(respond), "enumerate", "List all items", ids[:1],
        )


def test_long_unicode_input_processed_once_and_end_included(documents, tmp_path):
    library, _ = documents
    text = "Lease € 日本語 terms. " * 1300 + "FINAL DEADLINE 2030-01-01"
    source = tmp_path / "long.txt"
    source.write_text(text)
    identifier = library.ingest(source)
    def verbose_notes(prompt):
        response = responding(prompt)
        data = json.loads(response.text)
        data["findings"][0]["text"] = "Relevant terms and unresolved exceptions. " * 7
        data["findings"].append(dict(data["findings"][0]))
        return AIMessage(content=json.dumps(data))
    model = Mock(side_effect=verbose_notes)
    result = synthesis.synthesize(library, RunnableLambda(model), "summarize", "Summarize", [identifier])
    seen = []
    for call in model.call_args_list:
        content = call.args[0].to_messages()[-1].content
        assert len(call.args[0].to_string().encode()) <= synthesis.MAX_PROMPT_BYTES
        records = json.loads(content.split("(JSON):\n", 1)[1])
        seen.extend(record["text"] for record in records if "label" in record)
    assert "".join(seen) == text
    assert result.coverage["reduction_levels"] > 0
    assert result.coverage["documents"][0]["characters_processed"] == len(text)


@pytest.mark.parametrize("operation,selected,reason", [
    ("summarize", None, "explicitly"), ("compare", [0], "2 to 4"),
])
def test_scope_gates_before_model(documents, operation, selected, reason):
    library, ids = documents
    model = Mock()
    with pytest.raises(DocumentQueryError, match=reason):
        synthesis.synthesize(library, RunnableLambda(model), operation, "Request",
                             [ids[i] for i in selected] if selected else None)
    model.assert_not_called()


@pytest.mark.parametrize("response", [
    AIMessage(content="No citations"), AIMessage(content="Wrong [999]"),
    AIMessage(content="Partial [1]", response_metadata={"done_reason": "length"}),
    AIMessage(content="x" * 1801 + "[1]"), "not a message",
])
def test_invalid_model_outputs_never_publish(documents, response):
    library, ids = documents
    with pytest.raises(DocumentQueryError):
        synthesis.synthesize(library, RunnableLambda(lambda _: response), "summarize",
                             "Summarize", ids[:1])


def test_cross_batch_citation_rejected(documents):
    library, ids = documents
    model = Mock(side_effect=[findings_message("Terms", [1]),
                              findings_message("Wrong", [1]), findings_message("Wrong", [1])])
    with pytest.raises(DocumentQueryError, match="citations_outside_batch"):
        synthesis.synthesize(library, RunnableLambda(model), "compare", "Compare", ids)


def test_final_must_cite_every_selected_document(documents):
    library, ids = documents
    calls = 0
    def respond(prompt):
        nonlocal calls
        calls += 1
        return findings_message("Only one", [1]) if calls == 3 else responding(prompt)
    with pytest.raises(DocumentQueryError, match="selected document"):
        synthesis.synthesize(library, RunnableLambda(respond), "compare", "Compare", ids)


def test_input_limits_preflight_without_model(documents, monkeypatch):
    library, ids = documents
    monkeypatch.setattr(synthesis, "MAX_BATCHES", 1)
    model = Mock()
    with pytest.raises(DocumentQueryError, match="input batches"):
        synthesis.synthesize(library, RunnableLambda(model), "compare", "Compare", ids)
    model.assert_not_called()


def test_nonshrinking_notes_fail_instead_of_dropping_input(documents, monkeypatch):
    library, ids = documents
    original = synthesis.pack
    def separate_notes(records, operation, question, stage):
        if records and "label" not in records[0]:
            return [[record] for record in records]
        return original(records, operation, question, stage)
    monkeypatch.setattr(synthesis, "pack", separate_notes)
    with pytest.raises(DocumentQueryError, match="without losing coverage"):
        synthesis.synthesize(library, RunnableLambda(responding), "compare", "Compare", ids)


@pytest.mark.parametrize("final_failure", [None, "invalid", "oversized"])
def test_split_reduction_fixed_point_summarizes_all_notes_in_sections(
        documents, monkeypatch, final_failure):
    library, ids = documents
    original = synthesis.records_for(library.snapshots(ids[:1]))[0]
    records = [{**original, "label": number, "text": "source " + "x" * 1600}
               for number in range(1, 5)]
    monkeypatch.setattr(synthesis, "records_for", lambda _: records)

    def pack(items, operation, question, stage, *, medical=False):
        size = 1 if stage.startswith("Read every") else 2
        return [items[index:index + size] for index in range(0, len(items), size)]

    monkeypatch.setattr(synthesis, "pack", pack)
    reduction_calls = []
    final_groups = []

    def generate(run, model, prompt, allowed, max_chars, *, stage, stats, **kwargs):
        supplied = json.loads(prompt.to_messages()[-1].text.split("(JSON):\n", 1)[1])
        stats["last_no_relevant"] = 0
        if stage == "input":
            label = supplied[0]["label"]
            return f"Note {label} [{label}]"
        if stage == "final":
            final_groups.append(supplied)
            if final_failure == "invalid" and len(final_groups) == 2:
                raise synthesis.SynthesisRetryError("invalid final section")
            if final_failure == "oversized":
                return "x" * synthesis.MAX_ANSWER_CHARS + " [1]"
            return "\n".join(finding["text"] + " " + " ".join(
                f"[{label}]" for label in finding["citations"])
                for note in supplied for finding in note["findings"])
        reduction_calls.append(stage)
        if len(supplied) > 1:
            try:
                raise SynthesisValidationError("invalid_schema")
            except SynthesisValidationError as error:
                raise synthesis.SynthesisRetryError("invalid response") from error
        finding = supplied[0]["findings"][0]
        return finding["text"] + " " + " ".join(f"[{label}]" for label in finding["citations"])

    monkeypatch.setattr(synthesis.SynthesisRun, "generate", generate)
    if final_failure:
        expected = "invalid final section" if final_failure == "invalid" else "exceeds the answer size limit"
        with pytest.raises(DocumentQueryError, match=expected):
            synthesis.synthesize(library, RunnableLambda(responding), "summarize", "Terms", ids[:1])
        assert len(final_groups) == 2
        return
    result = synthesis.synthesize(library, RunnableLambda(responding), "summarize", "Terms", ids[:1])
    assert reduction_calls == ["reduce_1"] * 6
    assert len(final_groups) == 2
    assert all(f"Note {label} [{label}]" in result.answer for label in range(1, 5))
    assert result.coverage["synthesis_strategy"] == "segmented"
    assert result.answer.startswith("Summary generated in sections")


def test_oversized_prompt_fails_before_generation(documents, monkeypatch):
    library, ids = documents
    monkeypatch.setattr(synthesis, "MAX_PROMPT_BYTES", 100)
    model = Mock()
    with pytest.raises(DocumentQueryError, match="prompt budget"):
        synthesis.synthesize(library, RunnableLambda(model), "summarize", "Summarize", ids[:1])
    model.assert_not_called()


@pytest.mark.parametrize("operation", ["summarize", "compare"])
def test_direct_cli_routes_without_index(documents, tmp_path, monkeypatch, capsys, operation):
    import document_library
    import chatbot_tech_doc

    library, ids = documents
    config = tmp_path / "logging.json"
    config.write_text(json.dumps({
        "level": "DEBUG", "file": "synthesis.log", "max_bytes": 100000, "retained_files": 5,
    }))
    monkeypatch.setattr(chatbot_tech_doc, "get_llm", lambda _: RunnableLambda(responding))
    arguments = ["document_library.py", "--database", str(library.database),
                 "--log-config", str(config), operation, "Summarize or compare terms", "--format", "csv"]
    for identifier in ids:
        arguments.extend(["--document", identifier])
    monkeypatch.setattr("sys.argv", arguments)
    from app_logging import LOGGER
    previous, level = LOGGER.handlers[:], LOGGER.level
    try:
        assert document_library.main() == 0
        output = capsys.readouterr()
        assert output.out.startswith("Type,Content")
        assert "all_extracted_text_processed" in output.out
        assert not output.err
        log_text = (tmp_path / "synthesis.log").read_text()
        assert ("Synthesis progress stage=final completed=0 total=1" if operation == "summarize"
                else "Synthesis progress stage=input completed=0 total=2") in log_text
        assert "Synthesis progress stage=completed completed=1 total=1" in log_text
    finally:
        for handler in LOGGER.handlers:
            if handler not in previous:
                handler.close()
        LOGGER.handlers = previous
        LOGGER.setLevel(level)


def test_quality_and_failed_latest_attempt_retained(documents, tmp_path):
    library, ids = documents
    source = tmp_path / "lease-0.txt"
    source.write_bytes(b"\xff")
    with pytest.raises(ValueError):
        library.ingest(source)
    result = synthesis.synthesize(library, RunnableLambda(responding), "summarize", "Summarize", ids[:1])
    assert result.coverage["documents"][0]["latest_attempt_status"] == "failed"
    assert result.evidence[0]["latest_attempt_status"] == "failed"


def test_document_changes_during_generation_fail(documents, tmp_path):
    library, ids = documents
    def respond(prompt):
        source = tmp_path / "lease-0.txt"
        source.write_text("New terms")
        library.ingest(source)
        return responding(prompt)
    with pytest.raises(DocumentQueryError, match="changed during"):
        synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Summarize", ids[:1])


def test_logs_exclude_contents_and_paths(documents, caplog):
    library, ids = documents
    with caplog.at_level(logging.DEBUG, logger="archive_it"):
        synthesis.synthesize(library, RunnableLambda(responding), "summarize", "SECRET request", ids[:1])
    assert "Whole document synthesis completed" in caplog.text
    assert "SECRET" not in caplog.text and "Monthly rent" not in caplog.text
    assert "lease-0.txt" not in caplog.text


def test_no_relevant_evidence_is_explicit_and_still_covers_documents(documents):
    library, ids = documents
    model = RunnableLambda(lambda _: AIMessage(content=json.dumps({
        "status": "no_relevant_evidence", "findings": [],
    })))
    result = synthesis.synthesize(library, model, "compare", "Compare swimming pools", ids)
    assert "No relevant evidence identified in the processed evidence" in result.answer
    assert "not proof of absence" in result.answer
    assert {record["document_id"] for record in result.evidence} == set(ids)
    assert result.coverage["all_extracted_text_processed"]
    assert result.coverage["no_relevant_results"] == 2
    assert result.coverage["model_requests"] == 2
    assert result.coverage["no_relevant_input_batches"] == 2


def test_final_cannot_discard_known_relevant_notes(documents):
    library, ids = documents
    calls = 0
    def respond(prompt):
        nonlocal calls
        calls += 1
        if calls > 2:
            return AIMessage(content='{"status":"no_relevant_evidence","findings":[]}')
        return responding(prompt)
    with pytest.raises(DocumentQueryError, match="relevant_notes_discarded"):
        synthesis.synthesize(library, RunnableLambda(respond), "compare", "Compare", ids)
    assert calls == 4


@pytest.mark.parametrize("seconds,calls", [(0, 80), (float("nan"), 80), (10, 0), (10, 1.5)])
def test_invalid_synthesis_budgets(documents, seconds, calls):
    library, _ = documents
    with pytest.raises(DocumentQueryError, match="budgets"):
        synthesis.SynthesisRun(library, None, seconds, calls)


def test_call_budget_counts_retries(documents):
    library, _ = documents
    run = synthesis.SynthesisRun(library, "test-profile", 600, 1)
    model = Mock(return_value=findings_message("Wrong", [999]))
    prompt = synthesis.prompt_for("summarize", "Summarize", "input", [{"label": 1, "text": "Terms"}])
    with pytest.raises(DocumentQueryError, match="budget reached"):
        run.generate(RunnableLambda(model), prompt, {1}, 1800,
                     stage="input", batch=1, stats={"requests": 0})
    assert model.call_count == 1


def test_elapsed_budget_checks_before_request(documents, monkeypatch):
    library, _ = documents
    monkeypatch.setattr(synthesis, "monotonic", Mock(side_effect=[10, 610]))
    run = synthesis.SynthesisRun(library, None, 600, 80)
    with pytest.raises(DocumentQueryError, match="budget reached"):
        run.before_call()
    assert run.calls == 0


def test_checkpoint_reopens_and_invalidates_by_prompt_or_profile(documents):
    library, _ = documents
    prompt = synthesis.prompt_for("summarize", "Terms", "input", [{"label": 7, "text": "SECRET terms"}])
    model = Mock(return_value=findings_message("SECRET note", [7]))
    first = synthesis.SynthesisRun(library, "model-profile", 600, 80)
    text = first.generate(RunnableLambda(model), prompt, {7}, 1800,
                          stage="input", batch=1, stats={"requests": 0})
    reopened = DocumentLibrary(library.database)
    resumed = synthesis.SynthesisRun(reopened, "model-profile", 600, 80)
    stats = {"requests": 0}
    assert resumed.generate(RunnableLambda(model), prompt, {7}, 1800,
                            stage="input", batch=1, stats=stats) == text
    assert stats["requests"] == 0 and resumed.reused == 1
    assert model.call_count == 1
    changed = synthesis.SynthesisRun(reopened, "different-model", 600, 80)
    changed.generate(RunnableLambda(model), prompt, {7}, 1800,
                     stage="input", batch=1, stats={"requests": 0})
    assert model.call_count == 2
    new_prompt = synthesis.prompt_for("summarize", "Different request", "input",
                                     [{"label": 7, "text": "SECRET terms"}])
    resumed.generate(RunnableLambda(model), new_prompt, {7}, 1800,
                     stage="input", batch=1, stats={"requests": 0})
    assert model.call_count == 3


def test_cancelled_call_retains_only_completed_checkpoints_and_reports_safe_progress(documents, capsys):
    from document_progress import OperationProgress

    library, _ = documents
    prompt = synthesis.prompt_for("summarize", "SECRET question", "input",
                                  [{"label": 7, "text": "SECRET terms"}])
    interrupted_prompt = synthesis.prompt_for("summarize", "Another SECRET question", "input",
                                              [{"label": 7, "text": "SECRET terms"}])
    run = synthesis.SynthesisRun(library, "model-profile", 600, 80)
    model = Mock(side_effect=[findings_message("SECRET note", [7]), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        with OperationProgress("summarize", "test-model", interval=60):
            run.generate(RunnableLambda(model), prompt, {7}, 1800,
                         stage="input", batch=1, stats={"requests": 0})
            run.progress("input", 1, 2)
            run.generate(RunnableLambda(model), interrupted_prompt, {7}, 1800,
                         stage="input", batch=2, stats={"requests": 1})
    with closing(library.connect()) as connection:
        assert connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0] == 1
    resumed = synthesis.SynthesisRun(DocumentLibrary(library.database), "model-profile", 600, 80)
    resumed.generate(RunnableLambda(model), prompt, {7}, 1800,
                     stage="input", batch=1, stats={"requests": 0})
    assert model.call_count == 2 and resumed.reused == 1
    output = capsys.readouterr().err
    assert "1/2 batches" in output and "request 2" in output and "cancelled" in output
    assert "SECRET" not in output


def test_invalid_checkpoint_is_explicit(documents):
    library, _ = documents
    run = synthesis.SynthesisRun(library, "profile", 600, 80)
    prompt = synthesis.prompt_for("summarize", "Terms", "input", [{"label": 1, "text": "Terms"}])
    run.generate(RunnableLambda(lambda _: findings_message("Terms", [1])),
                 prompt, {1}, 1800, stage="input", batch=1, stats={"requests": 0})
    with library.connect() as connection:
        connection.execute("UPDATE synthesis_checkpoints SET text='Wrong [999]'")
    with pytest.raises(DocumentQueryError, match="checkpoint is invalid"):
        run.generate(RunnableLambda(responding), prompt, {1}, 1800,
                     stage="input", batch=1, stats={"requests": 0})


def test_invalid_activity_checkpoint_is_regenerated(documents):
    library, _ = documents
    run = synthesis.SynthesisRun(library, "profile", 600, 80)
    prompt = synthesis.prompt_for(
        "timeline", "List scheduled activities", "input",
        [{"label": 1, "text": "Stop smoking 30 days before surgery."}],
    )
    schema = synthesis.activity_schema({
        1: {"activity_quote_options": [{"quote_id": 1}]},
    })
    valid = {
        "status": "findings",
        "findings": [{"timing": "30 days before", "activity": "Stop smoking", "quote_id": 1}],
    }

    def parse_activity(text):
        response = json.loads(text)
        if response["findings"] and response["findings"][0]["timing"] == "invalid":
            raise SynthesisValidationError("invalid_activity_timing")
        return text

    model = Mock(return_value=AIMessage(content=json.dumps(valid)))
    run.generate(
        RunnableLambda(model), prompt, {1}, 1800, stage="timeline", batch=1,
        stats={"requests": 0}, schema=schema, response_parser=parse_activity,
    )
    with library.connect() as connection:
        connection.execute(
            "UPDATE synthesis_checkpoints SET text=?",
            (json.dumps({
                "status": "findings",
                "findings": [{
                    "timing": "invalid", "activity": "Stop smoking", "quote_id": 1,
                }],
            }),),
        )

    stats = {"requests": 0}
    result = run.generate(
        RunnableLambda(model), prompt, {1}, 1800, stage="timeline", batch=1,
        stats=stats, schema=schema, response_parser=parse_activity,
    )

    assert json.loads(result) == valid
    assert stats["requests"] == 1
    assert run.reused == 0
    assert model.call_count == 2


def test_legacy_oversized_checkpoint_is_regenerated(documents):
    library, _ = documents
    run = synthesis.SynthesisRun(library, "profile", 600, 80)
    prompt = synthesis.prompt_for("summarize", "Terms", "input", [{"label": 1, "text": "Terms"}])
    model = Mock(return_value=findings_message("Terms", [1]))
    run.generate(RunnableLambda(model), prompt, {1}, 1800,
                 stage="input", batch=1, stats={"requests": 0})
    with library.connect() as connection:
        connection.execute("UPDATE synthesis_checkpoints SET text=?", ("x" * 1201 + " [1]",))
    stats = {"requests": 0}
    assert run.generate(RunnableLambda(model), prompt, {1}, 1800,
                        stage="input", batch=1, stats=stats) == "Terms [1]"
    assert stats["requests"] == 1 and run.reused == 0


def test_legacy_checkpoint_reused_after_finding_limit_increase(documents, monkeypatch):
    library, _ = documents
    run = synthesis.SynthesisRun(library, "profile", 600, 80)
    prompt = synthesis.prompt_for("summarize", "Terms", "input", [{"label": 1, "text": "Terms"}])
    model = Mock(return_value=findings_message("Terms", [1]))
    text_schema = synthesis.OUTPUT_SCHEMA["properties"]["findings"]["items"]["properties"]["text"]
    monkeypatch.setitem(text_schema, "maxLength", 350)
    run.generate(RunnableLambda(model), prompt, {1}, 1800,
                 stage="input", batch=1, stats={"requests": 0})
    with library.connect() as connection:
        connection.execute("UPDATE synthesis_checkpoints SET text=?", ("x" * 500 + " [1]",))
    monkeypatch.setitem(text_schema, "maxLength", 1200)
    stats = {"requests": 0}
    assert run.generate(RunnableLambda(model), prompt, {1}, 1800,
                        stage="input", batch=1, stats=stats) == "x" * 500 + " [1]"
    assert stats["requests"] == 0 and run.reused == 1


def test_real_client_direct_resume_and_version_change(
    documents, tmp_path, monkeypatch, sync_ollama_transport,
):
    from chatbot_tech_doc import get_llm
    from langchain_ollama import ChatOllama
    library, ids = documents
    client = get_llm("qwen3.5:4b")
    assert isinstance(client, ChatOllama)
    chat = Mock(side_effect=lambda **kwargs: iter([{
        "model": "qwen3.5:4b", "message": {
            "role": "assistant", "content": findings_message("Terms", [1]).text,
        }, "done": True, "done_reason": "stop",
    }]))
    monkeypatch.setattr(client._client, "chat", chat)
    first = synthesis.synthesize(library, client, "summarize", "Terms", ids[:1], max_calls=1)
    assert first.coverage["model_requests"] == 1
    assert chat.call_count == 1
    result = synthesis.synthesize(DocumentLibrary(library.database), client, "summarize", "Terms",
                                  ids[:1], max_calls=1)
    assert result.coverage["model_requests"] == 0
    assert result.coverage["reused_checkpoints"] == 1
    again = synthesis.synthesize(library, client, "summarize", "Terms", ids[:1])
    assert again.coverage["model_requests"] == 0 and again.coverage["reused_checkpoints"] == 1
    (tmp_path / "lease-0.txt").write_text("Changed rent")
    library.ingest(tmp_path / "lease-0.txt")
    changed = synthesis.synthesize(library, client, "summarize", "Terms", ids[:1])
    assert changed.coverage["reused_checkpoints"] == 0
    assert changed.coverage["model_requests"] == 1


def test_irrelevant_batches_never_enter_reduction(documents, tmp_path):
    library, _ = documents
    path = tmp_path / "many.txt"
    path.write_text("Unrelated text " * 3000)
    identifier = library.ingest(path)
    calls = []
    def respond(prompt):
        records = json.loads(prompt.to_messages()[-1].content.split("(JSON):\n", 1)[1])
        calls.append(records)
        assert all("label" in record for record in records)
        return AIMessage(content='{"status":"no_relevant_evidence","findings":[]}')
    result = synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Rent", [identifier])
    assert result.coverage["model_requests"] == result.coverage["input_batches"] == len(calls)
    assert result.coverage["reduction_levels"] == 0


def test_compact_prompt_measurable_batch_capacity():
    records = [{"label": index + 1, "document": "d" * 64,
                "location": {"page": index + 1}, "text": "x" * 1400} for index in range(119)]
    batches = synthesis.pack(records, "summarize", "Summarize rent",
                             "Read every supplied passage. Produce cited notes, at most 900 characters.")
    assert len(batches) <= 40
    assert [r for batch in batches for r in batch] == records
    assert all(len(synthesis.prompt_for("summarize", "Summarize rent",
               "Read every supplied passage. Produce cited notes, at most 900 characters.",
               batch).to_string().encode()) + synthesis.RETRY_RESERVE_BYTES
               <= synthesis.MAX_PROMPT_BYTES for batch in batches)


def test_no_findings_document_preserved_without_reducing_its_notices(documents):
    library, ids = documents
    calls = 0
    def respond(prompt):
        nonlocal calls
        calls += 1
        if calls == 2:
            return AIMessage(content='{"status":"no_relevant_evidence","findings":[]}')
        return responding(prompt)
    result = synthesis.synthesize(library, RunnableLambda(respond), "compare", "Compare rent", ids)
    assert calls == 3
    assert len(result.coverage["no_relevant_document_ids"]) == 1
    assert {record["document_id"] for record in result.evidence} == set(ids)
    assert "not proof of absence" in result.answer


def test_no_resume_bypasses_persistent_checkpoints(documents, monkeypatch, sync_ollama_transport):
    from chatbot_tech_doc import get_llm
    from langchain_ollama import ChatOllama
    library, ids = documents
    model = get_llm("qwen3.5:4b")
    assert isinstance(model, ChatOllama)
    chat = Mock(side_effect=lambda **kwargs: iter([{
        "model": "qwen3.5:4b", "message": {
            "role": "assistant", "content": findings_message("Terms", [1]).text,
        }, "done": True, "done_reason": "stop",
    }]))
    monkeypatch.setattr(model._client, "chat", chat)
    synthesis.synthesize(library, model, "summarize", "Terms", ids[:1])
    with library.connect() as connection:
        before = connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0]
    second = synthesis.synthesize(library, model, "summarize", "Terms", ids[:1], resume=False)
    with library.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0] == before
    assert before > 0
    assert second.coverage["model_requests"] == 1
    assert second.coverage["reused_checkpoints"] == 0
    assert chat.call_count == 2


@pytest.mark.parametrize("value,reason", [
    ({"status": "findings", "findings": [{"text": "Rent", "citations": []}]}, "missing_citations"),
    ({"status": "findings", "findings": [{"text": "Rent", "citations": [True]}]},
     "citations_outside_batch"),
    ({"status": "findings", "findings": [{"text": "Rent [1]", "citations": [1]}]},
     "invalid_finding_text"),
    ({"status": "no_relevant_evidence", "findings": [{"text": "Rent", "citations": [1]}]},
     "inconsistent_no_relevant_evidence"),
    ({"status": "findings", "findings": []}, "missing_findings"),
])
def test_structured_validation_exact_reasons(value, reason):
    with pytest.raises(SynthesisValidationError, match=reason):
        parse_findings(json.dumps(value), {1}, 1800)


def test_one_corrective_retry_preserves_budget_and_counts(documents, caplog):
    library, ids = documents
    calls = []
    def respond(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return findings_message("SECRET rejected text", [999])
        return responding(prompt)
    with caplog.at_level(logging.DEBUG, logger="archive_it"):
        result = synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Summarize", ids[:1])
    assert len(calls) == 2
    assert result.coverage["model_requests"] == 2
    assert "Corrective retry" in calls[1].to_string()
    assert "SECRET" not in calls[1].to_string() and "SECRET" not in caplog.text
    assert "stage=final batch=1 attempt=1 reason=citations_outside_batch" in caplog.text
    assert all(len(prompt.to_string().encode()) <= synthesis.MAX_PROMPT_BYTES for prompt in calls)


def test_retry_exhaustion_does_not_weaken_validation(documents, caplog):
    library, ids = documents
    model = Mock(return_value=findings_message("Unsupported", [999]))
    with caplog.at_level(logging.WARNING, logger="archive_it"):
        with pytest.raises(DocumentQueryError, match="after one corrective retry"):
            synthesis.synthesize(library, RunnableLambda(model), "summarize", "Summarize", ids[:1])
    assert model.call_count == 2
    assert "stage=final batch=1 attempt=2 reason=citations_outside_batch" in caplog.text


def test_schema_retry_reports_count_and_null_citations(documents):
    library, _ = documents
    prompts = []

    def respond(prompt):
        prompts.append(prompt.to_string())
        return AIMessage(content=json.dumps({
            "status": "findings",
            "findings": [{"text": "SECRET", "citations": None} for _ in range(4)],
        }))

    with pytest.raises(DocumentQueryError, match="after one corrective retry"):
        synthesis.SynthesisRun(library, None, 600, 80).generate(
            RunnableLambda(respond),
            synthesis.prompt_for("summarize", "Terms", "input", [
                {"label": 1, "text": "Rent payable monthly."},
            ]),
            {1}, 1800, stage="input", batch=1, stats={"requests": 0},
        )
    assert len(prompts) == 2
    assert "Returned 4 findings; maximum 3." in prompts[1]
    assert "4 findings lack nonempty citation arrays" in prompts[1]
    assert "never invent citations" in prompts[1]
    assert "SECRET" not in prompts[1]


@pytest.mark.parametrize("single_fails", [False, True])
@pytest.mark.parametrize("failure", ["missing_citations", "truncated_output", "invalid_json"])
def test_notes_split_after_schema_retry_and_fail_closed(
    documents, monkeypatch, caplog, single_fails, failure,
):
    library, ids = documents
    original = synthesis.records_for(library.snapshots(ids))
    records = [
        {**original[0], "label": label, "text": f"Monthly rent payment number {label}."}
        for label in range(1, 4)
    ] + [{**original[1], "label": 4}]
    monkeypatch.setattr(synthesis, "records_for", lambda _: records)
    calls = []

    def respond(prompt):
        supplied = json.loads(prompt.to_messages()[-1].text.split("(JSON):\n", 1)[1])
        calls.append(supplied)
        if "label" in supplied[0] and (len(supplied) > 1 or single_fails):
            if failure == "truncated_output":
                return AIMessage(content="", response_metadata={"done_reason": "length"})
            if failure == "invalid_json":
                return AIMessage(content="{invalid")
            return AIMessage(content=json.dumps({
                "status": "findings",
                "findings": [{"text": "Unsupported", "citations": None}],
            }))
        return responding(prompt)

    model = RunnableLambda(respond)
    if single_fails:
        with pytest.raises(DocumentQueryError, match="after one corrective retry"):
            synthesis.synthesize(library, model, "compare", "Compare rent", ids)
        assert len(calls) == (3 if failure == "truncated_output" else 4)
    else:
        result = synthesis.synthesize(library, model, "compare", "Compare rent", ids)
        assert result.coverage["all_extracted_text_processed"]
        assert result.coverage["model_requests"] == len(calls)
        assert all(f"[{label}]" in result.answer for label in range(1, 5))
    assert "batch split after validation failure" in caplog.text


@pytest.mark.parametrize("active_stream", [False, True])
def test_synthesis_deadline_cancels_active_or_stalled_http_stream(
    documents, monkeypatch, active_stream,
):
    import asyncio
    import time
    import httpx
    import document_answers
    from chatbot_tech_doc import get_llm

    library, _ = documents
    original = get_llm("deepseek-r1:8b")
    closed = []
    clients = []
    payloads = []

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.01 if active_stream else 10)
                yield (json.dumps({
                    "model": original.model,
                    "message": {"role": "assistant", "content": "", "thinking": "reasoning"},
                    "done": False,
                }) + "\n").encode()

        async def aclose(self):
            closed.append(True)

    def handle(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, stream=SlowStream())

    def client_factory(kwargs):
        client = ChatOllama(**kwargs)
        client._async_client._client = httpx.AsyncClient(
            base_url="http://localhost:11434", transport=httpx.MockTransport(handle),
        )
        clients.append(client)
        return client

    monkeypatch.setattr(document_answers.ChatOllama, "model_validate", client_factory)
    run = synthesis.SynthesisRun(library, "deadline-test", 0.2, 80)
    started = time.monotonic()
    with pytest.raises(DocumentQueryError, match="time budget reached"):
        run.generate(
            original.bind(format=synthesis.OUTPUT_SCHEMA, reasoning=True),
            synthesis.prompt_for("summarize", "Rent?", "input", [
                {"label": 7, "text": "Rent monthly."},
            ]),
            {7}, 1800, stage="input", batch=1, stats={"requests": 0},
            schema=synthesis.OUTPUT_SCHEMA,
        )
    assert time.monotonic() - started < 1
    assert run.calls == 1 and len(payloads) == 1
    assert closed
    assert clients[0]._async_client._client.is_closed
    assert not original._async_client._client.is_closed
    assert payloads[0]["format"]["properties"]["findings"]["maxItems"] == 3
    with closing(library.connect()) as connection:
        assert connection.execute("SELECT count(*) FROM synthesis_checkpoints").fetchone()[0] == 0


def test_synthesis_cancellation_closes_inflight_model_stream(monkeypatch):
    import asyncio
    import threading
    import httpx
    import document_answers
    from chatbot_tech_doc import get_llm
    from document_cancellation import RequestCancelled, request_cancellation

    event = threading.Event()
    closed = []
    clients = []
    timer = threading.Timer(0.1, event.set)

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(10)
            yield b""

        async def aclose(self):
            closed.append(True)

    def handle(request):
        timer.start()
        return httpx.Response(200, stream=SlowStream())

    def client_factory(kwargs):
        client = ChatOllama(**kwargs)
        client._async_client._client = httpx.AsyncClient(
            base_url="http://localhost:11434", transport=httpx.MockTransport(handle),
        )
        clients.append(client)
        return client

    monkeypatch.setattr(document_answers.ChatOllama, "model_validate", client_factory)
    model = get_llm("deepseek-r1:8b").bind(format=synthesis.OUTPUT_SCHEMA)
    prompt = synthesis.prompt_for("summarize", "Rent?", "input", [{"label": 7, "text": "Rent monthly."}])
    token = request_cancellation.set(event)
    try:
        with pytest.raises(RequestCancelled):
            document_answers.invoke_with_deadline(model, prompt, 10)
    finally:
        request_cancellation.reset(token)
        timer.cancel()
    assert closed and clients[0]._async_client._client.is_closed


def test_synthesis_http_payload_preserves_schema_and_roles(
    documents, monkeypatch, sync_ollama_transport,
):
    import httpx
    from chatbot_tech_doc import get_llm

    library, _ = documents
    client = get_llm("qwen3.5:4b")
    payloads = []

    def handle(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={
            "model": client.model, "message": {
                "role": "assistant", "content": findings_message("Rent monthly.", [7]).text,
            }, "done": True, "done_reason": "stop",
        })

    with httpx.Client(base_url="http://localhost:11434",
                      transport=httpx.MockTransport(handle)) as transport:
        monkeypatch.setattr(client._client, "_client", transport)
        synthesis.SynthesisRun(library, None, 600, 80).generate(
            client.bind(format=synthesis.OUTPUT_SCHEMA, reasoning=False),
            synthesis.prompt_for("summarize", "Rent?", "input", [
                {"label": 7, "text": "Rent monthly."},
            ]),
            {7}, 1800, stage="input", batch=1, stats={"requests": 0},
            schema=synthesis.OUTPUT_SCHEMA,
        )
    assert len(payloads) == 1
    schema = payloads[0]["format"]
    assert schema["properties"]["findings"]["maxItems"] == 3
    citations = schema["properties"]["findings"]["items"]["properties"]["citations"]
    assert citations["type"] == "array" and citations["minItems"] == 1
    assert citations["items"] == {"type": "integer", "enum": [7]}
    assert [message["role"] for message in payloads[0]["messages"]] == ["system", "user"]


@pytest.mark.parametrize("status", [-1, 500, 502, 503, 504])
def test_transient_server_error_uses_same_bounded_retry(documents, status):
    from ollama import ResponseError
    library, ids = documents
    calls = 0
    def respond(prompt):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ResponseError("SECRET service text", status_code=status)
        return responding(prompt)
    result = synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Summarize", ids[:1])
    assert result.coverage["model_requests"] == 2


def test_service_error_does_not_consume_validation_retry(documents):
    from ollama import ResponseError
    library, ids = documents
    prompts = []

    def respond(prompt):
        prompts.append(prompt.to_string())
        if len(prompts) == 1:
            raise ResponseError("unavailable", status_code=500)
        if len(prompts) == 2:
            return AIMessage(content=json.dumps({
                "status": "findings", "findings": [{"text": "Uncited", "citations": None}],
            }))
        return responding(prompt)

    result = synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Summarize", ids[:1])
    assert result.coverage["model_requests"] == 3
    assert "Corrective retry" in prompts[2]
    assert "[1]" in result.answer


@pytest.mark.parametrize("invalid_first", [False, True])
def test_repeated_service_errors_are_bounded(documents, invalid_first):
    from ollama import ResponseError
    library, ids = documents
    calls = 0

    def respond(prompt):
        nonlocal calls
        calls += 1
        if invalid_first and calls == 1:
            return AIMessage(content=json.dumps({
                "status": "findings", "findings": [{"text": "Uncited", "citations": None}],
            }))
        raise ResponseError("unavailable", status_code=500)

    with pytest.raises(ResponseError):
        synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Summarize", ids[:1])
    assert calls == 2 + int(invalid_first)


@pytest.mark.parametrize("failure", ["invalid_schema", "invalid_json", "output_size_limit", "finding_size_limit"])
def test_reduction_split_reuses_child_checkpoints_on_resume(documents, monkeypatch, failure):
    from chatbot_tech_doc import get_llm
    library, ids = documents
    original = synthesis.records_for(library.snapshots(ids[:1]))[0]
    records = [{**original, "label": number, "text": f"Source {number} " + "x" * 800}
               for number in range(1, 9)]
    monkeypatch.setattr(synthesis, "records_for", lambda _: records)

    def pack(items, operation, question, stage, *, medical=False):
        size = 1 if stage.startswith("Read every") else 4 if stage.startswith("Combine") else 3
        return [items[index:index + size] for index in range(0, len(items), size)]

    monkeypatch.setattr(synthesis, "pack", pack)
    reduction_calls = []

    def invoke(model, prompt, seconds, **kwargs):
        human = prompt.to_messages()[-1].text
        supplied = json.loads(human.split("(JSON):\n", 1)[1])
        if "Stage: Combine" in human:
            labels = sorted({label for record in supplied
                             for finding in record["findings"] for label in finding["citations"]})
            reduction_calls.append(labels)
            if labels == [1, 2, 3, 4]:
                if failure == "invalid_json":
                    return AIMessage(content="{invalid")
                if failure == "output_size_limit":
                    return AIMessage(content=json.dumps({
                        "status": "findings", "findings": [
                            {"text": "x" * 950, "citations": [1]},
                            {"text": "y" * 950, "citations": [2]},
                        ],
                    }))
                if failure == "finding_size_limit":
                    return AIMessage(content=json.dumps({
                        "status": "findings", "findings": [{"text": "x" * 1201, "citations": [1]}],
                    }))
                return AIMessage(content=json.dumps({
                    "status": "findings", "findings": [{"text": "Invalid", "citations": None}],
                }))
        return responding(prompt)

    monkeypatch.setattr("document_answers.invoke_with_deadline", invoke)
    model = get_llm("qwen3.5:4b")
    first = synthesis.synthesize(library, model, "summarize", "Summarize terms", ids[:1])
    assert all(f"[{number}]" in first.answer for number in range(1, 9))
    assert reduction_calls.count([1, 2, 3, 4]) == 2
    reduction_calls.clear()
    resumed = synthesis.synthesize(library, model, "summarize", "Summarize terms", ids[:1])
    assert resumed.answer == first.answer
    assert resumed.coverage["model_requests"] == 0
    assert not reduction_calls


@pytest.mark.parametrize(("finding", "reason"), [
    ({"text": "x" * 1201, "citations": [1]}, "finding_size_limit"),
    ({"text": "Supported", "citations": [1] * 13}, "invalid_schema"),
    ({"text": "Unexpected [marker]", "citations": [1]}, "invalid_finding_text"),
])
def test_findings_enforce_output_schema_limits(finding, reason):
    with pytest.raises(SynthesisValidationError, match=reason):
        parse_findings(json.dumps({"status": "findings", "findings": [finding]}), {1}, 1800)


@pytest.mark.parametrize("irreducible", [False, True])
def test_reduction_splits_single_note_without_losing_findings(documents, monkeypatch, irreducible):
    library, ids = documents
    original = synthesis.records_for(library.snapshots(ids[:1]))[0]
    records = [{**original, "label": number, "text": f"Source {number} " + "x" * 1600}
               for number in range(1, 6)]
    monkeypatch.setattr(synthesis, "records_for", lambda _: records)

    def pack(items, operation, question, stage, *, medical=False):
        size = 1 if stage.startswith("Read every") else 2 if stage.startswith("Combine") else 3
        return [items[index:index + size] for index in range(0, len(items), size)]

    monkeypatch.setattr(synthesis, "pack", pack)
    fragments = []

    def respond(prompt):
        human = prompt.to_messages()[-1].text
        supplied = json.loads(human.split("(JSON):\n", 1)[1])
        if "Stage: Read every" in human and supplied[0]["label"] == 5:
            findings = [{"text": "First detail", "citations": [5]}]
            if not irreducible:
                findings.append({"text": "Second detail", "citations": [5]})
            return AIMessage(content=json.dumps({"status": "findings", "findings": findings}))
        if "Stage: Combine" in human and len(supplied) == 1:
            findings = supplied[0]["findings"]
            if (len(findings) == (1 if irreducible else 2)
                    and all(f["citations"] == [5] for f in findings)):
                return AIMessage(content=json.dumps({"status": "findings", "findings": [
                    {"text": "x" * 1201, "citations": [5]},
                ]}))
            fragments.extend(f["text"] for f in findings if f["citations"] == [5])
        return responding(prompt)

    if irreducible:
        with pytest.raises(DocumentQueryError, match="finding_size_limit after one corrective retry"):
            synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Terms", ids[:1])
    else:
        result = synthesis.synthesize(library, RunnableLambda(respond), "summarize", "Terms", ids[:1])
        assert "First detail" in fragments and "Second detail" in fragments
        assert "[5]" in result.answer


def test_nontransient_service_error_is_not_retried(documents):
    from ollama import ResponseError
    library, ids = documents
    model = Mock(side_effect=ResponseError("missing model", status_code=404))
    with pytest.raises(ResponseError):
        synthesis.synthesize(library, RunnableLambda(model), "summarize", "Summarize", ids[:1])
    assert model.call_count == 1


def test_record_offsets_preserve_lines_and_ocr_quality(documents):
    library, ids = documents
    snapshots = library.snapshots(ids[:1])
    snapshots[0].extraction["ocr_used"] = True
    snapshots[0].extraction["status"] = "partial"
    snapshots[0].extraction["issues"] = ["ocr_text_requires_review"]
    snapshots[0].extraction["segments"][0]["text"] = "line\n" * 1000
    records = synthesis.records_for(snapshots)
    assert "".join(r["text"] for r in records) == "line\n" * 1000
    assert records[1]["location"]["line_start"] > 1
    assert all(r["quality"]["ocr_used"] for r in records)


@pytest.mark.skipif(os.environ.get("RUN_OLLAMA_TESTS") != "1", reason="Enable local synthesis integration")
@pytest.mark.parametrize(("text", "expected", "excluded"), [
    (
        "CONTENTS: Fitness Center Addendum; Window Guard Addendum. "
        "Security deposit $500. Maximum occupancy: two people. "
        "Pets are prohibited in common spaces, which may include a pool, sauna, "
        "playground or business center, if applicable.",
        (),
        ("fitness", "window", "deposit", "occupancy", "pool", "sauna", "playground"),
    ),
    (
        "Residents have access to the fitness center. Reserved parking is available for "
        "an additional fee. Security deposit $500. Maximum occupancy two people. "
        "Pets are prohibited in common spaces which may include a pool or sauna, if applicable.",
        ("fitness", "reserved parking", "fee"),
        ("deposit", "occupancy", "pool", "sauna"),
    ),
    (
        "Recreational Facility means swimming pool, sauna, exercise areas, tennis court, "
        "playground, resident lounge, barbecue grills, etc. All or a part of these "
        "facilities have been provided as an amenity by Landlord for recreational enjoyment.",
        ("recreational facilities",),
        ("swimming pool", "sauna", "tennis", "playground", "grills"),
    ),
])
def test_live_enumeration_filters_irrelevant_mentions(tmp_path, text, expected, excluded):
    from chatbot_tech_doc import get_llm

    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    source = tmp_path / "amenities.txt"
    source.write_text(text)
    document = library.ingest(source)
    result = synthesis.synthesize(
        library, get_llm("qwen3.5:4b"), "enumerate",
        "List every amenity in the lease", [document],
    )
    answer = result.answer.casefold()
    assert all(term in answer for term in expected), result.answer
    assert all(term not in answer for term in excluded), result.answer
    assert len(result.answer) < 1000
    if not expected:
        assert "No matching items were identified" in result.answer
    assert result.coverage["all_extracted_text_processed"]
    assert not result.coverage["exhaustive"]


@pytest.mark.skipif(os.environ.get("RUN_OLLAMA_TESTS") != "1", reason="Enable local synthesis integration")
def test_live_budget_resume(documents):
    from chatbot_tech_doc import get_llm
    library, ids = documents
    model = get_llm("qwen3.5:4b")
    with pytest.raises(DocumentQueryError, match="budget reached"):
        synthesis.synthesize(library, model, "compare", "Compare rent", ids, max_calls=1)
    result = synthesis.synthesize(DocumentLibrary(library.database), model, "compare",
                                  "Compare rent", ids)
    assert {record["document_id"] for record in result.evidence} == set(ids)
    assert result.coverage["reused_checkpoints"] == 1
    assert result.coverage["model_requests"] == 2


@pytest.mark.skipif(os.environ.get("RUN_OLLAMA_TESTS") != "1", reason="Enable local synthesis integration")
def test_live_summary_and_comparison(documents):
    from chatbot_tech_doc import get_embeddings, get_llm
    from document_query import QuerySession, get_planner
    from document_search import DocumentSearch

    library, ids = documents
    model = get_llm("qwen3.5:4b")
    service = QuerySession(DocumentSearch(library, get_embeddings(), "nomic-embed-text"),
                           get_planner(), model, ids[:1])
    service.execute("Summarize the entire selected lease, including rent and pet obligations.")
    assert service.previous_plan.intent == "summarize"
    summary = service.previous_result
    assert "1200" in summary.answer.replace(",", "")
    service.select(ids)
    service.execute("Compare the rent and pet obligations in both selected leases.")
    assert service.previous_plan.intent == "compare"
    comparison = service.previous_result
    assert "1200" in comparison.answer.replace(",", "")
    assert "1300" in comparison.answer.replace(",", "")
    assert {r["document_id"] for r in comparison.evidence} == set(ids)
    assert service.execute("Reformat that comparison as CSV.").startswith("Type,Content")
