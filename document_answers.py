"""Shared structured evidence validation, rendering, and bounded generation."""

import asyncio
import json
import re
from datetime import datetime
from collections.abc import Callable
from typing import NotRequired, TypedDict

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import Runnable, RunnableBinding, RunnableLambda
from langchain_ollama import ChatOllama
from ollama import ResponseError

from app_logging import LOGGER, model_capture_settings
from chatbot_tech_doc import ModelOutputError, clean_deepseek_output, logged_runnable
from document_cancellation import await_cancellable, check_cancelled
from document_library import DocumentQueryError
from document_progress import model_name, report_progress

MAX_PROMPT_BYTES = 6000


class GenerationStats(TypedDict):
    requests: int
    last_no_relevant: int
    fallback_used: NotRequired[int]
    recovery_reason: NotRequired[str]
    reasoning_responses: NotRequired[int]
    no_relevant_results: NotRequired[int]


def invoke_with_deadline(
    model: RunnableBinding, prompt: ChatPromptValue, seconds: float, *,
    log_prompts: bool = False, operation: str = "Synthesis model request",
):
    """Cancel the entire Ollama stream at the deadline, not just idle reads."""
    if not isinstance(model.bound, ChatOllama):
        raise TypeError("Synthesis deadlines require an Ollama model.")
    client_config = model.bound.model_dump()
    if log_prompts:
        client_config = model_capture_settings(client_config, operation)

    async def invoke():
        deadline = asyncio.get_running_loop().time() + seconds
        client = ChatOllama.model_validate(client_config)
        bounded_model = model.model_copy(update={"bound": client})
        try:
            async with asyncio.timeout_at(deadline):
                return await await_cancellable(bounded_model.ainvoke(prompt))
        finally:
            await client._async_client.close()
            client._client.close()

    return asyncio.run(invoke())

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["findings", "no_relevant_evidence"]},
        "findings": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {
                "citations": {"type": "array", "minItems": 1, "maxItems": 12,
                              "description": "Numeric source labels supporting this finding, e.g. [1, 2].",
                              "items": {"type": "integer"}},
                "text": {"type": "string", "minLength": 1, "maxLength": 1200,
                         "pattern": r"^[^\[\]]+$",
                         "description": "Supported finding, without inline citation markers. Preserve source date notation."},
            },
            "required": ["text", "citations"], "additionalProperties": False,
        }},
    },
    "required": ["status", "findings"], "additionalProperties": False,
}

FINAL_SCHEMA = json.loads(json.dumps(OUTPUT_SCHEMA))

FINAL_SCHEMA["properties"]["findings"]["maxItems"] = 8

FINAL_SCHEMA["properties"]["findings"]["items"]["properties"]["text"]["maxLength"] = 1000

FINAL_SCHEMA["properties"]["findings"]["items"]["properties"]["citations"]["maxItems"] = 32

FOCUSED_SCHEMA = json.loads(json.dumps(FINAL_SCHEMA))
FOCUSED_SCHEMA["properties"]["findings"]["items"] = {
    "type": "object",
    "properties": {
        "support": {"type": "array", "minItems": 1, "maxItems": 32, "items": {
            "type": "integer",
        }},
        "text": {"type": "string", "minLength": 1, "maxLength": 1000},
    },
    "required": ["support", "text"], "additionalProperties": False,
}


def focused_schema(evidence: list[dict]) -> dict:
    schema = json.loads(json.dumps(FOCUSED_SCHEMA))
    schema["properties"]["findings"]["items"]["properties"]["support"]["items"]["enum"] = [
        record["label"] for record in evidence
    ]
    return schema


def truncation_retry_model(model: Runnable) -> Runnable | None:
    if (not isinstance(model, RunnableBinding) or not isinstance(model.bound, ChatOllama)
            or model.bound.model.split(":")[0] != "deepseek-r1"):
        return None
    # num_predict must be a client field; binding it does not change Ollama options.
    client = model.bound.model_copy(update={
        "num_predict": max(model.bound.num_predict or 0, 4096),
    })
    return model.model_copy(update={"bound": client})


def cited_labels(text: str) -> set[int]:
    return {int(label) for label in re.findall(r"\[(\d+)\]", text)}

class SynthesisValidationError(DocumentQueryError):
    """Fixed validation reason safe for diagnostics and corrective requests."""

class SynthesisTruncatedError(DocumentQueryError):
    """A model response was cut off at its output-token limit."""

class SynthesisRetryError(DocumentQueryError):
    """Validation still failed after the corrective retry."""


def finding_retry_feedback(text: str, max_findings: int) -> str:
    """Describe structural violations without copying model-generated content."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return ""
    if not isinstance(value, dict) or not isinstance(value.get("findings"), list):
        return ""
    findings = value["findings"]
    feedback = []
    if len(findings) > max_findings:
        feedback.append(f"Returned {len(findings)} findings; maximum {max_findings}.")
    missing = sum(
        isinstance(finding, dict) and (
            not isinstance(finding.get("citations"), list) or not finding["citations"]
        ) for finding in findings
    )
    if missing:
        feedback.append(
            f"{missing} findings lack nonempty citation arrays; null citations are forbidden."
        )
    if feedback:
        feedback.append(
            "Consolidate supported findings within the limit. Omit unsupported claims; "
            "never invent citations."
        )
    return " ".join(feedback)

def parse_findings(
    text: str, allowed: set[int], max_chars: int, *, max_findings: int = 3,
) -> str:
    if len(text) > max_chars * 4:
        raise SynthesisValidationError("output_size_limit")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise SynthesisValidationError("invalid_json") from error
    if not isinstance(value, dict) or set(value) != {"status", "findings"}:
        raise SynthesisValidationError("invalid_schema")
    status, findings = value["status"], value["findings"]
    if (status not in ("findings", "no_relevant_evidence")
            or not isinstance(findings, list) or len(findings) > max_findings):
        raise SynthesisValidationError("invalid_schema")
    if status == "no_relevant_evidence":
        if findings:
            raise SynthesisValidationError("inconsistent_no_relevant_evidence")
        rendered = ("No relevant evidence identified in this reviewed batch; this is not "
                    "proof of absence from the original document. Reviewed sources: "
                    + " ".join(f"[{label}]" for label in sorted(allowed)))
    else:
        if not findings:
            raise SynthesisValidationError("missing_findings")
        finding_schema = (FINAL_SCHEMA if max_findings > 3 else OUTPUT_SCHEMA)[
            "properties"]["findings"]["items"]["properties"]
        rows = []
        for finding in findings:
            if not isinstance(finding, dict) or set(finding) != {"text", "citations"}:
                raise SynthesisValidationError("invalid_schema")
            body, citations = finding["text"], finding["citations"]
            if not isinstance(body, str) or not body.strip() or "[" in body or "]" in body:
                raise SynthesisValidationError("invalid_finding_text")
            if len(body) > finding_schema["text"]["maxLength"]:
                raise SynthesisValidationError("finding_size_limit")
            if not isinstance(citations, list) or not citations:
                raise SynthesisValidationError("missing_citations")
            if len(citations) > finding_schema["citations"]["maxItems"]:
                raise SynthesisValidationError("invalid_schema")
            if any(type(label) is not int or label not in allowed for label in citations):
                raise SynthesisValidationError("citations_outside_batch")
            rows.append(body.strip() + " " + " ".join(
                f"[{label}]" for label in dict.fromkeys(citations)))
        rendered = "\n".join(rows)
    if len(rendered) > max_chars:
        raise SynthesisValidationError("output_size_limit")
    return rendered


CALENDAR_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|"
    r"\b\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})\b|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2},?\s+\d{4}\b", re.IGNORECASE,
)


def calendar_dates(text: str) -> set[str]:
    dates = set()
    for match in CALENDAR_DATE.finditer(text):
        value = match.group()
        try:
            if "/" in value:
                first, second, year = value.split("/")
                a, b = int(first), int(second)
                if len(year) == 4 and (a > 12 or b > 12):
                    month, day = (b, a) if a > 12 else (a, b)
                    dates.add(datetime(int(year), month, day).date().isoformat())
                else:
                    # Do not infer locale or century for ambiguous numeric dates.
                    month, day = (b, a) if a > 12 else (a, b)
                    datetime(2000 if len(year) == 2 else int(year), month, day)
                    dates.add(f"numeric:{a}/{b}/{year}")
            elif value[0].isdigit():
                dates.add(datetime.strptime(value, "%Y-%m-%d").date().isoformat())
            else:
                normalized = " ".join(value.replace(",", "").replace(".", "").split())
                month, day, year = normalized.split()
                month_number = (
                    "jan", "feb", "mar", "apr", "may", "jun",
                    "jul", "aug", "sep", "oct", "nov", "dec",
                ).index(month[:3].lower()) + 1
                dates.add(datetime.strptime(
                    f"{year}-{month_number}-{day}", "%Y-%m-%d",
                ).date().isoformat())
        except ValueError as error:
            raise SynthesisValidationError("invalid_calendar_date") from error
    return dates


def validate_cited_dates(rendered: str, sources: dict[int, dict]) -> None:
    for finding in re.split(r"(?<=\])\n", rendered):
        claimed = calendar_dates(finding)
        if not claimed:
            continue
        labels = cited_labels(finding)
        supported = set().union(*(calendar_dates(sources[label]["text"]) for label in labels))
        if not claimed <= supported:
            raise SynthesisValidationError("date_not_in_cited_sources")


INFORMATION_ABSENCE = re.compile(
    r"\bno\b[^.!?\n]{0,100}\b(?:recorded|provided|specified|stated|listed|mentioned|"
    r"documented)\b|"
    r"\bnot\s+(?:(?:explicitly|clearly|directly)\s+)?(?:recorded|provided|specified|"
    r"stated|listed|mentioned|documented)\b|"
    r"\bno\b[^.!?\n]{0,80}\b(?:information|details|data)\b"
    r"[^.!?\n]{0,20}\b(?:available|found)\b|"
    r"\bdoes\s+not\s+(?:(?:explicitly|clearly|directly)\s+)?"
    r"(?:record|provide|specify|state|list|mention)\b", re.IGNORECASE,
)
CONDITIONAL_OBLIGATION = re.compile(
    r"\b(?:that|which)\s+(?:is|are)\s+not\s+"
    r"(?:(?:explicitly|clearly|directly)\s+)?(?:specified|listed|documented)\s+"
    r"(?=(?:must|shall|requires?|needs?)\b)", re.IGNORECASE,
)
LOCAL_SCOPE = re.compile(
    r"\b(?:field|section|block|passages?|addendum|clause)\b|\bsupplied evidence\b|"
    r"\b(?:here|in this (?:contact|name|mailing) (?:listing|block|field))\b",
    re.IGNORECASE,
)
GLOBAL_SCOPE = re.compile(
    r"\b(?:entire|whole)\s+(?:document|source|file)\b|\banywhere in\b|"
    r"\b(?:document|source|file)\s+(?:does not|never)\s+"
    r"(?:record|provide|specify|state|list|mention)\b",
    re.IGNORECASE,
)


def parse_focused_findings(text: str, evidence: list[dict], max_chars: int) -> str:
    if len(text) > max_chars * 4:
        raise SynthesisValidationError("output_size_limit")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise SynthesisValidationError("invalid_json") from error
    if not isinstance(value, dict) or set(value) != {"status", "findings"}:
        raise SynthesisValidationError("invalid_schema")
    findings = value["findings"]
    if not isinstance(findings, list) or len(findings) > 8:
        raise SynthesisValidationError("invalid_schema")
    sources = {record["label"]: record["text"] for record in evidence}
    canonical = []
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != {"support", "text"}:
            raise SynthesisValidationError("missing_support_references")
        if not isinstance(finding["text"], str) or len(finding["text"]) > 1000:
            raise SynthesisValidationError("invalid_finding_text")
        support = finding["support"]
        if not isinstance(support, list) or not support or len(support) > 32:
            raise SynthesisValidationError("missing_support_references")
        for label in support:
            if type(label) is not int or label not in sources:
                raise SynthesisValidationError("citations_outside_batch")
        canonical.append({"text": " ".join(finding["text"].split()), "citations": support})
    rendered = parse_findings(
        json.dumps({"status": value["status"], "findings": canonical}),
        set(sources), max_chars, max_findings=8,
    )
    for finding in value["findings"]:
        # Selected passages cannot establish document-wide absence of information.
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", finding["text"]):
            if INFORMATION_ABSENCE.search(CONDITIONAL_OBLIGATION.sub("", sentence)) and (
                GLOBAL_SCOPE.search(sentence) or (
                    not LOCAL_SCOPE.search(sentence)
                    and not any(" ".join(sentence.split()) in " ".join(sources[label].split())
                                for label in finding["support"])
                )
            ):
                raise SynthesisValidationError("unscoped_information_absence")
    return rendered


def generate(
    model: Runnable, prompt, allowed: set[int], max_chars: int, *,
    stage: str, batch: int | str,     stats: GenerationStats, allow_no_relevant: bool = True,
    operation: str = "Synthesis", max_prompt_bytes: int = MAX_PROMPT_BYTES,
    before_call: Callable[[], None] | None = None, max_findings: int = 3,
    retry_truncated: bool = True,
    reject_reasoning: bool = False,
    response_parser: Callable[[str], str] | None = None,
    truncated_retry_model: Runnable | None = None,
    remaining_seconds: Callable[[], float] | None = None,
    log_prompts: bool = False,
    truncation_fallback_model: Runnable | None = None,
    request_timeout_seconds: float | None = None,
    max_attempts: int = 2,
    max_requests: int | None = None,
    allow_empty_retry: bool = True,
) -> str:
    if len(prompt.to_string().encode("utf-8")) > max_prompt_bytes:
        raise DocumentQueryError(f"{operation} request exceeds prompt budget.")
    attempt = 1
    transport_retries = 0
    deadline_fallback_used = False
    initial_requests = stats["requests"]
    while attempt <= max_attempts:
        if max_requests is not None and stats["requests"] - initial_requests >= max_requests:
            LOGGER.warning("%s generation request budget exhausted", operation)
            raise SynthesisRetryError(f"{operation} request budget exhausted; no completed result published.")
        check_cancelled()
        report_progress(f"{stage}: batch {batch}, request {stats['requests'] + 1}, "
                        f"attempt {attempt}/{max_attempts}; active model={model_name(model)}")
        if before_call is not None:
            before_call()
        stats["requests"] += 1
        LOGGER.debug("%s generation stage=%s batch=%s attempt=%d allowed_citations=%d",
                     operation, stage, batch, attempt, len(allowed))
        try:
            request_model = model
            capture_in_deadline = False
            if ((remaining_seconds is not None or request_timeout_seconds is not None)
                    and isinstance(model, RunnableBinding)
                    and isinstance(model.bound, ChatOllama)):
                if remaining_seconds is not None:
                    seconds = remaining_seconds()
                else:
                    assert request_timeout_seconds is not None
                    seconds = request_timeout_seconds
                bounded_model = model
                capture_in_deadline = True

                def invoke_request(value: ChatPromptValue):
                    if log_prompts:
                        return invoke_with_deadline(
                            bounded_model, value, seconds, log_prompts=True,
                            operation=f"{operation} stage={stage} batch={batch} attempt={attempt}",
                        )
                    return invoke_with_deadline(bounded_model, value, seconds)

                request_model = RunnableLambda(invoke_request)
            response = logged_runnable(
                f"{operation} model request stage={stage} batch={batch} attempt={attempt}",
                request_model, log_prompts=log_prompts and not capture_in_deadline,
            ).invoke(prompt)
            check_cancelled()
        except TimeoutError as error:
            if remaining_seconds is None:
                LOGGER.warning("%s request deadline reached stage=%s batch=%s attempt=%d",
                               operation, stage, batch, attempt)
                if attempt == 1 and not deadline_fallback_used and truncation_fallback_model is not None:
                    report_progress(f"{operation}: retrying after model request deadline")
                    model = truncation_fallback_model
                    deadline_fallback_used = True
                    stats["fallback_used"] = 1
                    stats["recovery_reason"] = "request deadline reached"
                    LOGGER.warning("%s recovery reason=deadline model=%s",
                                   operation, model_name(model))
                    attempt += 1
                    continue
                raise DocumentQueryError(
                    f"{operation} model request deadline reached after {stats['requests']} "
                    "request(s). No completed result published."
                ) from error
            LOGGER.warning("%s request exceeded remaining synthesis time stage=%s batch=%s",
                           operation, stage, batch)
            raise DocumentQueryError(
                "Synthesis time budget reached during model request. No completed result "
                "published. Rerun the identical request to resume validated checkpoints."
            ) from error
        except ResponseError as error:
            LOGGER.warning("%s service failure stage=%s batch=%s attempt=%d status=%d",
                           operation, stage, batch, attempt, error.status_code)
            # Ollama uses -1 for an error delivered inside a successful HTTP stream.
            if transport_retries < max_attempts - 1 and error.status_code in (-1, 500, 502, 503, 504):
                transport_retries += 1
                continue
            raise
        try:
            if not isinstance(response, AIMessage):
                raise SynthesisValidationError("invalid_message_type")
            has_reasoning = bool(response.additional_kwargs.get("reasoning_content"))
            stats["reasoning_responses"] = stats.get("reasoning_responses", 0) + int(has_reasoning)
            LOGGER.debug("%s response reasoning_present=%s", operation, has_reasoning)
            if reject_reasoning and response.additional_kwargs.get("reasoning_content"):
                LOGGER.error("%s model ignored disabled thinking stage=%s batch=%s",
                             operation, stage, batch)
                raise DocumentQueryError(
                    "Enumeration model generated reasoning despite disabled thinking. "
                    "Use --model qwen3.5:4b for enumerate or --enumeration-model "
                    "qwen3.5:4b for ask/chat. No completed result published."
                )
            if response.response_metadata.get("done_reason") == "length":
                raise SynthesisValidationError("truncated_output")
            try:
                text = clean_deepseek_output(response.text)
            except ModelOutputError as error:
                raise SynthesisValidationError("invalid_model_text") from error
            rendered = (response_parser(text) if response_parser is not None else
                        parse_findings(text, allowed, max_chars, max_findings=max_findings))
            no_relevant = json.loads(text)["status"] == "no_relevant_evidence"
            if no_relevant and not allow_no_relevant:
                raise SynthesisValidationError("relevant_notes_discarded")
            if no_relevant and attempt > 1 and not allow_empty_retry:
                raise SynthesisValidationError("empty_corrective_retry")
            stats["last_no_relevant"] = int(no_relevant)
            if no_relevant:
                stats["no_relevant_results"] = stats.get("no_relevant_results", 0) + 1
                LOGGER.debug("%s relevance stage=%s batch=%s status=no_relevant_evidence",
                             operation, stage, batch)
                if operation == "Focused answer":
                    rendered = rendered.replace(
                        "No relevant evidence identified in this reviewed batch",
                        "Insufficient evidence in the supplied passages to answer the question")
                if stage == "final":
                    rendered = rendered.replace("this reviewed batch", "the processed evidence")
            return rendered
        except SynthesisValidationError as error:
            LOGGER.warning("%s validation stage=%s batch=%s attempt=%d reason=%s",
                           operation, stage, batch, attempt, str(error))
            if str(error) == "truncated_output" and not retry_truncated:
                raise SynthesisTruncatedError(
                    f"{operation} output was truncated stage={stage} batch={batch}."
                ) from error
            if attempt == max_attempts:
                raise SynthesisRetryError(
                    f"{operation} validation failed stage={stage} batch={batch} "
                    f"reason={error} after one corrective retry. No completed result published."
                ) from error
            report_progress(
                f"{operation}: retrying after "
                f"{'incomplete response' if str(error) == 'truncated_output' else 'response validation'}"
            )
            if str(error) == "truncated_output" and truncation_fallback_model is not None:
                model = truncation_fallback_model
                stats["fallback_used"] = 1
                stats["recovery_reason"] = "generation output budget exhausted"
                LOGGER.warning("%s recovery reason=truncated_output model=%s",
                               operation, model_name(model))
            elif truncated_retry_model is not None:
                model = truncated_retry_model
                LOGGER.info("%s corrective retry uses extended output budget", operation)
            messages = prompt.to_messages()
            correction = (
                f"\nCorrective retry: previous response rejected reason={error}. "
                "Return schema-valid JSON only; no inline citations. "
                "Use only supplied source IDs. "
                "Copy dates verbatim, including numeric notation and omitted years; never expand dates. "
                'Only if this batch has no relevant evidence, use status="no_relevant_evidence", '
                f"findings=[]. Keep rendered text and citations below {max_chars} characters; "
                "prefer fewer, shorter findings."
            )
            if not reject_reasoning and str(error) in ("invalid_schema", "missing_citations"):
                feedback = finding_retry_feedback(response.text, max_findings)
                if feedback:
                    LOGGER.warning("%s validation details stage=%s batch=%s attempt=%d %s",
                                   operation, stage, batch, attempt, feedback)
                    correction += " " + feedback
            if str(error) == "missing_citations":
                correction += " Keep supported findings; remove uncited findings, not all relevant evidence."
            if str(error) == "finding_size_limit":
                limit = (FINAL_SCHEMA if max_findings > 3 else OUTPUT_SCHEMA)[
                    "properties"]["findings"]["items"]["properties"]["text"]["maxLength"]
                correction += (
                    f" Each finding text must be at most {limit} characters. "
                    "Preserve supported details and their citations."
                )
            if str(error) == "date_not_in_cited_sources":
                correction += (
                    " Recheck dates AND citations. Use only supported dates in their original "
                    "source notation; cite their passages. Remove unsupported dates; do not guess."
                )
            if str(error) == "missing_support_references":
                correction += " Select supplied integer source labels in support; do not copy or generate quotes."
            if str(error) == "unscoped_information_absence":
                correction += (
                    " Use direct stated values; scope any absence explicitly to its exact field "
                    "or clause. If another supplied passage gives the requested value, answer "
                    "with that value and do not infer that it is missing from a different field. "
                    "Return no_relevant_evidence only if supplied passages cannot answer."
                )
            if str(error).startswith("missing_requested_facets"):
                correction += (
                    " Cover every requested facet. For each missing detail, use the exact wording "
                    "'not stated in the supplied passages'; cite the relevant passage. Preserve "
                    "supported facts and do not infer."
                )
            if str(error) == "unsupported_facet_absence":
                correction += (
                    " A supplied passage contains a requested facet you marked absent. Include its "
                    "supported detail and cite that passage; use 'not stated in the supplied "
                    "passages' only when no supplied passage states the facet."
                )
            if not allow_no_relevant:
                correction += " Relevant input notes exist; preserve their findings, not a no-relevant result."
            elif not allow_empty_retry:
                correction += " Correct the findings rather than returning an empty batch."
            # Append only fixed diagnostics, never the rejected model output.
            messages[0] = SystemMessage(content=messages[0].text + correction)
            prompt = ChatPromptValue(messages=messages)
            if len(prompt.to_string().encode()) > max_prompt_bytes:
                raise DocumentQueryError(
                    f"{operation} corrective retry exceeds prompt budget. Narrow the request.") from error
            attempt += 1
    raise AssertionError("Unreachable synthesis retry state")
