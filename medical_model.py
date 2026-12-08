"""Explicit, pinned local MedGemma installation and document-review guidance."""

from ollama import Client
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app_logging import LOGGER
from document_library import DocumentQueryError
from document_progress import model_name

MEDICAL_MODEL = "dcarrascosa/medgemma-1.5-4b-it:Q4_K_M"
MEDICAL_MODEL_DIGEST = "b90601f010eca1fcebd05d046f969cee6cfb08c0e99cafd14d081f3d92f9700b"
TERMS_URL = "https://developers.google.com/health-ai-developer-foundations/terms"
MEDICAL_NOTICE = (
    "Experimental medical document review, not diagnosis or treatment advice. "
    "Verify values, units, reference ranges, flags and dates against the original report "
    "and discuss medical decisions with a qualified clinician."
)
MEDICAL_INSTRUCTIONS = (
    "Medical document review only, not diagnosis or treatment advice. Preserve each "
    "test's exact reported value, unit, reference range, flag and collection date, "
    "including inequalities and qualifiers. Keep results paired with their own "
    "test, specimen and date. Use the report's ranges, not population defaults. "
    "Never invent missing fields, infer a diagnosis, recommend treatment, calculate "
    "new clinical values or reinterpret an unflagged result as abnormal. Distinguish "
    "reported facts from explanation; do not add unsupported medical knowledge. "
    "A missing field is unknown, not normal. Cite each finding. Clinician review is required."
)


def is_medical_model(model: object) -> bool:
    return model_name(model) == MEDICAL_MODEL


def verify_local_dependencies(*models: object) -> None:
    """Reject remote clients and cloud-backed aliases before sharing medical inputs."""
    with Client(host="http://127.0.0.1:11434", timeout=30, trust_env=False) as client:
        for model in models:
            bound = getattr(model, "bound", model)
            if not isinstance(bound, (ChatOllama, OllamaEmbeddings)):
                raise DocumentQueryError("Medical review requires local Ollama clients for all model steps.")
            if bound.base_url != "http://127.0.0.1:11434":
                raise DocumentQueryError("Medical review requires the loopback Ollama service for all model steps.")
            metadata = client.show(bound.model).model_dump()
            if metadata.get("remote_model") or metadata.get("remote_host"):
                raise DocumentQueryError(
                    "Medical review cannot use cloud-backed planner, answer or embedding models."
                )


def ensure_medical_model(*, download: bool = False, accept_terms: bool = False) -> dict:
    """Verify the fixed local artifact; download only with explicit terms acceptance."""
    if download and not accept_terms:
        raise DocumentQueryError(
            f"Review {TERMS_URL} and rerun install-medical-model with --accept-terms "
            "only if you accept these terms. The download is a community conversion."
        )
    with Client(host="http://127.0.0.1:11434", timeout=600, trust_env=False) as client:
        installed = next(
            (entry for entry in client.list().models if entry.model == MEDICAL_MODEL), None,
        )
        if installed is None and download:
            LOGGER.info("Downloading pinned community MedGemma artifact; no documents sent")
            client.pull(MEDICAL_MODEL, stream=False)
            installed = next(
                (entry for entry in client.list().models if entry.model == MEDICAL_MODEL), None,
            )
        if installed is None:
            raise DocumentQueryError(
                "MedGemma is not installed locally. Run: "
                ".venv/bin/python document_library.py install-medical-model --accept-terms "
                f"after reviewing {TERMS_URL}. No model request was sent."
            )
        if installed.digest != MEDICAL_MODEL_DIGEST:
            raise DocumentQueryError(
                "MedGemma artifact digest does not match the reviewed Q4 package. "
                "No document request was sent. Review model provenance before updating the pin."
            )
        LOGGER.info("Local MedGemma artifact verified")
        return {"model": MEDICAL_MODEL, "digest": installed.digest, "bytes": installed.size}
