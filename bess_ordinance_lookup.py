"""
Look up California county BESS (Battery Energy Storage System) ordinance
info for residential and commercial sectors, and save results into two CSVs.

Source-first pipeline per county/sector:
  1. Gemini discovers candidate official sources with grounded Google Search.
  2. Python resolves, downloads, caches, and extracts page-level source text.
  3. DeepSeek extracts claims only from that downloaded text.
  4. DeepSeek audits the extraction against the same text.
  5. Python retains a claim only when its quote occurs verbatim on the cited page.

Note: combining Google Search grounding with response_schema (JSON mode) in
a single Gemini call causes the model to silently skip calling search
(confirmed via usage_metadata.tool_use_prompt_token_count being None),
producing ungrounded/fabricated answers with no real citations. Hence the
grounded research call is separate from the cheaper extraction and audit calls.
"""

import csv
import html
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlparse

import pymupdf
import requests
import requests_cache
import trafilatura
from google import genai
from google.genai import types
from openai import OpenAI

# Ordered by population, descending (2024 ACS 5-Year Estimates), so the
# largest/most-developed counties — most likely to have actually adopted
# BESS-specific ordinance code worth extracting — are processed first. This
# front-loads value given the per-county API cost of a run.
CALIFORNIA_COUNTIES = [
    "Los Angeles", "San Diego", "Orange", "Riverside", "San Bernardino",
    "Santa Clara", "Alameda", "Sacramento", "Contra Costa", "Fresno",
    "Kern", "Ventura", "San Francisco", "San Joaquin", "San Mateo",
    "Stanislaus", "Sonoma", "Tulare", "Solano", "Santa Barbara",
    "Monterey", "Placer", "Merced", "San Luis Obispo", "Santa Cruz",
    "Marin", "Yolo", "Butte", "El Dorado", "Shasta",
    "Imperial", "Madera", "Kings", "Napa", "Humboldt",
    "Nevada", "Sutter", "Mendocino", "Yuba", "Lake",
    "San Benito", "Tehama", "Tuolumne", "Calaveras", "Siskiyou",
    "Amador", "Lassen", "Glenn", "Del Norte", "Colusa",
    "Plumas", "Inyo", "Mariposa", "Trinity", "Mono",
    "Modoc", "Sierra", "Alpine",
]

MODEL_NAME = "gemini-3.5-flash"
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0
CALL_DELAY = 1.5
GROUNDING_RETRY_ATTEMPTS = 3
MAX_SOURCES = 8
MAX_RESEARCH_OUTPUT_TOKENS = 8000
MAX_SOURCE_TEXT_CHARS = 36000
MAX_TEXT_PER_SOURCE = 6000

CSV_FIELDS = [
    "County",
    "Has_County_Specific_Setback",
    "Has_Useful_Information",
    "Setback_Status",
    "Verification_Confidence",
    "Ordinance_Status",
    "Permit_Type",
    "Setback_Distance",
    "Setback_From",
    "Applicability",
    "Rule_Origin",
    "Code_Citation",
    "Fire_Code_References",
    "Capacity_Thresholds",
    "Verified_Setback_Claim_Count",
    "Verified_Fact_Count",
    "Evidence_Quote",
    "Official_Source_URL",
    "Evidence_Link",
    "Notes",
    "Verified_Sources_Checked",
    "Source_Years",
    "Sources_Fetch_Failed",
]

CLAIM_CSV_FIELDS = [
    "County",
    "Sector",
    "Claim_ID",
    "Distance",
    "Measured_From",
    "Applicability",
    "Classification",
    "Rule_Origin",
    "Code_Citation",
    "Evidence_Quote",
    "Official_Source_Title",
    "Official_Source_URL",
    "Source_Page",
    "Evidence_Link",
    "Source_Year",
    "Verification_Confidence",
]

STRUCTURE_FIELD_SPEC = """{
  "setback_status": one of "verified_county_specific", "verified_state_code_only", "zone_dependent", "no_published_requirement_found", "insufficient_evidence",
  "verification_confidence": one of "high", "medium", "low",
  "setback_claims": [{
    "distance": string — exactly one distance per claim,
    "measured_from": string,
    "applicability": string,
    "classification": one of "county_specific_bess_setback", "state_code_separation", "equipment_spacing", "general_zoning_setback",
    "rule_origin": one of "county_bess_ordinance", "county_code_amendment", "county_guidance_applying_state_code", "state_code", "general_zoning",
    "code_citation": string,
    "evidence_quote": string — verbatim quote containing this distance and ESS/BESS applicability,
    "source_id": string — exact source ID from SOURCE EXCERPTS,
    "source_page": string — exact page label from SOURCE EXCERPTS,
    "source_year": string,
    "confidence": one of "high", "medium", "low"
  }],
  "verified_facts": [{
    "fact_type": one of "ordinance_status", "permit_type", "fire_code_reference", "capacity_threshold", "exemption",
    "value": string,
    "applicability": string,
    "evidence_quote": string — verbatim quote supporting the fact,
    "source_id": string — exact source ID from SOURCE EXCERPTS,
    "source_page": string — exact page label from SOURCE EXCERPTS,
    "source_year": string,
    "confidence": one of "high", "medium", "low"
  }],
  "official_sources_checked": [{
    "source_id": string — exact source ID from SOURCE EXCERPTS,
    "source_year": string,
    "relevant_finding": string
  }],
  "notes": string
}"""


def jurisdiction_scope(county: str) -> str:
    if county == "San Francisco":
        return "the consolidated City and County of San Francisco"
    return f"unincorporated {county} County"


def build_research_prompt(county: str, sector: Literal["residential", "commercial"]) -> str:
    jurisdiction = jurisdiction_scope(county)
    return (
        f"Find primary official sources for {sector} Battery Energy Storage System "
        f"(BESS/ESS) rules in {jurisdiction}, California. This is source discovery "
        f"only; do not summarize or infer requirements. Prioritize: (1) county code "
        f"or ordinance, (2) county planning/building guidance, (3) the official fire "
        f"authority serving the jurisdiction, and (4) official California code or "
        f"agency material. Exclude news, law firms, vendors, advocacy sites, model "
        f"ordinances that are not adopted law, and sources for another jurisdiction. "
        f"Prefer direct document or detailed webpage URLs over homepages. Return a "
        f"short list with source titles and URLs."
    )


def build_structure_prompt(
    county: str, sector: str, source_text: str
) -> str:
    jurisdiction = jurisdiction_scope(county)
    return (
        f"Extract {sector} BESS rules for {jurisdiction} only from SOURCE EXCERPTS "
        f"below. Do not use outside knowledge. Every retained claim or fact must quote "
        f"the source verbatim and cite the exact source ID and page label. The quote "
        f"must itself establish ESS/BESS applicability and the claimed number or fact. "
        f"Create one setback_claim per distance. Distinguish county-specific setbacks, "
        f"state-code separations, equipment spacing, and general zoning setbacks. "
        f"Preserve verified permits, exemptions, fire-code references, and capacity "
        f"thresholds. Omit anything not directly supported by the excerpts.\n\n"
        f"Respond with ONLY a JSON object (no markdown fences, no commentary) "
        f"matching exactly this shape:\n{STRUCTURE_FIELD_SPEC}\n\n"
        f"SOURCE EXCERPTS:\n{source_text}"
    )


def build_verification_prompt(
    county: str, sector: str, source_text: str, extracted: dict
) -> str:
    jurisdiction = jurisdiction_scope(county)
    return (
        f"Audit the extracted JSON for {sector} BESS rules in "
        f"{jurisdiction}. Return a corrected JSON object matching the exact schema "
        f"below. Use SOURCE EXCERPTS only. Delete every item whose verbatim quote, "
        f"source ID, page, sector, jurisdiction, number, or applicability is not "
        f"supported by those excerpts. Do not treat model ordinances, general zoning "
        f"yards, equipment spacing, or state-code separation as county-specific. "
        f"Each setback claim must contain exactly one distance. Keep verified permit "
        f"paths and explicit exemptions even when no unique setback exists. Use low "
        f"confidence when source coverage is incomplete.\n\n"
        f"SCHEMA:\n{STRUCTURE_FIELD_SPEC}\n\n"
        f"EXTRACTED JSON:\n{json.dumps(extracted, ensure_ascii=False)}\n\n"
        f"SOURCE EXCERPTS:\n{source_text}"
    )


def empty_result(error: str = "", fetch_failures: list[str] | None = None) -> dict:
    return {
        "has_county_specific_information": False,
        "has_useful_information": False,
        "setback_status": "insufficient_evidence",
        "verification_confidence": "low",
        "setback_claims": [],
        "verified_facts": [],
        "official_sources_checked": [],
        "notes": error,
        "fetch_failures": fetch_failures or [],
    }


def normalize_source_text(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def infer_source_type(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if host.endswith("ca.gov") or host in {"gov.ca.gov", "www.gov.ca.gov"}:
        return "official_state"
    if "iccsafe.org" in host:
        return "state_code_publisher"
    if any(token in host for token in ("fire", "ocfa", "rvcfire")):
        return "official_fire_authority"
    return "official_county"


def is_official_candidate(url: str, title: str, county: str) -> bool:
    if not is_direct_source_url(url, allow_homepage=True):
        return False
    host = urlparse(url).netloc.lower()
    combined = f"{host} {title}".lower()
    if "model ordinance" in combined:
        return False
    if host.endswith((".gov", ".us")) or host.endswith("ca.gov"):
        return True
    if "iccsafe.org" in host:
        return True
    if host.endswith(".org") and any(
        token in combined for token in ("fire", "ocfa", "district")
    ):
        return True
    county_token = re.sub(r"[^a-z]", "", county.lower())
    compact = re.sub(r"[^a-z]", "", combined)
    if county_token and county_token in compact:
        return True
    return host.endswith(".windows.net")


# Hosts whose static HTML is a JS app shell with no server-rendered content
# (confirmed against library.municode.com: trafilatura extracts nothing from
# the raw response regardless of User-Agent). Routed through a headless
# browser instead of the cached requests session.
JS_RENDERED_HOSTS = {"library.municode.com"}

FETCH_MAX_RETRIES = 2
FETCH_RETRY_DELAY = 1.5

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _fetch_rendered_html(url: str) -> bytes:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(user_agent=BROWSER_USER_AGENT)
            page.goto(url, timeout=25000, wait_until="networkidle")
            html_content = page.content()
        finally:
            browser.close()
    return html_content.encode("utf-8")


def _fetch_body(
    url: str, session: requests_cache.CachedSession
) -> tuple[bytes | None, str, str]:
    """Returns (body, final_url, content_type) on success, else (None, reason, "")."""
    render = urlparse(url).netloc.lower() in JS_RENDERED_HOSTS
    reason = "fetch_error"
    for attempt in range(1, FETCH_MAX_RETRIES + 1):
        try:
            if render:
                return _fetch_rendered_html(url), url, "text/html"
            response = session.get(url, timeout=25)
            if response.status_code >= 400:
                reason = f"http_{response.status_code}"
            else:
                body = response.content
                if len(body) > 25 * 1024 * 1024:
                    return None, "too_large", ""
                return body, response.url, response.headers.get("Content-Type", "").lower()
        except requests.exceptions.Timeout:
            reason = "timeout"
        except requests.exceptions.ConnectionError:
            reason = "connection_error"
        except Exception:
            reason = "fetch_error"
        if attempt < FETCH_MAX_RETRIES:
            time.sleep(FETCH_RETRY_DELAY * attempt)
    return None, reason, ""


def fetch_source(
    url: str, title: str, session: requests_cache.CachedSession
) -> tuple[dict | None, str]:
    """Returns (document, "ok") on success, else (None, failure_reason)."""
    body, final_url_or_reason, content_type = _fetch_body(url, session)
    if body is None:
        return None, final_url_or_reason
    final_url = final_url_or_reason

    pages = []
    is_pdf = "application/pdf" in content_type or urlparse(final_url).path.lower().endswith(".pdf")
    try:
        if is_pdf:
            pdf = pymupdf.open(stream=body, filetype="pdf")
            if not title:
                title = pdf.metadata.get("title", "")
            for page_number, page in enumerate(pdf, 1):
                text = normalize_source_text(page.get_text("text"))
                if text:
                    pages.append({"page": str(page_number), "text": text})
        else:
            metadata = trafilatura.extract_metadata(body)
            if not title and metadata and metadata.title:
                title = metadata.title
            extracted = trafilatura.extract(
                body,
                include_comments=False,
                include_tables=True,
                no_fallback=False,
            )
            text = normalize_source_text(extracted or "")
            if text:
                pages.append({"page": "web", "text": text})
    except Exception:
        return None, "parse_error"

    if not pages:
        return None, "empty_extraction"
    document = {
        "title": title or final_url,
        "url": final_url,
        "is_pdf": is_pdf,
        "pages": pages,
    }
    return document, "ok"


SOURCE_KEYWORDS = re.compile(
    r"\b(?:BESS|ESS|energy storage|battery|setback|separation|clearance|"
    r"property line|lot line|permit|NFPA\s*855|1207|R328|R330)\b",
    re.IGNORECASE,
)


def relevant_page_passages(text: str) -> list[str]:
    matches = list(SOURCE_KEYWORDS.finditer(text))
    if not matches:
        return []
    windows = []
    for match in matches:
        start = max(0, match.start() - 900)
        end = min(len(text), match.end() + 1500)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], end))
        else:
            windows.append((start, end))
        if len(windows) >= 5:
            break
    return [text[start:end] for start, end in windows]


def build_source_excerpt_text(documents: list[dict]) -> str:
    sections = []
    total_chars = 0
    for document in documents:
        source_chars = 0
        for page in document["pages"]:
            for passage in relevant_page_passages(page["text"]):
                remaining_source = MAX_TEXT_PER_SOURCE - source_chars
                remaining_total = MAX_SOURCE_TEXT_CHARS - total_chars
                limit = min(remaining_source, remaining_total)
                if limit <= 0:
                    break
                passage = passage[:limit]
                sections.append(
                    f"[SOURCE {document['source_id']} | PAGE {page['page']} | "
                    f"TITLE {document['title']}]\n{passage}"
                )
                source_chars += len(passage)
                total_chars += len(passage)
            if source_chars >= MAX_TEXT_PER_SOURCE or total_chars >= MAX_SOURCE_TEXT_CHARS:
                break
        if total_chars >= MAX_SOURCE_TEXT_CHARS:
            break
    return "\n\n".join(sections)


def document_serves_county(document: dict, county: str) -> bool:
    if infer_source_type(document["url"]) in {"official_state", "state_code_publisher"}:
        return True
    county_text = county.lower()
    sample = " ".join(
        [document["title"], urlparse(document["url"]).netloc]
        + [page["text"][:3000] for page in document["pages"][:2]]
    ).lower()
    return county_text in sample


def source_context_supports_sector(
    page_text: str, evidence_quote: str, source_title: str, sector: str
) -> bool:
    normalized_quote = normalize_source_text(evidence_quote)
    index = page_text.find(normalized_quote)
    if index < 0:
        return False
    context = (
        source_title
        + " "
        + page_text[max(0, index - 1200): index + len(normalized_quote) + 1200]
    ).lower()
    if sector == "residential":
        terms = ("residential", "dwelling", "r-3", "single-family", "crc r")
    else:
        terms = (
            "commercial",
            "utility-scale",
            "facility",
            "conditional use permit",
            "megawatt",
            " mw",
        )
    return any(term in context for term in terms)


def hydrate_evidence_item(
    item: dict, documents_by_id: dict[str, dict], county: str, sector: str
) -> dict | None:
    source_id = item.get("source_id", "")
    document = documents_by_id.get(source_id)
    if not document or not document_serves_county(document, county):
        return None
    page_label = str(item.get("source_page", "")).strip()
    if document["is_pdf"] and not page_label:
        return None
    page = next(
        (entry for entry in document["pages"] if entry["page"] == page_label),
        None,
    )
    if not page:
        return None
    evidence_quote = item.get("evidence_quote", "")
    normalized_quote = normalize_source_text(evidence_quote)
    if not normalized_quote or normalized_quote not in page["text"]:
        return None
    if not source_context_supports_sector(
        page["text"], normalized_quote, document["title"], sector
    ):
        return None
    hydrated = dict(item)
    hydrated.update(
        {
            "evidence_quote": normalized_quote,
            "source_title": document["title"],
            "source_url": document["url"],
            "source_type": infer_source_type(document["url"]),
            "source_jurisdiction": (
                "California"
                if infer_source_type(document["url"])
                in {"official_state", "state_code_publisher"}
                else f"{county} County"
            ),
            "_source_verified": True,
        }
    )
    return hydrated


def hydrate_checked_source(
    item: dict, documents_by_id: dict[str, dict], county: str
) -> dict | None:
    document = documents_by_id.get(item.get("source_id", ""))
    if not document or not document_serves_county(document, county):
        return None
    hydrated = dict(item)
    hydrated.update(
        {
            "source_title": document["title"],
            "source_url": document["url"],
            "source_type": infer_source_type(document["url"]),
            "source_jurisdiction": (
                "California"
                if infer_source_type(document["url"])
                in {"official_state", "state_code_publisher"}
                else f"{county} County"
            ),
        }
    )
    return hydrated


def is_direct_source_url(url: str, allow_homepage: bool = False) -> bool:
    if not isinstance(url, str) or "..." in url:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    host = parsed.netloc.lower()
    if host == "vertexaisearch.cloud.google.com" or "google.com" in host:
        return False
    if not allow_homepage and parsed.path in {"", "/"}:
        return False
    return True


def quote_supports_distance(distance: str, quote: str) -> bool:
    if not distance or not quote:
        return False
    quote_lower = quote.lower()
    if not any(term in quote_lower for term in ("ess", "bess", "energy storage", "battery")):
        return False
    numbers = re.findall(r"\d+(?:\.\d+)?", distance)
    return bool(numbers) and all(number in quote for number in numbers)


def build_evidence_link(url: str, evidence_quote: str, source_page: str = "") -> str:
    if not is_direct_source_url(url):
        return ""
    parsed = urlparse(url)
    base_url = parsed._replace(fragment="").geturl()
    if parsed.path.lower().endswith(".pdf") and str(source_page).strip():
        page = re.sub(r"[^0-9]", "", str(source_page))
        return f"{base_url}#page={page}" if page else base_url
    text = re.sub(r"\s+", " ", evidence_quote).strip()[:180]
    return f"{base_url}#:~:text={quote(text, safe='')}" if text else base_url


def jurisdiction_matches(item: dict, county: str) -> bool:
    if item.get("source_type") in {"official_state", "state_code_publisher"}:
        return True
    return county.lower() in item.get("source_jurisdiction", "").lower()


def valid_evidence_item(
    item: dict, county: str, require_distance: bool = False
) -> bool:
    if not isinstance(item, dict):
        return False
    if not item.get("_source_verified"):
        return False
    if item.get("source_type") not in {
        "official_county",
        "official_fire_authority",
        "official_state",
        "state_code_publisher",
    }:
        return False
    if not is_direct_source_url(item.get("source_url", "")):
        return False
    if not item.get("source_title") or not item.get("source_jurisdiction"):
        return False
    if not jurisdiction_matches(item, county):
        return False
    quote = item.get("evidence_quote", "")
    if not quote:
        return False
    if require_distance and not quote_supports_distance(
        item.get("distance", ""), quote
    ):
        return False
    if require_distance and not all(
        item.get(field)
        for field in ("measured_from", "classification", "rule_origin")
    ):
        return False
    if not require_distance and "value" in item and not item.get("value"):
        return False
    return True


def normalize_verified_result(
    verified: dict, county: str, fetch_failures: list[str] | None = None
) -> dict:
    result = empty_result(verified.get("notes", ""), fetch_failures)
    allowed_statuses = {
        "verified_county_specific",
        "verified_state_code_only",
        "zone_dependent",
        "no_published_requirement_found",
        "insufficient_evidence",
    }
    status = verified.get("setback_status")
    result["setback_status"] = (
        status if status in allowed_statuses else "insufficient_evidence"
    )
    confidence = verified.get("verification_confidence")
    result["verification_confidence"] = (
        confidence if confidence in {"high", "medium", "low"} else "low"
    )

    candidate_claims = verified.get("setback_claims", [])
    candidate_facts = verified.get("verified_facts", [])
    candidate_sources = verified.get("official_sources_checked", [])

    result["setback_claims"] = [
        claim
        for claim in candidate_claims
        if valid_evidence_item(claim, county, require_distance=True)
    ]
    result["verified_facts"] = [
        fact
        for fact in candidate_facts
        if valid_evidence_item(fact, county)
    ]
    result["official_sources_checked"] = [
        source
        for source in candidate_sources
        if source.get("source_type") in {
            "official_county",
            "official_fire_authority",
            "official_state",
            "state_code_publisher",
        }
        and is_direct_source_url(source.get("source_url", ""), allow_homepage=True)
        and source.get("source_title")
        and source.get("source_jurisdiction")
        and jurisdiction_matches(source, county)
    ]

    result["has_county_specific_information"] = any(
        claim.get("classification") == "county_specific_bess_setback"
        for claim in result["setback_claims"]
    )
    result["has_useful_information"] = bool(
        result["setback_claims"]
        or result["verified_facts"]
        or result["official_sources_checked"]
    )

    classifications = {
        claim.get("classification") for claim in result["setback_claims"]
    }
    if "county_specific_bess_setback" in classifications:
        result["setback_status"] = "verified_county_specific"
    elif classifications & {"state_code_separation", "equipment_spacing"}:
        result["setback_status"] = "verified_state_code_only"
    elif "general_zoning_setback" in classifications:
        result["setback_status"] = "zone_dependent"
    elif result["setback_status"] in {
        "verified_county_specific",
        "verified_state_code_only",
        "zone_dependent",
    }:
        result["setback_status"] = "insufficient_evidence"
        result["verification_confidence"] = "low"

    if result["setback_status"] == "no_published_requirement_found":
        source_count = len(result["official_sources_checked"])
        has_county_code = any(
            source.get("source_type") == "official_county"
            and any(
                term in (
                    source.get("source_title", "")
                    + " "
                    + source.get("relevant_finding", "")
                ).lower()
                for term in ("code", "ordinance", "zoning")
            )
            for source in result["official_sources_checked"]
        )
        if source_count < 2 or not has_county_code:
            result["verification_confidence"] = "low"
            if source_count == 0:
                result["setback_status"] = "insufficient_evidence"

    return result


def call_with_retry(county: str, sector: str, label: str, fn):
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)
            else:
                print(f"  ERROR ({label}) after {MAX_RETRIES} attempts for {county} ({sector}): {e}", file=sys.stderr)
    raise last_err


def query_county(
    gemini_client: genai.Client,
    deepseek_client: OpenAI,
    http_session: requests_cache.CachedSession,
    county: str,
    sector: Literal["residential", "commercial"],
) -> dict:
    # Step 1: use grounded search only to discover candidate source URLs.
    research_prompt = build_research_prompt(county, sector)
    grounding_config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        max_output_tokens=MAX_RESEARCH_OUTPUT_TOKENS,
    )

    # Gemini's search grounding is stochastic: the model sometimes answers
    # from its own (possibly stale/hallucinated) knowledge instead of
    # actually calling search, even with the tool configured, and even for
    # an identical prompt on a retry. When that happens, grounding_chunks
    # comes back empty and usage_metadata.tool_use_prompt_token_count is
    # None. We retry the call until grounding actually fires, and — unlike
    # earlier versions of this pipeline — we do NOT fall back to URLs the
    # model typed in its own prose response, since those are frequently
    # fabricated (confirmed: plausible-looking county URLs that 404).
    # Only real grounding_chunks (verified search results) become leads.
    response = None
    grounding = None
    for attempt in range(1, GROUNDING_RETRY_ATTEMPTS + 1):
        try:
            response = call_with_retry(
                county, sector, "research",
                lambda: gemini_client.models.generate_content(model=MODEL_NAME, contents=research_prompt, config=grounding_config),
            )
        except Exception as e:
            return empty_result(str(e))
        try:
            grounding = response.candidates[0].grounding_metadata
        except (AttributeError, IndexError, TypeError):
            grounding = None
        if grounding and grounding.grounding_chunks:
            break
        if attempt < GROUNDING_RETRY_ATTEMPTS:
            time.sleep(RETRY_BASE_DELAY)

    search_leads: list[tuple[str, str]] = []
    seen_urls = set()
    if grounding and grounding.grounding_chunks:
        for chunk in grounding.grounding_chunks:
            if chunk.web:
                uri = chunk.web.uri or ""
                title = chunk.web.title or ""
                if uri and uri not in seen_urls:
                    seen_urls.add(uri)
                    search_leads.append((title, uri))
            if len(search_leads) >= MAX_SOURCES:
                break

    if not search_leads:
        return empty_result(
            "search grounding did not return verified results after "
            f"{GROUNDING_RETRY_ATTEMPTS} attempts; skipping unverified "
            "model-generated URLs"
        )

    # Step 2: download sources and extract page-level text locally.
    documents = []
    seen_final_urls = set()
    fetch_failures = []
    for title, url in search_leads:
        document, reason = fetch_source(url, title, http_session)
        if not document:
            fetch_failures.append(f"{url} ({reason})")
            continue
        final_url = document["url"]
        if final_url in seen_final_urls:
            continue
        if not is_official_candidate(final_url, document["title"], county):
            continue
        source_sample = " ".join(
            page["text"][:2000] for page in document["pages"][:2]
        ).lower()
        if "model ordinance" in source_sample:
            continue
        if not document_serves_county(document, county):
            continue
        seen_final_urls.add(final_url)
        document["source_id"] = f"S{len(documents) + 1}"
        documents.append(document)

    source_text = build_source_excerpt_text(documents)
    if not source_text:
        return empty_result(
            "no relevant text extracted from official sources", fetch_failures
        )

    # Step 3: extract claim-level fields from downloaded source text.
    structure_prompt = build_structure_prompt(county, sector, source_text)
    try:
        structured_response = call_with_retry(
            county, sector, "structure",
            lambda: deepseek_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": structure_prompt}],
                response_format={"type": "json_object"},
            ),
        )
        data = json.loads(structured_response.choices[0].message.content)
    except Exception as e:
        return empty_result(str(e), fetch_failures)

    # Step 4: independently audit against the same downloaded source text.
    verification_prompt = build_verification_prompt(
        county, sector, source_text, data
    )
    try:
        verified_response = call_with_retry(
            county, sector, "verification",
            lambda: deepseek_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": verification_prompt}],
                response_format={"type": "json_object"},
            ),
        )
        verified = json.loads(verified_response.choices[0].message.content)
    except Exception as e:
        return empty_result(f"verification failed: {e}", fetch_failures)

    # Step 5: hydrate model source IDs and verify every quote against source text.
    documents_by_id = {document["source_id"]: document for document in documents}
    verified["setback_claims"] = [
        hydrated
        for item in verified.get("setback_claims", [])
        if isinstance(item, dict)
        if (
            hydrated := hydrate_evidence_item(
                item, documents_by_id, county, sector
            )
        )
    ]
    verified["verified_facts"] = [
        hydrated
        for item in verified.get("verified_facts", [])
        if isinstance(item, dict)
        if (
            hydrated := hydrate_evidence_item(
                item, documents_by_id, county, sector
            )
        )
    ]
    verified["official_sources_checked"] = [
        hydrated
        for item in verified.get("official_sources_checked", [])
        if isinstance(item, dict)
        if (
            hydrated := hydrate_checked_source(item, documents_by_id, county)
        )
    ]
    return normalize_verified_result(verified, county, fetch_failures)


def fact_values(result: dict, fact_type: str) -> list[str]:
    return [
        fact.get("value", "")
        for fact in result.get("verified_facts", [])
        if fact.get("fact_type") == fact_type and fact.get("value")
    ]


def unique_join(values: list[str]) -> str:
    return "; ".join(dict.fromkeys(value for value in values if value))


def build_row(county: str, result: dict) -> dict:
    claims = result.get("setback_claims", [])
    facts = result.get("verified_facts", [])
    checked_sources = result.get("official_sources_checked", [])
    source_urls = [
        item.get("source_url", "") for item in [*claims, *facts, *checked_sources]
    ]
    source_years = [
        item.get("source_year", "") for item in [*claims, *facts, *checked_sources]
    ]
    return {
        "County": county,
        "Has_County_Specific_Setback": str(
            bool(result.get("has_county_specific_information"))
        ),
        "Has_Useful_Information": str(bool(result.get("has_useful_information"))),
        "Setback_Status": result.get("setback_status", "insufficient_evidence"),
        "Verification_Confidence": result.get("verification_confidence", "low"),
        "Ordinance_Status": unique_join(fact_values(result, "ordinance_status")),
        "Permit_Type": unique_join(fact_values(result, "permit_type")),
        "Setback_Distance": unique_join(
            [claim.get("distance", "") for claim in claims]
        ),
        "Setback_From": unique_join(
            [claim.get("measured_from", "") for claim in claims]
        ),
        "Applicability": unique_join(
            [claim.get("applicability", "") for claim in claims]
        ),
        "Rule_Origin": unique_join(
            [claim.get("rule_origin", "") for claim in claims]
        ),
        "Code_Citation": unique_join(
            [claim.get("code_citation", "") for claim in claims]
        ),
        "Fire_Code_References": unique_join(
            fact_values(result, "fire_code_reference")
        ),
        "Capacity_Thresholds": unique_join(
            fact_values(result, "capacity_threshold")
        ),
        "Verified_Setback_Claim_Count": len(claims),
        "Verified_Fact_Count": len(facts),
        "Evidence_Quote": unique_join(
            [claim.get("evidence_quote", "") for claim in claims]
        ),
        "Official_Source_URL": unique_join(
            [claim.get("source_url", "") for claim in claims]
        ),
        "Evidence_Link": unique_join(
            [
                build_evidence_link(
                    claim.get("source_url", ""),
                    claim.get("evidence_quote", ""),
                    claim.get("source_page", ""),
                )
                for claim in claims
            ]
        ),
        "Notes": result.get("notes", ""),
        "Verified_Sources_Checked": unique_join(source_urls),
        "Source_Years": unique_join(source_years),
        "Sources_Fetch_Failed": unique_join(result.get("fetch_failures", [])),
    }


def build_claim_rows(county: str, sector: str, result: dict) -> list[dict]:
    rows = []
    for index, claim in enumerate(result.get("setback_claims", []), 1):
        rows.append(
            {
                "County": county,
                "Sector": sector,
                "Claim_ID": f"{county}-{sector}-{index}",
                "Distance": claim.get("distance", ""),
                "Measured_From": claim.get("measured_from", ""),
                "Applicability": claim.get("applicability", ""),
                "Classification": claim.get("classification", ""),
                "Rule_Origin": claim.get("rule_origin", ""),
                "Code_Citation": claim.get("code_citation", ""),
                "Evidence_Quote": claim.get("evidence_quote", ""),
                "Official_Source_Title": claim.get("source_title", ""),
                "Official_Source_URL": claim.get("source_url", ""),
                "Source_Page": claim.get("source_page", ""),
                "Evidence_Link": build_evidence_link(
                    claim.get("source_url", ""),
                    claim.get("evidence_quote", ""),
                    claim.get("source_page", ""),
                ),
                "Source_Year": claim.get("source_year", ""),
                "Verification_Confidence": claim.get("confidence", ""),
            }
        )
    return rows


def run(sectors=("residential", "commercial"), counties=None, out_dir="."):
    gemini_api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not gemini_api_key:
        print("ERROR: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)
    deepseek_api_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not deepseek_api_key:
        print("ERROR: DEEPSEEK_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    gemini_client = genai.Client(api_key=gemini_api_key)
    deepseek_client = OpenAI(api_key=deepseek_api_key, base_url=DEEPSEEK_BASE_URL)
    cache_name = str(Path(out_dir) / ".bess_http_cache")
    http_session = requests_cache.CachedSession(
        cache_name=cache_name,
        backend="sqlite",
        expire_after=7 * 24 * 60 * 60,
        stale_if_error=True,
    )
    http_session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "application/pdf,*/*;q=0.8"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    counties = counties or CALIFORNIA_COUNTIES

    for sector in sectors:
        total = len(counties)
        out_path = os.path.join(out_dir, f"bess_{sector}.csv")
        claims_path = os.path.join(out_dir, f"bess_{sector}_setback_claims.csv")

        # Write incrementally (one county at a time, flushed immediately) so a
        # crash or interruption partway through a run still leaves completed
        # counties on disk instead of losing the whole sector.
        with (
            open(out_path, "w", newline="", encoding="utf-8") as out_f,
            open(claims_path, "w", newline="", encoding="utf-8") as claims_f,
        ):
            writer = csv.DictWriter(out_f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            claims_writer = csv.DictWriter(claims_f, fieldnames=CLAIM_CSV_FIELDS)
            claims_writer.writeheader()

            for i, county in enumerate(counties, 1):
                result = query_county(
                    gemini_client,
                    deepseek_client,
                    http_session,
                    county,
                    sector,
                )
                row = build_row(county, result)
                writer.writerow(row)
                out_f.flush()
                claims_writer.writerows(build_claim_rows(county, sector, result))
                claims_f.flush()

                status = row["Setback_Status"]
                claim_count = row["Verified_Setback_Claim_Count"]
                sources_checked = len(result.get("official_sources_checked", []))
                fetch_failed = len(result.get("fetch_failures", []))
                print(
                    f"[{i}/{total}] {county} - {sector}: "
                    f"{status} ({claim_count} verified setback claims, "
                    f"{sources_checked} sources checked, {fetch_failed} fetch failures)"
                )
                if fetch_failed:
                    for failure in result["fetch_failures"]:
                        print(f"    fetch failed: {failure}")
                time.sleep(CALL_DELAY)

        print(f"Wrote {out_path}")
        print(f"Wrote {claims_path}")


if __name__ == "__main__":
    run()
