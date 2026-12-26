from dataclasses import dataclass
import re

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_BULLET_URL_PATTERN = re.compile(r"[•\uf0b7]\s*(?:https?://|www\.)", flags=re.IGNORECASE)
_BULLET_BIB_ITEM_PATTERN = re.compile(r"[•\uf0b7]\s*[A-Z][^\n•\uf0b7]{5,90}\b(?:19|20)\d{2}\b")
_WRAPPED_URL_NOISE_PATTERN = re.compile(
    r"(?:https?://|www\.|&ved=|&ei=|&tbm=isch|source=lnms)", flags=re.IGNORECASE
)
_ROMAN_HEADING_PATTERN = re.compile(
    r"(?:^|[\n\s])(?:XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\.\s+[A-Za-z]"
)
_DOTTED_LEADER_PAGE_PATTERN = re.compile(r"(?:\.{4,}|…{2,})\s*\d+\b")
_PUBLICATION_LABEL_PATTERN = re.compile(
    r"\b(?:citation|compiled\s+by|published\s+by|printed\s+by|cover\s+picture|edited\s+by|copies|year|isbn|issn)\s*:",
    flags=re.IGNORECASE,
)
_STANDALONE_CITATION_HEADER_PATTERN = re.compile(
    r"(?:^|\n)\s*citation\s*(?:\n|:)",
    flags=re.IGNORECASE,
)
_AUTHOR_INITIAL_PATTERN = re.compile(r"\b[A-Z]\.\s*[A-Z]|\b[A-Z][a-z]+,\s*[A-Z]\.")
_COPYRIGHT_PATTERN = re.compile(r"©\s*(?:19|20)\d{2}")
_PERSON_TITLE_PATTERN = re.compile(r"\b(?:Dr|Prof|Shri|Smt|Mrs|Mr|Er)\.?\b", flags=re.IGNORECASE)
_WORD_PATTERN = re.compile(r"[A-Za-z0-9\u0900-\u097F\u0C00-\u0C7F]+")

# Actionable field / biology / management prose markers (never match cover/TOC/credits alone)
_STRONG_BODY_PROSE_MARKERS = (
    "damage symptoms",
    "cultural control",
    "biological control",
    "mechanical control",
    "chemical control",
    "favourable conditions",
    "favorable conditions",
    "survival and spread",
    "biology:",
    "parasitoids:",
    "predators:",
    "life cycle",
    "do not ",
    "pheromone trap",
    "sticky trap",
    "raised bed",
    "summer ploughing",
    "trap crop",
    "resistant variety",
    "tolerant variety",
    "biopesticide",
    "waiting period",
    "feeding potential",
)

_PEST_DISEASE_TERMS = (
    "helicoverpa",
    "pod borer",
    "fruit borer",
    "whitefly",
    "bemisia",
    "spodoptera",
    "tobacco caterpillar",
    "leaf miner",
    "tuta absoluta",
    "aphid",
    "mealybug",
    "thrips",
    "nematode",
    "meloidogyne",
    "early blight",
    "late blight",
    "fusarium wilt",
    "bacterial wilt",
    "leaf curl",
    "damping off",
    "powdery mildew",
    "rodent",
    "insectary",
    "natural enemies",
    "pest management",
    "ipm",
)

_CREDIT_PHRASES = (
    "working group",
    "vice-chairmen",
    "chairman",
    "core members",
    "contributions by",
    "external experts",
    "for internal circulation only",
    "compiled by",
    "advice of experts",
    "region-wise distribution of pests provided by",
)

_COVER_PHRASES = (
    "package no.",
    "department of agriculture",
    "ministry of agriculture",
    "government of india",
    "quarantine and storage",
    "national institute of plant health",
    "national centre for",
)


@dataclass(frozen=True)
class ChunkQualityAssessment:
    quality_status: str          # "indexed" | "low_value_downranked" | "excluded_low_value"
    content_category: str        # "agricultural_guidance" | "agricultural_content" | "mixed_with_references" | "bibliography" | "table_of_contents" | "contributor_credits" | "cover_page" | "short_stub"
    exclude_from_results: bool
    ranking_adjustment: float
    reasons: tuple[str, ...]
    non_url_word_count: int
    url_count: int


def classify_chunk_quality(text: str) -> ChunkQualityAssessment:
    """
    Conservatively classify a text chunk into quality tiers without deleting source data.
    Preserves all genuine pest, disease, crop management, biological control, and safety
    content—even on pages containing photo/source URLs—while filtering pure boilerplate
    (cover pages, contributor credits, table of contents, URL-only references, and stubs).
    """
    raw = (text or "").strip()
    urls = _URL_PATTERN.findall(raw)
    url_count = len(urls)
    url_chars = sum(len(u) for u in urls)
    total_chars = max(1, len(raw))
    url_char_ratio = url_chars / total_chars

    non_url_text = _URL_PATTERN.sub(" ", raw)
    non_url_cleaned = re.sub(r"\b\d+\.", " ", non_url_text)
    words = _WORD_PATTERN.findall(non_url_cleaned)
    alpha_words = [w for w in words if not w.isdigit()]
    non_url_word_count = len(alpha_words)
    alnum_count = sum(len(w) for w in alpha_words)

    low = non_url_text.lower()
    has_bullets = ("\uf0b7" in raw) or ("•" in raw)
    has_prose_marker = any(marker in low for marker in _STRONG_BODY_PROSE_MARKERS)
    bullet_url_hits = len(_BULLET_URL_PATTERN.findall(raw))
    bullet_bib_hits = len(_BULLET_BIB_ITEM_PATTERN.findall(non_url_text))
    wrapped_url_noise = len(_WRAPPED_URL_NOISE_PATTERN.findall(raw))
    has_references_header = bool(
        re.search(r"(?:^|\n|\s)(?:\d+\s+)?(?:[ivx]+\.\s*)?references\b", low)
    )

    is_bibliography_block = not has_prose_marker and (
        (url_count >= 3 and not has_bullets and (non_url_word_count < 35 or url_char_ratio >= 0.45))
        or (has_references_header and bullet_bib_hits >= 2)
        or (bullet_bib_hits >= 3 and (url_count >= 1 or has_references_header))
        or (bullet_url_hits >= 2 and non_url_word_count < 85)
        or (url_count >= 3 and wrapped_url_noise >= 5 and non_url_word_count < 65)
    )

    # 1. Pure bibliography / URL-only reference pages (check before short_stub so URL lists report accurate category)
    if is_bibliography_block:
        return ChunkQualityAssessment(
            quality_status="excluded_low_value",
            content_category="bibliography",
            exclude_from_results=True,
            ranking_adjustment=-0.20,
            reasons=("bibliography_or_url_references_only",),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    has_strong_body = has_prose_marker or has_bullets
    has_pest_disease = any(term in low for term in _PEST_DISEASE_TERMS)

    # 2. Empty or ultra-short page/caption stubs (e.g., standalone page numbers or 1-line plate labels)
    if non_url_word_count < 10 or alnum_count < 45:
        return ChunkQualityAssessment(
            quality_status="excluded_low_value",
            content_category="short_stub",
            exclude_from_results=True,
            ranking_adjustment=-0.25,
            reasons=("ultra_short_or_page_stub",),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    # Require lowercase letters before period so Roman headings like VIII./XVIII. don't count as sentences
    sentence_ends = len(re.findall(r"[a-z]{3,}\.\s", non_url_text))

    # 3. Contributor credits, editorial working group, citation, compiler & publication blocks
    credit_hits = sum(1 for phrase in _CREDIT_PHRASES if phrase in low)
    person_titles = len(_PERSON_TITLE_PATTERN.findall(non_url_text))
    pub_label_hits = len(_PUBLICATION_LABEL_PATTERN.findall(non_url_text))
    has_standalone_citation = bool(_STANDALONE_CITATION_HEADER_PATTERN.search(non_url_text))
    author_initial_hits = len(_AUTHOR_INITIAL_PATTERN.findall(non_url_text))
    has_copyright = bool(_COPYRIGHT_PATTERN.search(non_url_text))
    if not has_strong_body and (
        (credit_hits >= 1 and person_titles >= 2)
        or person_titles >= 5
        or (pub_label_hits >= 2 and sentence_ends <= 3)
        or (pub_label_hits >= 1 and has_copyright and sentence_ends <= 3)
        or (has_standalone_citation and author_initial_hits >= 5)
    ):
        reason = (
            "citation_or_compiler_credits_block"
            if (
                pub_label_hits >= 2
                or (pub_label_hits >= 1 and has_copyright)
                or has_standalone_citation
            )
            else "contributor_credits_or_acknowledgements"
        )
        return ChunkQualityAssessment(
            quality_status="excluded_low_value",
            content_category="contributor_credits",
            exclude_from_results=True,
            ranking_adjustment=-0.20,
            reasons=(reason,),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    # 4. Table of Contents: Roman-numeral outlines OR dotted-leader entries followed by page numbers
    roman_headings = len(_ROMAN_HEADING_PATTERN.findall(raw))
    dotted_toc_entries = len(_DOTTED_LEADER_PAGE_PATTERN.findall(raw))
    has_toc_header = bool(re.search(r"\b(?:table of contents|contents)\b", low))
    if not has_bullets and (
        (dotted_toc_entries >= 2 and sentence_ends <= 2)
        or (dotted_toc_entries >= 1 and has_toc_header and sentence_ends <= 2)
        or (has_toc_header and roman_headings >= 3 and sentence_ends <= 1)
        or (roman_headings >= 4 and non_url_word_count < 160 and sentence_ends <= 1)
    ):
        reason = (
            "dotted_leader_table_of_contents"
            if dotted_toc_entries >= 2 or (dotted_toc_entries >= 1 and has_toc_header)
            else "table_of_contents_outline"
        )
        return ChunkQualityAssessment(
            quality_status="excluded_low_value",
            content_category="table_of_contents",
            exclude_from_results=True,
            ranking_adjustment=-0.20,
            reasons=(reason,),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    # 4. Cover / institutional title block page
    cover_hits = sum(1 for phrase in _COVER_PHRASES if phrase in low)
    if cover_hits >= 2 and non_url_word_count < 95 and not has_strong_body and sentence_ends <= 1:
        return ChunkQualityAssessment(
            quality_status="excluded_low_value",
            content_category="cover_page",
            exclude_from_results=True,
            ranking_adjustment=-0.20,
            reasons=("cover_or_institutional_title_block",),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    # 5. Mixed content containing useful safety/biological text alongside heavy URLs or References header
    has_references_heading = bool(re.search(r"(?:^|\n)\s*(?:[IVX]+\.\s*)?references\b", low))
    if (url_count >= 5 and url_char_ratio >= 0.28) or (has_references_heading and url_count >= 4):
        return ChunkQualityAssessment(
            quality_status="low_value_downranked",
            content_category="mixed_with_references",
            exclude_from_results=False,
            ranking_adjustment=-0.035,
            reasons=("useful_content_with_heavy_reference_urls",),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    # 7. High-value vs standard agricultural content
    if has_strong_body and has_pest_disease:
        return ChunkQualityAssessment(
            quality_status="indexed",
            content_category="agricultural_guidance",
            exclude_from_results=False,
            ranking_adjustment=0.025,
            reasons=("actionable_pest_disease_or_ipm_guidance",),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    if has_strong_body or has_pest_disease:
        return ChunkQualityAssessment(
            quality_status="indexed",
            content_category="agricultural_guidance",
            exclude_from_results=False,
            ranking_adjustment=0.015,
            reasons=("relevant_agricultural_content",),
            non_url_word_count=non_url_word_count,
            url_count=url_count,
        )

    return ChunkQualityAssessment(
        quality_status="indexed",
        content_category="agricultural_content",
        exclude_from_results=False,
        ranking_adjustment=0.0,
        reasons=("general_body_content",),
        non_url_word_count=non_url_word_count,
        url_count=url_count,
    )
