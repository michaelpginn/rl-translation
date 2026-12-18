"""Shared helpers for building sentence-level datasets from Wikimedia XML dumps."""

import bz2
import logging
import re
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

import mwparserfromhell
import pysbd
from datasets import Dataset, load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent
FLORES_DATASET = "openlanguagedata/flores_plus"

MIN_WORDS = 5
MAX_WORDS = 100

# Lines starting with these are headings, lists, tables, indents, etc. -- not prose.
NON_PROSE_PREFIXES = ("=", "*", "#", ":", ";", "{", "|", "!", "<", "[[", "__")
# Link namespaces whose content is not running text
NON_TEXT_LINK_PREFIXES = ("file:", "image:", "category:", "media:")
# Inline formatting tags whose contents are part of running text (everything else,
# e.g. <ref>, <gallery>, tables, <mapframe>, is dropped)
INLINE_TAGS = {
    "b",
    "i",
    "u",
    "em",
    "strong",
    "span",
    "small",
    "big",
    "abbr",
    "sub",
    "sup",
}


def download_and_extract(dump_url: str) -> Path:
    """Download a bz2 dump into data/ and decompress it. Returns the XML path."""
    bz2_path = DATA_DIR / Path(urlsplit(dump_url).path).name
    xml_path = bz2_path.with_suffix("")  # strip .bz2
    if not bz2_path.exists():
        logger.info(f"Downloading {dump_url} -> {bz2_path}")
        tmp = bz2_path.with_suffix(".bz2.part")
        # Wikimedia rejects the default Python-urllib User-Agent with a 403
        req = urllib.request.Request(
            dump_url, headers={"User-Agent": "rl-translation-cycles-data-script/0.1"}
        )
        with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0)) or None
            with tqdm(total=total, unit="B", unit_scale=True) as pbar:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp.rename(bz2_path)
    if not xml_path.exists():
        logger.info(f"Decompressing {bz2_path} -> {xml_path}")
        tmp = xml_path.with_suffix(".xml.part")
        with bz2.open(bz2_path, "rb") as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        tmp.rename(xml_path)
    return xml_path


def normalize_url(url: str) -> str:
    """Drop query params/fragments, decode percent-escapes, and use underscores."""
    parts = urlsplit(url.strip())
    path = unquote(parts.path).replace(" ", "_")
    return f"https://{parts.netloc.lower()}{path}"


def load_flores_urls() -> set[str]:
    urls: set[str] = set()
    for split in ["dev", "devtest"]:
        ds = load_dataset(FLORES_DATASET, "eng_Latn", split=split)
        urls.update(normalize_url(u) for u in ds["url"] if u)  # type:ignore
    logger.info(f"Found {len(urls)} unique FLORES+ source URLs")
    return urls


def iter_pages(xml_path: Path, namespaces: set[str] = {"0"}):
    """Yield (id, title, wikitext) for non-redirect pages in the given namespaces."""
    ns_id = ns_title = ns_text = ns_ns = ns_redirect = None
    for event, elem in ET.iterparse(xml_path, events=("end",)):
        tag = elem.tag
        if not tag.endswith("}page"):
            continue
        prefix = tag[: -len("page")]
        if ns_id is None:
            ns_id, ns_title, ns_ns = f"{prefix}id", f"{prefix}title", f"{prefix}ns"
            ns_text, ns_redirect = f"{prefix}revision/{prefix}text", f"{prefix}redirect"
        if elem.findtext(ns_ns) in namespaces and elem.find(ns_redirect) is None:
            yield (
                elem.findtext(ns_id),
                elem.findtext(ns_title),
                elem.findtext(ns_text) or "",
            )
        elem.clear()


def extract_paragraphs(wikitext: str) -> list[str]:
    """Return plain-text prose paragraphs, skipping headings, lists, tables, templates, etc."""
    code = mwparserfromhell.parse(wikitext)
    # Remove templates (incl. listings, infoboxes), tags (refs, galleries), comments,
    # and file/category links before splitting into lines, since these can span lines.
    for node in code.filter(recursive=False):
        if (
            isinstance(
                node, (mwparserfromhell.nodes.Template, mwparserfromhell.nodes.Comment)
            )
            or isinstance(node, mwparserfromhell.nodes.Tag)
            and (str(node.tag).strip().lower() not in INLINE_TAGS)
            or isinstance(node, mwparserfromhell.nodes.Wikilink)
            and str(node.title).strip().lower().startswith(NON_TEXT_LINK_PREFIXES)
        ):
            code.remove(node)
    paragraphs = []
    for line in str(code).split("\n"):
        line = line.strip()
        if not line or line.startswith(NON_PROSE_PREFIXES):
            continue
        text = mwparserfromhell.parse(line).strip_code(normalize=True, collapse=True)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def is_good_sentence(s: str) -> bool:
    n_words = len(s.split())
    return (
        MIN_WORDS <= n_words <= MAX_WORDS
        and s[0].isupper()
        and re.search(r"[.!?][\"'”’)]*$", s) is not None
        and not re.search(r"[\[\]{}|<>=]", s)  # leftover markup
    )


def extract_sentences(wikitext: str, segmenter: pysbd.Segmenter) -> list[str]:
    sentences = []
    for paragraph in extract_paragraphs(wikitext):
        for sent in segmenter.segment(paragraph):
            sent = sent.strip()
            if sent and is_good_sentence(sent):
                sentences.append(sent)
    return sentences


def build_dataset(
    xml_path: Path,
    url_prefix: str,
    is_excluded,
    namespaces: set[str] = {"0"},
) -> Dataset:
    """Build a dataset of sentences with text/id/url fields.

    `is_excluded(title, url)` returns True for pages to skip (e.g. used in FLORES).
    """
    segmenter = pysbd.Segmenter(language="en", clean=False)
    rows: dict[str, list[str]] = {"text": [], "id": [], "url": []}
    n_pages = n_excluded = 0
    for page_id, title, wikitext in tqdm(
        iter_pages(xml_path, namespaces), desc="Pages"
    ):
        url = url_prefix + title.replace(" ", "_")
        if is_excluded(title, url):
            n_excluded += 1
            continue
        n_pages += 1
        for sent in extract_sentences(wikitext, segmenter):
            rows["text"].append(sent)
            rows["id"].append(page_id)
            rows["url"].append(url)
    logger.info(
        f"Kept {n_pages} pages, excluded {n_excluded} FLORES pages, "
        f"extracted {len(rows['text'])} sentences"
    )
    dataset = Dataset.from_dict(rows).shuffle(seed=0)
    logger.info(f"Examples: {dataset[:10]['text']}")
    return dataset
