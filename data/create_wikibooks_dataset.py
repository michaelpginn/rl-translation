"""One-time script: build a sentence-level English Wikibooks (incl. Wikijunior) dataset
that excludes any page (chapter) used in FLORES+, and push it to the Hugging Face Hub.
Other chapters of the same book are kept.

Usage:
    uv run python data/create_wikibooks_dataset.py [--no-push]
"""

import argparse
import logging

from wiki_dump_utils import build_dataset, download_and_extract, load_flores_urls, normalize_url

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DUMP_URL = "https://dumps.wikimedia.org/other/mediawiki_content_current/enwikibooks/2026-12-01/xml/bzip2/enwikibooks-2026-12-01-p1p487407.xml.bz2"
HF_REPO = "lecslab/wikibooks-exclude-flores"
WIKI_URL_PREFIX = "https://en.wikibooks.org/wiki/"
# 0 = main (books), 110 = Wikijunior (also used in FLORES+)
NAMESPACES = {"0", "110"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-push", action="store_true", help="Build but don't upload")
    args = parser.parse_args()

    xml_path = download_and_extract(DUMP_URL)
    flores_urls = load_flores_urls()
    dataset = build_dataset(
        xml_path,
        WIKI_URL_PREFIX,
        is_excluded=lambda title, url: normalize_url(url) in flores_urls,
        namespaces=NAMESPACES,
    )
    if not args.no_push:
        dataset.push_to_hub(HF_REPO)
        logger.info(f"Pushed to https://huggingface.co/datasets/{HF_REPO}")


if __name__ == "__main__":
    main()
