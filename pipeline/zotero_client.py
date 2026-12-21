"""Zotero storage client.

Wraps ``pyzotero`` to expose existing DOIs for deduplication, and batch-create ``journalArticle`` items for high-scoring
papers. Zotero failures are logged and swallowed so they never crash the run.
"""

from __future__ import annotations

import logging

from pyzotero import zotero

from config import PipelineConfig
from pipeline.models import RankedPaper
from pipeline.tags import normalize_tags

logger = logging.getLogger(__name__)

# Zotero's write API accepts at most 50 items per create call.
_ZOTERO_BATCH_SIZE = 50


class ZoteroClient:
    """Thin wrapper over pyzotero for the pipeline's needs."""

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize the client.

        Args:
            config: The pipeline configuration.
        """
        self._config = config
        self._zot = zotero.Zotero(
            config.secrets.zotero_user_id,
            config.secrets.zotero_library_type,
            config.secrets.zotero_api_key,
        )

    def existing_dois(self) -> set[str]:
        """Fetch all DOIs currently present in the library.

        Returns:
            A set of lower-cased DOIs (empty if the fetch fails).
        """
        dois: set[str] = set()
        try:
            items = self._zot.everything(self._zot.items())
        except Exception as exc:  # noqa: BLE001 - non-fatal
            logger.error("Could not fetch existing Zotero DOIs: %s", exc)
            return dois
        for item in items:
            doi = item.get("data", {}).get("DOI")
            if doi:
                dois.add(doi.strip().lower())
        logger.info("Found %d existing DOI(s) in Zotero library", len(dois))
        return dois

    def _build_item(self, paper: RankedPaper) -> dict:
        """Build a Zotero ``journalArticle`` item payload for a paper.

        Args:
            paper: The ranked paper.

        Returns:
            A Zotero item template dict.
        """
        creators = []
        for name in paper.authors:
            parts = name.rsplit(" ", 1)
            if len(parts) == 2:
                creators.append(
                    {
                        "creatorType": "author",
                        "firstName": parts[0],
                        "lastName": parts[1],
                    }
                )
            else:
                creators.append(
                    {"creatorType": "author", "lastName": name, "firstName": ""}
                )

        tags = [{"tag": t} for t in normalize_tags(paper.tags)]

        return {
            "itemType": "journalArticle",
            "title": paper.title,
            "creators": creators,
            "abstractNote": paper.abstract or "",
            "publicationTitle": paper.journal or "",
            "date": str(paper.year) if paper.year else "",
            "DOI": paper.doi or "",
            "url": paper.url or "",
            "tags": tags,
        }

    def add_papers(self, papers: list[RankedPaper]) -> list[str]:
        """Batch-create Zotero items for the given papers.

        Args:
            papers: The papers to add (already filtered by score by the caller).

        Returns:
            Titles of papers that were successfully added.
        """
        if not papers:
            return []

        added: list[str] = []

        for start in range(0, len(papers), _ZOTERO_BATCH_SIZE):
            batch = papers[start : start + _ZOTERO_BATCH_SIZE]
            templates = [self._build_item(p) for p in batch]
            try:
                resp = self._zot.create_items(templates)
            except Exception as exc:  # noqa: BLE001 - non-fatal
                logger.error("Zotero batch create failed: %s", exc)
                continue

            for idx_str in resp.get("successful", {}):
                title = batch[int(idx_str)].title
                added.append(title)
                logger.info("Added to Zotero: %s", title)

            for idx_str, err in resp.get("failed", {}).items():
                logger.error(
                    "Zotero rejected %r: %s", batch[int(idx_str)].title, err
                )

        logger.info("Added %d paper(s) to Zotero", len(added))
        return added
