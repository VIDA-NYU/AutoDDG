from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from beartype import beartype

from ..llm import LLMClient
from ..utils import load_prompts

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


@beartype
@dataclass(frozen=True)
class RecordFile:
    """
    One table of a record, as the record description sees it

    Args:
        name: File name (or the table's name inside an archive)
        profile_text: Profile of the whole table as text: size, one line per column (type,
            range, mean, distinct values), first rows. Built by the caller from its profiler
        notes: Short coverage notes shown next to the name, e.g. ``"time 2001 to 2021"``
        semantics: Column meanings, if the caller has them (semantic types, codebook value
            labels, or AutoDDG's semantic profile); shown under the profile
    """

    name: str
    profile_text: str
    notes: str | None = None
    semantics: str | None = None


@beartype
class RecordDescriptionGenerator:
    """
    Generate one description for a whole record: a deposit that holds several tables, often a
    README or codebook, and sometimes a linked paper

    ``DatasetDescriptionGenerator`` describes one table from its sample and profile. A
    repository record is what a curator describes and what a searcher lands on, so this
    describes the record from all of its tables' profiles plus its documentation, written as a
    draft for a curator to edit. The tables are given as facts (profiles, column meanings), not
    as per-table descriptions: summarizing per-table summaries loses the ranges and carries
    their mistakes into the record text.

    The prompt pieces are in ``prompts.yaml`` under ``record_description``.

    Args:
        client: An ``LLMClient`` or an OpenAI-compatible client
        model_name: Model to call
        temperature: Sampling temperature
        repository: How the prompt names the repository, e.g. "NYU's research data repository"
        min_words: Lower end of the requested length
        max_words: Upper end of the requested length
        max_file_chars: Cut each table's profile text to this many characters. Default None, no cut:
            on UltraViolet, feeding every table whole raised curator-claim recall (51% to 58%) with fewer
            unbacked claims; set a cap only for a model with a small context window
        max_tables_chars: Cut all tables together to this many characters. Default None, no cut
    """

    def __init__(
        self,
        client: LLMClient | Any,
        model_name: str,
        temperature: float = 0.0,
        repository: str = "a research data repository",
        min_words: int = 120,
        max_words: int = 200,
        max_file_chars: int | None = None,
        max_tables_chars: int | None = None,
    ) -> None:
        if isinstance(client, LLMClient):
            self.llm_client = client
        else:
            from ..llm import OpenAICompatibleClient

            self.llm_client = OpenAICompatibleClient(client)
        self.model = model_name
        self.temperature = float(temperature)
        self.repository = repository
        self.min_words = int(min_words)
        self.max_words = int(max_words)
        self.max_file_chars = max_file_chars
        self.max_tables_chars = max_tables_chars
        self._prompts: dict[str, str] = dict(load_prompts()["record_description"])

    def _file_block(self, record_file: RecordFile) -> str:
        notes = f" ({record_file.notes})" if record_file.notes else ""
        profile = record_file.profile_text
        if self.max_file_chars is not None:
            profile = profile[: self.max_file_chars]
        block = f"### {record_file.name}{notes}\n{profile}"
        if record_file.semantics:
            block += f"\n{self._prompts['semantics_label']}\n{record_file.semantics}"
        return block

    def build_prompt(
        self,
        title: str,
        files: Sequence[RecordFile],
        documentation: str | None = None,
        provenance: str | None = None,
        forbid_unknown_lines: bool = False,
        relations: str | None = None,
    ) -> str:
        """
        The prompt for one record, without calling the model

        Args:
            title: The record's title
            files: The record's tables, in the order to show them
            documentation: README / codebook text, if the record has one
            provenance: What a linked paper says about how the data came about, one fact per
                line (e.g. a provenance sheet), if there is one
            forbid_unknown_lines: Also tell the model never to write that something is "not
                specified"; worth it for records without documentation
            relations: Links between the record's files that the caller found (shared keys,
                split tables, code that reads a table), one per line

        Returns:
            The prompt
        """

        tables = "\n\n".join(self._file_block(f) for f in files)
        if self.max_tables_chars is not None:
            tables = tables[: self.max_tables_chars]
        p = self._prompts
        parts = [p["introduction"].format(repository=self.repository, title=title)]
        if documentation:
            parts.append(p["documentation_instruction"].format(documentation=documentation))
        if provenance:
            parts.append(p["provenance_instruction"].format(provenance=provenance))
        parts.append(p["tables_instruction"].format(tables=tables))
        if relations:
            parts.append(p["relations_instruction"].format(relations=relations))
        parts.append(
            p["closing_instruction"].format(
                min_words=self.min_words,
                max_words=self.max_words,
                missing_info_rule=p["missing_info_rule"] if forbid_unknown_lines else "",
            )
        )
        return "\n".join(parts)

    @staticmethod
    def parse_description(reply: str) -> str:
        """The description from the model's reply: the JSON ``description`` field, or the
        reply itself when it isn't that JSON"""

        text = _FENCE.sub("", reply.strip())
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return reply.strip()
        if isinstance(parsed, dict) and isinstance(parsed.get("description"), str):
            return parsed["description"].strip()
        return reply.strip()

    def generate_description(
        self,
        title: str,
        files: Sequence[RecordFile],
        documentation: str | None = None,
        provenance: str | None = None,
        forbid_unknown_lines: bool = False,
        relations: str | None = None,
    ) -> tuple[str, str]:
        """
        Call the model and return prompt and description

        Args: as ``build_prompt``

        Returns:
            (prompt, description)
        """

        prompt = self.build_prompt(
            title, files, documentation, provenance, forbid_unknown_lines, relations
        )
        response = self.llm_client.chat_completions_create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )
        reply = response["choices"][0]["message"]["content"] or ""
        return prompt, self.parse_description(reply)
