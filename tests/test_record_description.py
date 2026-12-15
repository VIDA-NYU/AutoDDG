"""Record-level descriptions (RecordDescriptionGenerator, AutoDDG.describe_record), offline"""

from __future__ import annotations

from typing import Any

from autoddg import AutoDDG, RecordDescriptionGenerator, RecordFile
from autoddg.llm import LLMClient


class FakeClient(LLMClient):
    """LLMClient that answers with a fixed reply and keeps every call"""

    def __init__(self, reply: str = '{"description": "A record."}') -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def chat_completions_create(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append({"model": model, "messages": messages, "temperature": temperature})
        return {"choices": [{"message": {"role": "assistant", "content": self.reply}}]}


# The record prompt as it was tuned and evaluated (baseline "V0"), plus two rules added after the
# evaluation (ranges from the profiles, no invented names); written out by hand so the
# yaml pieces are checked against it character for character.
V0 = (
    (
        "Draft the description for a dataset record in NYU's research data repository, "
        "for a curator to edit."
    )
    + """

Record title: {title}

{documentation}Tables in the record (profiled over every row):
{tables}

Write 120 to 200 words: what the data is and covers (variables, place, time span, size), who
produced it and why, and how it was collected, as far as the inputs say. State only what the
inputs support; leave out anything they don't say rather than guessing. Take ranges, dates and counts from the column profiles, not the first rows, and don't give the record or its files a title or name of your own. Plain prose, no headings.

Return JSON only: {{"description": "..."}}
"""
)
V0_NO_UNKNOWNS = V0.replace(
    "leave out anything they don't say rather than guessing.",
    "leave out anything they don't say rather than guessing, and never write that something is "
    '"not specified" or "not available".',
)
V0_PAPER = V0.replace(
    "{documentation}Tables in the record",
    "{documentation}{paper}The paper describes the whole study; this record may hold only part of "
    "its data. Describe the tables below as the record's data, and use the paper only for who made "
    "the data, why, and how it was collected. If the paper names data that is not in these tables, "
    "do not say the record contains it.\n\nTables in the record",
)

PROFILE_A = (
    "Column profile:\nrows: 399, columns: 2\nparticipant_id: Text, 399 distinct\n"
    "lindt: Integer, range 0 to 1, mean 0.73, 2 distinct\n\nFirst rows:\n"
    "participant_id,lindt\np1,1\np2,0\np3,1"
)
PROFILE_B = "Column profile:\nrows: 60, columns: 1\ncondition: Text, 3 distinct"
FILES = [
    RecordFile(
        name="experiment.csv", profile_text=PROFILE_A, notes="time 2024-06-01 to 2024-07-30"
    ),
    RecordFile(name="preliminary.csv", profile_text=PROFILE_B),
]
TABLES = (
    f"### experiment.csv (time 2024-06-01 to 2024-07-30)\n{PROFILE_A}\n\n"
    f"### preliminary.csv\n{PROFILE_B}"
)
README = "Collected at NYU by L. Xu.\nlindt: 1 = chose Lindt"


def generator(**kwargs: Any) -> RecordDescriptionGenerator:
    return RecordDescriptionGenerator(
        FakeClient(), "model", repository="NYU's research data repository", **kwargs
    )


def test_prompt_matches_the_evaluated_prompt_with_documentation():
    prompt = generator().build_prompt("Zero-Price Effect", FILES, documentation=README)
    documentation = f"Documentation (README / codebook):\n{README}\n\n"
    assert prompt == V0.format(
        title="Zero-Price Effect", documentation=documentation, tables=TABLES
    )


def test_prompt_without_documentation_drops_the_section():
    prompt = generator().build_prompt("Zero-Price Effect", FILES)
    assert prompt == V0.format(title="Zero-Price Effect", documentation="", tables=TABLES)
    assert "Documentation" not in prompt


def test_forbid_unknown_lines_matches_the_no_readme_winner():
    prompt = generator().build_prompt("T", FILES, forbid_unknown_lines=True)
    assert prompt == V0_NO_UNKNOWNS.format(title="T", documentation="", tables=TABLES)


def test_provenance_matches_the_paper_prompt():
    sheet = "- creators: L. Xu\n- funding: Dean's Undergraduate Research Fund"
    prompt = generator().build_prompt("T", FILES, documentation=README, provenance=sheet)
    paper = (
        "Provenance from the linked paper (from its methods, data and funding sections):\n"
        f"{sheet}\n\n"
    )
    documentation = f"Documentation (README / codebook):\n{README}\n\n"
    assert prompt == V0_PAPER.format(
        title="T", documentation=documentation, paper=paper, tables=TABLES
    )


def test_default_repository_is_generic():
    prompt = RecordDescriptionGenerator(FakeClient(), "model").build_prompt("T", FILES)
    assert "dataset record in a research data repository, for a curator" in prompt
    assert "NYU" not in prompt


def test_per_file_cut_applies_to_the_profile_only():
    long = RecordFile(name="wide.csv", profile_text="x" * 5000, notes="time 2001 to 2021")
    prompt = generator(max_file_chars=100).build_prompt("T", [long])
    assert "### wide.csv (time 2001 to 2021)\n" + "x" * 100 + "\n\nWrite 120" in prompt


def test_no_cut_by_default_and_total_cut_on_request():
    files = [RecordFile(name=f"t{i}.csv", profile_text="y" * 1000) for i in range(20)]
    cut = generator(max_tables_chars=12000).build_prompt("T", files)
    whole = generator().build_prompt("T", files)

    def tables(prompt: str) -> str:
        return prompt.split("(profiled over every row):\n", 1)[1].split("\n\nWrite", 1)[0]

    assert len(tables(cut)) == 12000
    assert tables(whole).count("### t") == 20


def test_semantics_go_under_the_profile():
    f = RecordFile(
        name="bias.csv",
        profile_text="state_exp_asian: Float",
        semantics="state_exp_asian: explicit bias score",
    )
    prompt = generator().build_prompt("T", [f])
    assert (
        "### bias.csv\nstate_exp_asian: Float\n"
        "Column meanings:\nstate_exp_asian: explicit bias score\n" in prompt
    )


def test_user_supplied_braces_are_kept():
    f = RecordFile(name="j.csv", profile_text='{"a": 1}')
    prompt = generator().build_prompt("Title {x}", [f], documentation="see {appendix}")
    assert (
        "Record title: Title {x}" in prompt and "see {appendix}" in prompt and '{"a": 1}' in prompt
    )


def test_parse_description():
    parse = RecordDescriptionGenerator.parse_description
    assert parse('{"description": " A record. "}') == "A record."
    assert parse('```json\n{"description": "Fenced."}\n```') == "Fenced."
    assert parse("Plain text, no JSON.") == "Plain text, no JSON."
    assert parse('["not", "a dict"]') == '["not", "a dict"]'


def test_generate_sends_one_user_message_at_the_set_temperature():
    client = FakeClient()
    gen = RecordDescriptionGenerator(client, "gemini", temperature=0.0)
    prompt, description = gen.generate_description("T", FILES, documentation=README)
    assert description == "A record."
    (call,) = client.calls
    assert call["model"] == "gemini" and call["temperature"] == 0.0
    assert call["messages"] == [{"role": "user", "content": prompt}]


def test_autoddg_describe_record():
    client = FakeClient('{"description": "Two tables from a choice experiment."}')
    pipe = AutoDDG(
        client=client, model_name="gemini", record_repository="NYU's research data repository"
    )
    prompt, description = pipe.describe_record("Zero-Price Effect", FILES, documentation=README)
    assert description == "Two tables from a choice experiment."
    assert prompt.startswith(
        "Draft the description for a dataset record in NYU's research data repository"
    )
    assert len(client.calls) == 1


def test_relations_go_after_the_tables_and_are_optional():
    relations = "- experiment.csv and preliminary.csv share the key column participant_id"
    with_rel = generator().build_prompt("T", FILES, relations=relations)
    without = generator().build_prompt("T", FILES)
    assert without == V0.format(title="T", documentation="", tables=TABLES)
    assert (
        f"{TABLES}\n\nHow the record's files relate "
        "(found in the data and the record's metadata):\n"
        f"{relations}\n\nWrite 120 to 200 words" in with_rel
    )


def test_autoddg_describe_record_passes_relations():
    client = FakeClient()
    pipe = AutoDDG(client=client, model_name="gemini")
    prompt, _ = pipe.describe_record("T", FILES, relations="- a.csv is split over 3 files")
    assert "- a.csv is split over 3 files" in client.calls[0]["messages"][0]["content"]
    assert "- a.csv is split over 3 files" in prompt
