"""Wrap spaCy + benepar and convert parsed sentences to JSON trees."""
from __future__ import annotations

import re
from typing import Any


class BeneparParser:
    def __init__(
        self,
        benepar_model: str = "benepar_en3",
        spacy_model: str = "en_core_web_sm",
        batch_size: int = 64,
        split_sentences: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        try:
            import benepar  # noqa: F401 -- registers the spaCy benepar component
            import spacy

            self.nlp = spacy.load(spacy_model)
            self.nlp.add_pipe("benepar", config={"model": benepar_model})
        except (ImportError, LookupError, OSError) as exc:
            raise RuntimeError(
                f"Could not load spaCy model '{spacy_model}' or benepar model "
                f"'{benepar_model}'; run `bash scripts/setup_env.sh` on the login node."
            ) from exc
        self.batch_size = batch_size
        self.split_sentences = split_sentences

    def clean_text(self, text: str) -> str:
        # Normalize line endings
        lines = []

        for line in text.splitlines():
            line = " ".join(line.split())  # normalize whitespace inside line
            lines.append(line)

        text = "\n".join(lines)

        text = text.replace("\r\n", "\n")
        text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)
        # Remove extra spaces/tabs inside lines
        text = re.sub(r"[ \t]+", " ", text)

        # Collapse many blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def parse_only_sentences(self, text: str) -> list[Any]:
        if not self.split_sentences:
            docs = [self.nlp(text)]
        else:
            doc = self.nlp(text, disable=["benepar"])
            lines = [
                line.strip()
                for sent in doc.sents
                for line in sent.text.split("\n")
            ]
            # TODO: Verify identical sentence output before removing this second parsing pass.
            docs = self.nlp.pipe(lines, batch_size=self.batch_size)

        return [
            sent
            for parsed_doc in docs
            for sent in parsed_doc.sents
            if self.is_complete_sentence(sent)
        ]

    def is_complete_sentence(self, sent: Any) -> bool:
        labels = sent._.labels
        if not labels or labels[0] not in {"S", "SBAR", "SQ", "SINV"}:
            return False

        has_verb = any(tok.pos_ in {"VERB", "AUX"} for tok in sent)

        return has_verb

    def span_to_dict(self, span: Any) -> dict[str, Any]:
        children = list(span._.children)

        node = {
            "text": span.text,
            "labels": list(span._.labels),
            "start": span.start,
            "end": span.end,
            "children": [],
        }

        # If this is a terminal node (individual token)
        if not children and len(span) == 1:
            token = span[0]

            node["token"] = {
                "text": token.text,
                "benepar_pos": list(token._.labels),
                "spacy_pos": token.pos_,
                "spacy_tag": token.tag_,
                "lemma": token.lemma_
            }

        else:
            node["children"] = [self.span_to_dict(child) for child in children]

        return node

    def doc_to_dict(self, doc: Any) -> list[dict[str, Any]]:
        return [self.span_to_dict(sent) for sent in doc.sents]

    def sent_list_to_dict(self, sent_list: list[Any]) -> list[dict[str, Any]]:
        return [self.span_to_dict(sent) for sent in sent_list]
