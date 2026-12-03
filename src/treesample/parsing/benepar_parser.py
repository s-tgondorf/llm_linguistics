"""Wrap spaCy + benepar; return bracketed parse strings per sentence."""

from pydoc import text

from spacy.ml import Doc

from .parse_tree import ParseTree
import re


class BeneparParser:
    def __init__(self, model_name: str = "benepar_en3"):
        import benepar
        import spacy

        self.nlp = spacy.load("en_core_web_sm")

        self.nlp.add_pipe("benepar", config={"model": model_name})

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

    def parse_only_sentences(self, text: str) -> Doc:
        
        doc = self.nlp(text, disable=["benepar"])
        parsed_sents = []
        for sent in doc.sents:
            for splited in sent.text.split("\n"):
                parsed = self.nlp(splited.strip())
                parsed_sents += list(parsed.sents)
        return [
            sent
            for sent in parsed_sents
            if self.is_complete_sentence(sent)
        ]

    def is_complete_sentence(self, sent):
        if sent._.labels[0] not in {"S", "SBAR", "SQ", "SINV"}:
            return False

        has_verb = any(tok.pos_ in {"VERB", "AUX"} for tok in sent)

        return has_verb

    def span_to_dict(self, span):
        children = list(span._.children)

        node = {
            "text": span.text,
            "labels": list(span._.labels),
            "start": span.start,
            "end": span.end,
            "children": []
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
            node["children"] = [
                self.span_to_dict(child)
                for child in children
            ]

        return node

    def doc_to_dict(self, doc):
        return [self.span_to_dict(sent) for sent in doc.sents]
    def sent_list_to_dict(self, sent_list):
        return [self.span_to_dict(sent) for sent in sent_list]
