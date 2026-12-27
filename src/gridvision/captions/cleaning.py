"""Deterministic global span masking, independent of sample class or source."""

import re
import unicodedata

import yaml

from gridvision.data.common import identity


class Cleaner:
    def __init__(self, rules):
        self.rules = rules
        self.digest = identity(rules)
        self.aliases = {
            name.casefold(): kind
            for kind in ("teams", "drivers", "sponsors")
            for name in rules[kind]
        }
        names = sorted(self.aliases, key=lambda x: (-len(x), x))
        self.pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(n) for n in names) + r")(?!\w)", re.IGNORECASE
        )
        self.chassis_patterns = [re.compile(p, re.IGNORECASE) for p in rules.get("patterns", [])]

    @classmethod
    def load(cls, path):
        return cls(yaml.safe_load(path.read_text(encoding="utf-8")))

    def clean(self, raw):
        text = unicodedata.normalize("NFKC", raw)
        text = re.sub(r"</?(?:pad|s)>", "", text)
        matches = [
            {
                "start": m.start(),
                "end": m.end(),
                "span": m.group(),
                "category": self.aliases[m.group().casefold()],
            }
            for m in self.pattern.finditer(text)
        ]
        cleaned = self.pattern.sub(self.rules["replacement"], text)
        for pattern in self.chassis_patterns:
            matches.extend(
                {
                    "start": m.start(),
                    "end": m.end(),
                    "span": m.group(),
                    "category": "chassis_identifier",
                }
                for m in pattern.finditer(cleaned)
            )
            cleaned = pattern.sub(self.rules["replacement"], cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        edits = []
        if self.rules.get("visual_focus"):
            cleaned, edits = self.visual_focus(cleaned)
        words = re.findall(r"[a-zA-Z]+", cleaned.replace(self.rules["replacement"], ""))
        flags = []
        if len(words) < 3:
            flags.append("unusable_text")
        letters = [c for c in cleaned if c.isalpha()]
        if letters and sum(c.isascii() for c in letters) / len(letters) < 0.8:
            flags.append("possible_non_english")
        result = {
            "raw_caption": raw,
            "cleaned_caption": cleaned,
            "mask_matches": matches,
            "cleaning_id": identity([raw, self.digest]),
            "rules_digest": self.digest,
            "quality_flags": flags,
        }
        if self.rules.get("visual_focus"):
            result["cleaning_edits"] = edits
        return result

    def visual_focus(self, text):
        """Delete declared text patterns, without inventing image-grounded replacements."""
        policy = self.rules["visual_focus"]
        kept, edits = [], []
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            matched = next(
                (p for p in policy["drop_sentences"] if re.search(p, sentence, re.I)), None
            )
            if matched:
                edits.append({"action": "drop_sentence", "text": sentence, "rule": matched})
                continue
            original = sentence
            for pattern in policy["delete_spans"]:
                sentence = re.sub(pattern, "", sentence, flags=re.I)
            sentence = sentence.replace(self.rules["replacement"], "")
            sentence = re.sub(r'"\s*"', "", sentence)
            sentence = re.sub(r"\s+", " ", sentence).strip()
            sentence = re.sub(r"\s+([,.;:!?])", r"\1", sentence)
            sentence = re.sub(r"(?:,\s*)?(?:and|with)\s*[.!?]$", ".", sentence)
            sentence = re.sub(r"[,;]\s*[.!?]$", ".", sentence)
            rejected = next(
                (p for p in policy.get("reject_residual", []) if re.search(p, sentence, re.I)),
                None,
            )
            if rejected:
                edits.append({"action": "drop_residual", "text": original, "rule": rejected})
                continue
            if sentence != original:
                edits.append({"action": "delete_spans", "text": original, "result": sentence})
            if len(re.findall(r"[A-Za-z]+", sentence)) >= 3:
                sentence = sentence.rstrip(" ,;:")
                if sentence[-1] not in ".!?":
                    sentence += "."
                kept.append(sentence)
        return " ".join(kept), edits
