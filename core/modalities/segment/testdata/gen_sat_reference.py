"""Writes the SaT references of tests/segment_test.go into a folder: sat_long_reference.json, wtpsplit's SaT newline
logits and probabilities of a text longer than one pass, and sat_short_reference.json, the probabilities of a short
three-sentence text that fits one pass.

Per whitespace-separated word it keeps the newline logit of the word's last token, averaged by wtpsplit's extract over
the overlapping windows it cuts the text into (SaT.split's stride 64, block size 512), and the probability SaT assigns
to the word's last character, which is where segment.BoundaryProbs reads it. The logits are what tell window layouts
apart: a stride of 510 instead of 64 moves some of them by up to 2 while the saturated probabilities barely move.

Usage (offline, with wtpsplit and the xlm-roberta-base tokenizer in the Hugging Face cache):

    HF_HUB_OFFLINE=1 python3 gen_sat_reference.py ../../../../.cache/grapher-models/sat-3l-sm .
"""

import json
import os
import re
import sys

from wtpsplit import SaT
from wtpsplit.extract import extract

SENTENCES = [
    "The old lighthouse stood at the edge of the cliff for more than a century.",
    "Sailors relied on its beam to find their way home through the storms.",
    "In 1923 the keeper, Mr. Thomas Hale, wrote that the lamp had never failed.",
    "His logbook, now kept in the town museum, lists every ship that passed.",
    "Some entries are short, others fill a whole page with weather and tides.",
    "Visitors often ask why the tower was painted red and white.",
    "The answer is simple: the colours made it visible against the grey sky.",
    "During the war the light was dimmed so enemy ships could not use it.",
    "After the war the village rebuilt the harbour and added a new pier.",
    "Fishing boats still leave before dawn and return in the afternoon.",
    "The catch is sold at the market square, which opens at seven o'clock.",
    "Tourists arrive by bus in the summer and fill the narrow streets.",
    "Many of them climb the 214 steps to the top of the lighthouse.",
    "From there one can see the islands, the bay and, on clear days, the mainland.",
    "A small cafe at the foot of the tower serves tea and fresh scones.",
    "Its owner, Mrs. Ellen Price, has run it for almost thirty years.",
    "She says the best time to visit is in late September.",
    "The crowds are gone by then, but the water is still warm enough to swim.",
    "In winter the wind can reach more than one hundred kilometres per hour.",
    "Waves crash against the rocks and spray reaches the windows of the cafe.",
    "The lighthouse was automated in 1987 and no keeper lives there anymore.",
    "Engineers from the coast guard visit twice a year to check the equipment.",
    "They replace the bulbs, clean the lens and test the backup generator.",
    "The lens itself was made in Paris and weighs nearly two tonnes.",
    "It floats in a bath of mercury so that it can turn with very little force.",
    "Today the mercury has been replaced by a modern bearing for safety reasons.",
    "The museum keeps a piece of the original mechanism on display.",
    "Children are allowed to turn a small crank to see how it once worked.",
    "School classes come from the whole region to learn about the coast.",
    "Teachers say the visit helps pupils understand navigation and history.",
    "A local historian is writing a book about the keepers and their families.",
    "She has collected letters, photographs and recordings of old interviews.",
    "One letter describes a night in 1951 when three ships ran aground nearby.",
    "The keeper and his son rowed out in a small boat to rescue the crews.",
    "All forty sailors survived, and the keeper received a medal from the king.",
    "The medal is now part of the museum collection as well.",
    "Next year the village will celebrate the two hundredth anniversary of the tower.",
    "Plans include a concert on the pier, a boat parade and fireworks.",
    "The mayor hopes the celebration will attract visitors from abroad.",
    "Everyone agrees that the lighthouse is the heart of the village.",
]


SHORT = "Punta Cana is a resort town in the Dominican Republic. It is known for its beaches. Many tourists visit every year."


def main(checkpoint, out_dir):
    sat = SaT(checkpoint)
    probs = sat.predict_proba(SHORT, stride=64, block_size=512)
    words = list(re.finditer(r"\S+", SHORT))
    with open(os.path.join(out_dir, "sat_short_reference.json"), "w") as f:
        json.dump(
            {
                "text": SHORT,
                "words": [m.group() for m in words],
                "probs": [float(probs[m.end() - 1]) for m in words],
            },
            f,
            indent=1,
        )

    text = " ".join(SENTENCES)
    probs = sat.predict_proba(text, stride=64, block_size=512)
    logits, offsets, _, tokens = extract(
        [text], sat.model, stride=64, max_block_size=512, batch_size=32, tokenizer=sat.tokenizer
    )
    token_end = {end: i for i, (_, end) in enumerate(offsets[0])}
    words = list(re.finditer(r"\S+", text))
    with open(os.path.join(out_dir, "sat_long_reference.json"), "w") as f:
        json.dump(
            {
                "text": text,
                "tokens": len(tokens["input_ids"][0]),
                "words": [m.group() for m in words],
                "logits": [float(logits[0][token_end[m.end()], 0]) for m in words],
                "probs": [float(probs[m.end() - 1]) for m in words],
            },
            f,
            indent=1,
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
