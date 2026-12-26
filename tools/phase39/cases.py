#!/usr/bin/env python3
"""Produce a parameterized development matrix. Each round covers all 10 domains."""
import argparse

DOMAINS = [
    ("bakery", "loaves", "Bake", "Sell"),
    ("garden", "seeds", "Buy", "Plant"),
    ("library", "books", "Return", "Lend"),
    ("bus", "passengers", "Board", "Exit"),
    ("robot", "power", "Charge", "Move"),
    ("hike", "altitude", "Climb", "Descend"),
    ("arcade", "tickets", "Win", "Spend"),
    ("warehouse", "units", "Receive", "Ship"),
    ("pond", "litres", "Pour", "Drain"),
    ("hotel", "rooms", "Checkout", "Book"),
]


def cases(rounds):
    yield "# Related arithmetic tasks. Independent steps are held out from generation."
    for r in range(rounds):
        for i, (domain, name, inc, dec) in enumerate(DOMAINS):
            initial = 100 + r * 10 + i
            a, b = 2 + (r + i) % 8, 1 + (r * 3 + i) % 7
            if a == b:
                b += 2
            changes = {inc: a, dec: -b}
            variants = [
                f"Button {inc} adds {a}. Button {dec} subtracts {b}.",
                f"{dec} should remove {b} and {inc} should add {a}. Use two buttons.",
                f"Give me a pair of controls labelled {inc} (+{a}) and {dec} (-{b}).",
                f"Each tap of {inc} gains {a}. Each tap of {dec} costs {b}.",
            ]
            yield f"\nrequest {domain}-{r:02} {domain} new"
            yield f"say original: Build a {domain} app. Display {name} starting at {initial}. {variants[(r+i)%4]}"
            yield f"expect text {initial}"
            value = initial
            for action in ([inc, inc, dec, inc] if r % 2 == 0 else [dec, inc, dec, dec]):
                value += changes[action]
                yield f"tap {action}"
                yield f"expect text {value}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=range(1, 21), default=20)
    print(*cases(parser.parse_args().rounds), sep="\n")
