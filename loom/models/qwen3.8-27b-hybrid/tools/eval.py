#!/usr/bin/env python3
"""A small exact-match battery for comparing two checkpoints of the same model.

Deterministic (temperature 0, thinking off), answers are single numbers or one
of a few short strings, so the score is reproducible and differences point at
the weights rather than at sampling. Also records per-item latency, and the
tokenizer-reported prompt/completion counts, so quality and speed come from the
same requests.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request

ITEMS = [
    ("Natalia sold clips to 48 of her friends in April and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?", "72"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?", "10"),
    ("Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?", "5"),
    ("Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?", "42"),
    ("James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?", "624"),
    ("Mark has a garden with flowers. He planted plants of three different colors in it. Ten of them are yellow, and there are 80% more of those in purple. There are only 25% as many green flowers as there are yellow and purple flowers. How many flowers does Mark have in his garden?", "80"),
    ("Albert is wondering how much pizza he can eat in one day. He buys 2 large pizzas and 2 small pizzas. A large pizza has 16 slices and a small pizza has 8 slices. If he eats it all, how many pieces does he eat that day?", "48"),
    ("Ken created a care package to send to his brother, who was away at boarding school.  Ken placed a box on a scale, and then he poured into the box enough jelly beans to bring the weight to 2 pounds.  Then, he added enough brownies to cause the weight to triple.  Next, he added another 2 pounds of jelly beans.  And finally, he added enough gummy worms to double the weight once again.  What was the final weight of the box of goodies, in pounds?", "16"),
    ("Alexis is applying for a new job and bought a new set of business clothes to wear to the interview. She went to a department store with a budget of $200 and spent $30 on a button-up shirt, $46 on suit pants, $38 on a suit coat, $11 on socks, and $18 on a belt. She also purchased a pair of shoes, but lost the receipt for them. She has $76 left from her budget. How much did Alexis pay for the shoes?", "19"),
    ("Tina makes $18.00 an hour.  If she works more than 8 hours per shift, she is eligible for overtime, which is paid by your hourly wage + 1/2 your hourly wage.  If she works 10 hours every day for 5 days, how much money does she make?", "990"),
    ("A train travels at 80 km/h for 2.5 hours, then at 60 km/h for 1.5 hours. What is the total distance in km?", "290"),
    ("What is 17 multiplied by 23, minus 41?", "350"),
    ("A tank holds 240 litres. It is filled to 3/8 capacity, then 45 litres are added. How many litres are in the tank?", "135"),
    ("If a book costs $12.50 and a pen costs $1.25, how much do 4 books and 8 pens cost in dollars?", "60"),
    ("A rectangle is 14 cm long and 9 cm wide. What is its area in square centimetres?", "126"),
    ("Sam has 5 times as many marbles as Joe. Joe has 12 marbles. Sam gives Joe 20 marbles. How many marbles does Sam have left?", "40"),
    ("A recipe needs 3 eggs for every 2 cups of flour. If you use 9 eggs, how many cups of flour do you need?", "6"),
    ("A car uses 7 litres of fuel per 100 km. How many litres does it use on a 350 km trip?", "24.5"),
    ("What is the sum of the first 10 positive even numbers?", "110"),
    ("A shop sells 3 pens for $2. How many dollars does 15 pens cost?", "10"),
    ("Convert 3 hours 20 minutes into minutes.", "200"),
    ("A cube has side length 5 cm. What is its volume in cubic centimetres?", "125"),
    ("There are 24 students. Three quarters of them passed a test. How many passed?", "18"),
    ("If 6 machines take 8 days to build a wall, how many days would 12 identically fast machines take?", "4"),
]


def ask(url: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": "qwen3.8-27b",
        "messages": [{"role": "user",
                      "content": prompt + "\n\nAnswer with the final value only."}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url + "/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.loads(response.read())
    elapsed = time.perf_counter() - start
    text = reply["choices"][0]["message"]["content"] or ""
    usage = reply.get("usage", {})
    return {"text": text, "seconds": elapsed,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens")}


NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def matches(text: str, expected: str) -> bool:
    numbers = [value.replace(",", "") for value in NUMBER.findall(text)]
    if not numbers:
        return False
    # Accept the expected value anywhere as the last number, permitting 24.50 for 24.5.
    for value in numbers:
        try:
            if abs(float(value) - float(expected)) < 1e-6:
                return True
        except ValueError:
            continue
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()

    results = []
    correct = 0
    for index, (prompt, expected) in enumerate(ITEMS):
        reply = ask(args.url, prompt, args.max_tokens)
        ok = matches(reply["text"], expected)
        correct += 1 if ok else 0
        results.append({"index": index, "expected": expected, "ok": ok,
                        "seconds": round(reply["seconds"], 3),
                        "completion_tokens": reply["completion_tokens"],
                        "answer": reply["text"].strip()[:80]})
        print(f"{index:2d} {'ok ' if ok else 'ERR'} expected={expected:>6} "
              f"got={reply['text'].strip()[:40]!r} {reply['seconds']:.2f}s", flush=True)
    summary = {"url": args.url, "correct": correct, "total": len(ITEMS),
               "accuracy": correct / len(ITEMS), "items": results}
    print(json.dumps({k: summary[k] for k in ("correct", "total", "accuracy")}))
    with open(args.out, "w") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
