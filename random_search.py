
"""
part 4.2: random search with the same word generator and the same oracle as
the GA. it draws random words and keeps the best one seen


run: python3 random_search.py --budget 25050 --random-seed 1
"""
import argparse
import random

from check import Oracle, load_word_bank, MAX_SCORE
from ga import random_word


def run(budget, seed, word_bank, block_size=50):
    """ budget = number of oracle queries. history has one entry per block of
    block_size queries (the GA's population size) so both can share a plot:
    "best" is the best seen so far, "avg" is the mean score of that block"""
    rng = random.Random(seed)
    oracle = Oracle(word_bank, seed=seed)
    best = -1
    history = []
    block_total = 0
    block_count = 0
    while oracle.queries < budget and best < MAX_SCORE:
        fitness = oracle.score(random_word(rng))
        if fitness > best:
            best = fitness
        block_total += fitness
        block_count += 1
        if block_count == block_size:
            history.append({"best": best, "avg": block_total / block_count})
            block_total = 0
            block_count = 0
    if block_count > 0:
        history.append({"best": best, "avg": block_total / block_count})

    result = {"target": oracle.reveal(), "found": best == MAX_SCORE,
              "guesses": oracle.queries, "best": best}
    return result, history


def main():
    parser = argparse.ArgumentParser(description="Wordle random search")
    parser.add_argument("--budget", type=int, default=25050)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()
    result, history = run(args.budget, args.random_seed, load_word_bank())
    status = "found" if result["found"] else "NOT found"
    print(f"target {result['target']}  {status}  guesses {result['guesses']}  "
          f"best fitness {result['best']}")


if __name__ == "__main__":
    main()
