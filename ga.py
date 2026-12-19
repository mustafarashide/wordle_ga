"""
genetic algorithm that guesses the hidden wordle word. the oracle only gives
back one number per guess (green = 3, yellow = 1, gray = 0), so selection is
the only step that sees fitness, and crossover and mutation only see words.
nothing is remembered between generations except the population itself.
"""
import argparse
import random

from check import Oracle, load_word_bank, WORD_LENGTH, MAX_SCORE

ALPHABET = "abcdefghijklmnopqrstuvwxyz"


"""we are not using this anymore based on feedback"""
# POINTS = {GREEN: 3, YELLOW: 1, GRAY: 0}
# MAX_FITNESS = 3 * WORD_LENGTH
# SWAP = 0.3            # chance of a swap inside a mutation
# YELLOW_WEIGHT = 3     # a yellow position is this many times more likely to be swapped
# REPLACE_WRONG = 0.8   # chance to replace a letter known to be wrong
# REPLACE_YELLOW = 0.1  # chance to replace a yellow letter


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Wordle genetic algorithm")
    parser.add_argument("--population-size", type=int, default=50)
    parser.add_argument("--selection-method", choices=["roulette", "rank"], default="roulette")
    parser.add_argument("--rank-ties", choices=["diversity", "random"], default="diversity",
                        help="how rank selection breaks ties in fitness")
    parser.add_argument("--crossover-method", choices=["single-point", "uniform"], default="uniform")
    parser.add_argument("--crossover-probability", type=float, default=0.9)
    parser.add_argument("--mutation-probability", type=float, default=0.1,
                        help="chance that each letter of a child is replaced by a random letter")
    parser.add_argument("--random-seed", type=int, default=42, help="also picks the target")
    parser.add_argument("--max-generations", type=int, default=500)
    return parser.parse_args(argv)


# new random word method
def random_word(rng):
    word = ""
    for i in range(WORD_LENGTH):
        word += rng.choice(ALPHABET)
    return word



# changed this based on what prof. said
def evaluate(word, oracle):
    # one oracle query per individual; the score is all the GA ever learns
    return {"word": word, "fitness": oracle.score(word)}


def pick(items, weights, rng):
    # weighted random choice: probability = weight / total
    total = 0
    for w in weights:
        total += w
    spin = rng.uniform(0, total)
    running = 0
    for i in range(len(items)):
        running += weights[i]
        if spin <= running:
            return items[i]
    return items[len(items) - 1]


# prof. said we can use letter diversity as a tied breaker
def diversity(word):
    # number of different letters; a word with more distinct letters tests more of them
    return len(set(word))


def selection_weights(population, method, rng, ties="diversity"):
    if method == "roulette":
        # fitness + 1 so a zero score still has a small chance
        weights = []
        for person in population:
            weights.append(person["fitness"] + 1)
        return weights

    # rank: worst = 1, best = n, every individual gets its own rank.
    # ties in fitness go to the word with more distinct letters (ties="diversity"),
    # and any tie left after that is broken at random
    order = list(range(len(population)))
    rng.shuffle(order)
    if ties == "diversity":
        order.sort(key=lambda i: (population[i]["fitness"], diversity(population[i]["word"])))
    else:
        order.sort(key=lambda i: population[i]["fitness"])
    weights = [0] * len(population)
    for position in range(len(order)):
        weights[order[position]] = position + 1
    return weights


def crossover(a, b, method, rng):
    # works on the letters alone; the parents' scores are not used here
    if method == "single-point":
        cut = rng.randint(1, WORD_LENGTH - 1)
        return a[:cut] + b[cut:]
    child = ""
    for i in range(WORD_LENGTH):
        child += rng.choice([a, b])[i]
    return child


def mutate(word, probability, rng):
    # each letter is independently replaced by a random letter
    letters = list(word)
    for i in range(WORD_LENGTH):
        if rng.random() < probability:
            letters[i] = rng.choice(ALPHABET)
    return "".join(letters)


def report(generation, population, history, verbose):
    best = max(population, key=lambda person: person["fitness"])
    total = 0
    for person in population:
        total += person["fitness"]
    history.append({"best": best["fitness"], "avg": total / len(population)})
    if verbose:
        print(f"gen {generation:3d}  best {best['word']} fitness {best['fitness']:2d}  "
              f"avg {total / len(population):.2f}")
    return best


def run(args, word_bank, verbose=True):
    # one full GA run; returns the result and best/avg fitness per generation
    rng = random.Random(args.random_seed)
    oracle = Oracle(word_bank, seed=args.random_seed)
    history = []

    population = []
    for k in range(args.population_size):
        population.append(evaluate(random_word(rng), oracle))

    generation = 0
    best = report(generation, population, history, verbose)
    while best["fitness"] < MAX_SCORE and generation < args.max_generations:
        generation += 1
        weights = selection_weights(population, args.selection_method, rng, args.rank_ties)
        children = []
        for k in range(args.population_size):
            a = pick(population, weights, rng)["word"]
            b = pick(population, weights, rng)["word"]
            if rng.random() < args.crossover_probability:
                child = crossover(a, b, args.crossover_method, rng)
            else:
                child = a
            child = mutate(child, args.mutation_probability, rng)
            children.append(evaluate(child, oracle))
        population = children
        best = report(generation, population, history, verbose)

    result = {"target": oracle.reveal(), "found": best["fitness"] == MAX_SCORE,
              "generations": generation, "guesses": oracle.queries}
    return result, history


def main():
    args = parse_args()
    result, history = run(args, load_word_bank())
    status = "found" if result["found"] else "NOT found"
    print(f"target {result['target']}  {status}  generations {result['generations']}  "
          f"guesses {result['guesses']}")


if __name__ == "__main__":
    main()