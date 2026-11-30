# genetic algorithm that guesses the hidden wordle word using only the
# oracle's green/yellow/gray feedback
import argparse
import random

from check import Oracle, load_word_bank, WORD_LENGTH, GREEN, YELLOW, GRAY

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
POINTS = {GREEN: 3, YELLOW: 1, GRAY: 0}
MAX_FITNESS = 3 * WORD_LENGTH
SWAP = 0.3            # chance of a swap inside a mutation
YELLOW_WEIGHT = 3     # a yellow position is this many times more likely to be swapped
REPLACE_WRONG = 0.8   # chance to replace a letter known to be wrong
REPLACE_YELLOW = 0.1  # chance to replace a yellow letter


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Wordle genetic algorithm")
    parser.add_argument("--population-size", type=int, default=200)
    parser.add_argument("--selection-method", choices=["roulette", "rank"], default="roulette")
    parser.add_argument("--crossover-probability", type=float, default=1.0)
    parser.add_argument("--mutation-probability", type=float, default=1.0,
                        help="chance a child is mutated at all (0 = no mutation)")
    parser.add_argument("--random-seed", type=int, default=42, help="also picks the target")
    parser.add_argument("--max-generations", type=int, default=500)
    return parser.parse_args(argv)


def evaluate(word, oracle):
    # one oracle query per individual
    feedback = oracle.guess(word)
    score = 0
    for tile in feedback:
        score += POINTS[tile]
    return {"word": word, "feedback": feedback, "fitness": score}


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


def selection_weights(population, method):
    if method == "roulette":
        # fitness + 1 so a zero score still has a small chance
        weights = []
        for person in population:
            weights.append(person["fitness"] + 1)
        return weights

    # rank: worst = 1, ties share a rank, then skip (standard competition ranking)
    order = list(range(len(population)))
    order.sort(key=lambda i: population[i]["fitness"])
    weights = [0] * len(population)
    for position in range(len(order)):
        if position == 0 or population[order[position]]["fitness"] != population[order[position - 1]]["fitness"]:
            rank = position + 1
        weights[order[position]] = rank
    return weights


def known_letters(parent):
    # counts of green/yellow letters, and grays that rule a letter out entirely
    counts = {}
    for i in range(WORD_LENGTH):
        if parent["feedback"][i] != GRAY:
            counts[parent["word"][i]] = counts.get(parent["word"][i], 0) + 1
    grays = []
    for i in range(WORD_LENGTH):
        letter = parent["word"][i]
        if parent["feedback"][i] == GRAY and letter not in counts:
            grays.append(letter)
    return counts, grays


def crossover(a, b, rng):
    # labels use the tile letters: G = green, Y = yellow, X = known wrong
    child = [None] * WORD_LENGTH
    labels = [None] * WORD_LENGTH

    # step 1: greens from either parent keep their position
    for i in range(WORD_LENGTH):
        for parent in [a, b]:
            if parent["feedback"][i] == GREEN:
                child[i] = parent["word"][i]
                labels[i] = GREEN

    # step 2: yellows = larger parent count (not the sum) minus greens placed
    counts_a = known_letters(a)[0]
    counts_b = known_letters(b)[0]
    yellows = []
    for letter in ALPHABET:
        needed = max(counts_a.get(letter, 0), counts_b.get(letter, 0)) - child.count(letter)
        for k in range(needed):
            yellows.append(letter)
    if len(yellows) > child.count(None):
        rng.shuffle(yellows)
        yellows = yellows[:child.count(None)]

    # step 3: place yellows where neither parent had them yellow
    for letter in yellows:
        open_spots = []
        allowed = []
        for i in range(WORD_LENGTH):
            if child[i] is None:
                open_spots.append(i)
                tried = False
                for parent in [a, b]:
                    if parent["feedback"][i] == YELLOW and parent["word"][i] == letter:
                        tried = True
                if not tried:
                    allowed.append(i)
        if len(allowed) == 0:
            allowed = open_spots
        spot = rng.choice(allowed)
        child[spot] = letter
        labels[spot] = YELLOW

    # step 4: fill the rest with a parent's letter (known to be wrong there)
    for i in range(WORD_LENGTH):
        if child[i] is None:
            child[i] = rng.choice([a, b])["word"][i]
            labels[i] = GRAY

    return child, labels


def mutate(child, labels, grays, rng):
    letters = []
    for letter in ALPHABET:
        if letter not in grays:
            letters.append(letter)

    # replace: high chance for known-wrong letters, low chance for yellows
    for i in range(WORD_LENGTH):
        if labels[i] == GRAY and rng.random() < REPLACE_WRONG:
            child[i] = rng.choice(letters)
        elif labels[i] == YELLOW and rng.random() < REPLACE_YELLOW:
            child[i] = rng.choice(letters)
            labels[i] = GRAY

    # swap: two non-green positions, the first one biased toward yellows
    if rng.random() < SWAP:
        spots = []
        weights = []
        for i in range(WORD_LENGTH):
            if labels[i] != GREEN:
                spots.append(i)
                if labels[i] == YELLOW:
                    weights.append(YELLOW_WEIGHT)
                else:
                    weights.append(1)
        if len(spots) >= 2:
            first = pick(spots, weights, rng)
            spots.remove(first)
            second = rng.choice(spots)
            temp = child[first]
            child[first] = child[second]
            child[second] = temp

    return "".join(child)


def report(generation, population, history, verbose):
    best = max(population, key=lambda person: person["fitness"])
    total = 0
    for person in population:
        total += person["fitness"]
    history.append({"best": best["fitness"], "avg": total / len(population)})
    if verbose:
        print(f"gen {generation:3d}  best {best['word']} {''.join(best['feedback'])} "
              f"fitness {best['fitness']:2d}  avg {total / len(population):.2f}")
    return best


def run(args, word_bank, verbose=True):
    # one full GA run; returns the result and best/avg fitness per generation
    rng = random.Random(args.random_seed)
    oracle = Oracle(word_bank, seed=args.random_seed)
    history = []

    population = []
    for k in range(args.population_size):
        word = ""
        for i in range(WORD_LENGTH):
            word += rng.choice(ALPHABET)
        population.append(evaluate(word, oracle))

    generation = 0
    best = report(generation, population, history, verbose)
    while best["fitness"] < MAX_FITNESS and generation < args.max_generations:
        generation += 1
        weights = selection_weights(population, args.selection_method)
        children = []
        for k in range(args.population_size):
            a = pick(population, weights, rng)
            b = pick(population, weights, rng)
            if rng.random() < args.crossover_probability:
                child, labels = crossover(a, b, rng)
            else:
                # no crossover: copy parent a, its tiles become the labels
                child = list(a["word"])
                labels = list(a["feedback"])
            if rng.random() < args.mutation_probability:
                grays = known_letters(a)[1] + known_letters(b)[1]
                word = mutate(child, labels, grays, rng)
            else:
                word = "".join(child)
            children.append(evaluate(word, oracle))
        population = children
        best = report(generation, population, history, verbose)

    result = {"target": oracle.reveal(), "found": best["fitness"] == MAX_FITNESS,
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
