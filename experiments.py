# runs the part 4 experiments: each configuration over 10 seeds, prints a
# results table and saves a fitness-over-generations plot
#   usage: python3 experiments.py baseline|population|selection|mutation|crossover|crossover-method|random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import ga
import random_search
from check import load_word_bank, MAX_SCORE

SEEDS = range(1, 11)

# baseline = ga.py defaults; each experiment changes one parameter.
# "random" compares the baseline GA with random search (part 4.2)
EXPERIMENTS = {
    "baseline": ("baseline", [[]]),
    "population": ("population size", [["--population-size", "10"], ["--population-size", "20"],
                                       ["--population-size", "50"], ["--population-size", "100"],
                                       ["--population-size", "200"]]),
    "selection": ("selection method", [["--selection-method", "roulette"], ["--selection-method", "rank"]]),
    "mutation": ("mutation probability", [["--mutation-probability", "0"], ["--mutation-probability", "0.05"],
                                          ["--mutation-probability", "0.1"], ["--mutation-probability", "0.3"],
                                          ["--mutation-probability", "1.0"]]),
    "crossover": ("crossover probability", [["--crossover-probability", "0"], ["--crossover-probability", "0.5"],
                                            ["--crossover-probability", "0.9"], ["--crossover-probability", "1.0"]]),
    "crossover-method": ("crossover method", [["--crossover-method", "single-point"],
                                              ["--crossover-method", "uniform"]]),
    "random": ("GA vs random search", [[], "random"]),
}


def mean(values):
    total = 0
    for v in values:
        total += v
    return total / len(values)


def std(values):
    # sample standard deviation
    if len(values) < 2:
        return 0.0
    m = mean(values)
    total = 0
    for v in values:
        total += (v - m) ** 2
    return (total / (len(values) - 1)) ** 0.5


def per_generation(histories, key):
    # runs stop at different generations, so a finished run keeps its last value
    longest = 0
    for history in histories:
        if len(history) > longest:
            longest = len(history)
    means = []
    stds = []
    for g in range(longest):
        values = []
        for history in histories:
            if g < len(history):
                values.append(history[g][key])
            else:
                values.append(history[len(history) - 1][key])
        means.append(mean(values))
        stds.append(std(values))
    return means, stds


def run_ga(flags, word_bank):
    rows = []
    histories = []
    for seed in SEEDS:
        args = ga.parse_args(flags + ["--random-seed", str(seed)])
        result, history = ga.run(args, word_bank, verbose=False)
        rows.append({"found": result["found"], "generations": result["generations"],
                     "guesses": result["guesses"], "best": history[len(history) - 1]["best"]})
        histories.append(history)
    label = "baseline" if len(flags) == 0 else flags[1]
    return label, rows, histories


def run_random(word_bank):
    # same budget as the baseline GA can spend: population * (max generations + 1)
    defaults = ga.parse_args([])
    budget = defaults.population_size * (defaults.max_generations + 1)
    rows = []
    histories = []
    for seed in SEEDS:
        result, history = random_search.run(budget, seed, word_bank, block_size=defaults.population_size)
        rows.append({"found": result["found"], "generations": len(history) - 1,
                     "guesses": result["guesses"], "best": result["best"]})
        histories.append(history)
    return "random search", rows, histories


def print_row(label, rows):
    found = 0
    gens = []
    guesses = []
    finals = []
    for row in rows:
        if row["found"]:
            found += 1
        gens.append(row["generations"])
        guesses.append(row["guesses"])
        finals.append(row["best"])
    print(f"| {label} | {found}/{len(rows)} | {mean(gens):.1f} ± {std(gens):.1f} | "
          f"{mean(guesses):.0f} ± {std(guesses):.0f} | {mean(finals):.1f} ± {std(finals):.1f} |")


def plot(axes, label, histories):
    for axis, key in [(axes[0], "avg"), (axes[1], "best")]:
        means, stds = per_generation(histories, key)
        low = []
        high = []
        for g in range(len(means)):
            low.append(means[g] - stds[g])
            high.append(means[g] + stds[g])
        x = list(range(len(means)))
        axis.plot(x, means, label=label)
        axis.fill_between(x, low, high, alpha=0.2)
        axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in EXPERIMENTS:
        print("usage: python3 experiments.py " + "|".join(EXPERIMENTS.keys()))
        sys.exit(1)
    name = sys.argv[1]
    title, configs = EXPERIMENTS[name]
    word_bank = load_word_bank()

    print(f"## {title} ({len(SEEDS)} seeds each)\n")
    print("| setting | found | generations (mean ± sd) | guesses (mean ± sd) | final best fitness (mean ± sd) |")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for config in configs:
        if config == "random":
            label, rows, histories = run_random(word_bank)
        else:
            label, rows, histories = run_ga(config, word_bank)
        print_row(label, rows)
        plot(axes, label, histories)

    axes[0].set_title("average fitness of population")
    axes[1].set_title("best fitness in population")
    for axis in axes:
        axis.set_xlabel("generation")
        axis.set_ylabel(f"fitness (max {MAX_SCORE})")
        axis.set_ylim(0, MAX_SCORE + 0.5)
        axis.legend(title=title)
    figure.suptitle(f"{title}: mean ± 1 sd over {len(SEEDS)} seeds")
    figure.tight_layout()
    figure.savefig(f"{name}.png", dpi=120)
    print(f"\nplot saved to {name}.png")


if __name__ == "__main__":
    main()
