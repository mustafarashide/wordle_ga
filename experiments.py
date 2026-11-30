# runs the part 4.1 parameter study: each configuration over 10 seeds,
# prints a results table and saves a fitness-over-generations plot
#   usage: python3 experiments.py selection   (or population, mutation, crossover)
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ga
from check import load_word_bank

SEEDS = range(1, 11)

# baseline = ga.py defaults; each experiment changes one parameter
EXPERIMENTS = {
    "baseline": ("baseline", [[]]),
    "population": ("population size", [["--population-size", "3"], ["--population-size", "5"],
                                       ["--population-size", "10"], ["--population-size", "50"],
                                       ["--population-size", "200"]]),
    "selection": ("selection method", [["--selection-method", "roulette"], ["--selection-method", "rank"]]),
    "mutation": ("mutation probability", [["--mutation-probability", "0"], ["--mutation-probability", "0.5"],
                                          ["--mutation-probability", "1.0"]]),
    "crossover": ("crossover probability", [["--crossover-probability", "0"], ["--crossover-probability", "0.5"],
                                            ["--crossover-probability", "1.0"]]),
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


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in EXPERIMENTS:
        print("usage: python3 experiments.py " + "|".join(EXPERIMENTS.keys()))
        sys.exit(1)
    name = sys.argv[1]
    title, configs = EXPERIMENTS[name]
    word_bank = load_word_bank()

    print(f"## {title} ({len(SEEDS)} seeds each)\n")
    print("| setting | found | generations (mean ± sd) | guesses (mean ± sd) | final best fitness (mean ± sd) |")
    print("|---|---|---|---|---|")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for flags in configs:
        results = []
        histories = []
        for seed in SEEDS:
            args = ga.parse_args(flags + ["--random-seed", str(seed)])
            result, history = ga.run(args, word_bank, verbose=False)
            results.append(result)
            histories.append(history)

        found = 0
        gens = []
        guesses = []
        finals = []
        for i in range(len(results)):
            if results[i]["found"]:
                found += 1
            gens.append(results[i]["generations"])
            guesses.append(results[i]["guesses"])
            finals.append(histories[i][len(histories[i]) - 1]["best"])
        if len(flags) == 0:
            label = "baseline"
        else:
            label = flags[1]
        print(f"| {label} | {found}/{len(SEEDS)} | {mean(gens):.1f} ± {std(gens):.1f} | "
              f"{mean(guesses):.0f} ± {std(guesses):.0f} | {mean(finals):.1f} ± {std(finals):.1f} |")

        for axis, key in [(axes[0], "avg"), (axes[1], "best")]:
            means, stds = per_generation(histories, key)
            low = []
            high = []
            for g in range(len(means)):
                low.append(means[g] - stds[g])
                high.append(means[g] + stds[g])
            x = list(range(len(means)))
            axis.plot(x, means, marker="o", markersize=3, label=label)
            axis.fill_between(x, low, high, alpha=0.2)
            axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    axes[0].set_title("average fitness of population")
    axes[1].set_title("best fitness in population")
    for axis in axes:
        axis.set_xlabel("generation")
        axis.set_ylabel("fitness (max 15)")
        axis.set_ylim(0, 15.5)
        axis.legend(title=title)
    figure.suptitle(f"{title}: mean ± 1 sd over {len(SEEDS)} seeds")
    figure.tight_layout()
    figure.savefig(f"{name}.png", dpi=120)
    print(f"\nplot saved to {name}.png")


if __name__ == "__main__":
    main()
