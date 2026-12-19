# runs the part 4 experiments: each configuration over 10 seeds. for each
# experiment it prints a results table, saves a fitness-over-generations plot
# (figures/<name>.png) and writes two csv files:
#   results/<name>_seeds.csv        one row per configuration and seed
#   results/<name>_generations.csv  best and average fitness for every generation of every run
#   usage: python3 experiments.py <name>   (or "all" to run every experiment,
#   which also writes results/all_seeds.csv with the per-seed rows of every experiment)
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import ga
import random_search
from check import load_word_bank, MAX_SCORE

SEEDS = range(1, 11)

# output folders sit next to this file, whichever folder you run it from
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
FIGURES_DIR = os.path.join(HERE, "figures")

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
    # checks used in the discussion of selection and mutation
    "rank-ties": ("rank tie-break", [["--selection-method", "rank", "--rank-ties", "diversity"],
                                     ["--selection-method", "rank", "--rank-ties", "random"]]),
    "no-mutation": ("population size, no mutation", [["--mutation-probability", "0", "--population-size", "50"],
                                                     ["--mutation-probability", "0", "--population-size", "200"]]),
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
        rows.append({"seed": seed, "target": result["target"], "found": result["found"],
                     "generations": result["generations"], "guesses": result["guesses"],
                     "best": history[len(history) - 1]["best"], "gen0": history[0]["best"]})
        histories.append(history)
    label = "baseline" if len(flags) == 0 else flags[len(flags) - 1]
    return label, rows, histories


def run_random(word_bank):
    # same budget as the baseline GA can spend: population * (max generations + 1)
    defaults = ga.parse_args([])
    budget = defaults.population_size * (defaults.max_generations + 1)
    rows = []
    histories = []
    for seed in SEEDS:
        result, history = random_search.run(budget, seed, word_bank, block_size=defaults.population_size)
        rows.append({"seed": seed, "target": result["target"], "found": result["found"],
                     "generations": len(history) - 1, "guesses": result["guesses"],
                     "best": result["best"], "gen0": history[0]["best"]})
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


def write_csvs(name, results):
    # results = list of (label, rows, histories), one entry per configuration
    with open(os.path.join(RESULTS_DIR, f"{name}_seeds.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "setting", "seed", "target", "found", "generations",
                         "guesses", "gen0_best_fitness", "final_best_fitness"])
        for label, rows, histories in results:
            for row in rows:
                writer.writerow([name, label, row["seed"], row["target"], row["found"],
                                 row["generations"], row["guesses"], row["gen0"], row["best"]])
    with open(os.path.join(RESULTS_DIR, f"{name}_generations.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "setting", "seed", "generation", "best_fitness", "avg_fitness"])
        for label, rows, histories in results:
            for i in range(len(rows)):
                for g in range(len(histories[i])):
                    writer.writerow([name, label, rows[i]["seed"], g, histories[i][g]["best"],
                                     round(histories[i][g]["avg"], 4)])


def run_experiment(name, word_bank):
    title, configs = EXPERIMENTS[name]

    print(f"## {title} ({len(SEEDS)} seeds each)\n")
    print("| setting | found | generations (mean ± sd) | guesses (mean ± sd) | final best fitness (mean ± sd) |")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    results = []
    for config in configs:
        if config == "random":
            label, rows, histories = run_random(word_bank)
        else:
            label, rows, histories = run_ga(config, word_bank)
        results.append((label, rows, histories))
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
    figure.savefig(os.path.join(FIGURES_DIR, f"{name}.png"), dpi=120)
    plt.close(figure)
    write_csvs(name, results)
    print(f"\nsaved figures/{name}.png, results/{name}_seeds.csv and results/{name}_generations.csv\n")


def main():
    names = list(EXPERIMENTS.keys())
    if len(sys.argv) != 2 or (sys.argv[1] not in EXPERIMENTS and sys.argv[1] != "all"):
        print("usage: python3 experiments.py <name>, where <name> is all or one of: " + ", ".join(names))
        sys.exit(1)
    word_bank = load_word_bank()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    if sys.argv[1] == "all":
        for name in names:
            run_experiment(name, word_bank)
        # one file with the per-seed rows of every experiment
        with open(os.path.join(RESULTS_DIR, "all_seeds.csv"), "w", newline="") as out:
            for i in range(len(names)):
                with open(os.path.join(RESULTS_DIR, f"{names[i]}_seeds.csv")) as f:
                    lines = f.readlines()
                out.writelines(lines if i == 0 else lines[1:])
        print("saved results/all_seeds.csv")
    else:
        run_experiment(sys.argv[1], word_bank)


if __name__ == "__main__":
    main()