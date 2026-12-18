The GA only gets one number back for each guess (green = 3, yellow = 1, gray = 0, max 15). The tile colours stay inside `check.py`, so crossover and mutation only see words and selection only sees that number. Nothing is remembered between generations except the population.

Files:

* `check.py`: Wordle scoring and the oracle that hides the target word
* `ga.py`: the genetic algorithm
* `random_search.py`: random search with the same word generator and oracle (part 4.2)
* `experiments.py`: runs each configuration over seeds 1 to 10, prints a table, saves a plot
* `word_bank.txt`: the possible answers

run GA once:

* python3 ga.py --random-seed 3
* python3 ga.py --population-size 200 --selection-method rank --crossover-method single-point
  --crossover-probability 0.9 --mutation-probability 0.1 --max-generations 500

run one experiment:

* python3 experiments.py baseline | population | selection | mutation | crossover | crossover-method | random

run all experiments:

* for e in baseline population selection mutation crossover crossover-method random; do python3 experiments.py $e; done

score a guess against target:

* python3 check.py crane stake
