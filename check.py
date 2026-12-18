# this program receives a guess from the genetic algorithm and scores it
import os
import random

WORD_LENGTH = 5
GREEN, YELLOW, GRAY = "G", "Y", "X"
POINTS = {GREEN: 3, YELLOW: 1, GRAY: 0}
MAX_SCORE = POINTS[GREEN] * WORD_LENGTH

# 2315 words were obtained from https://benrosenberg.info/posts/edit-distance-wordle/word_bank.txt
# and then we removed obscure/insensitive words as per https://technology.inquirer.net/114913/new-taboo-wordle-removes-insensitive-words
WORD_BANK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "word_bank.txt")


def load_word_bank(path=WORD_BANK_PATH):
    # import wordle solutions from word_bank.txt
    with open(path) as f:
        return [line.strip().lower() for line in f if line.strip()]


def check(guess, target):
    guess = guess.lower()
    target = target.lower()
    if len(guess) != WORD_LENGTH or len(target) != WORD_LENGTH:
        raise ValueError(f"guess and target must be {WORD_LENGTH} letters")

    feedback = [GRAY] * WORD_LENGTH
    remaining = {}

    # look for letters in correct positions
    for i in range(WORD_LENGTH):
        if guess[i] == target[i]:
            feedback[i] = GREEN
        else:
            remaining[target[i]] = remaining.get(target[i], 0) + 1

    # look for any yello letters
    for i, g in enumerate(guess):
        if feedback[i] != GREEN and remaining.get(g, 0) > 0:
            feedback[i] = YELLOW
            remaining[g] -= 1

    return feedback


# new score method based o checkpoint 2
def score(feedback):
    # green = 3, yellow = 1, gray = 0, so a solved word scores MAX_SCORE
    total = 0
    for tile in feedback:
        total += POINTS[tile]
    return total


# oracle hiding the target word from the GA. it only hands back one number per
# guess, so the GA never sees which letters were green, yellow or gray
class Oracle:
    def __init__(self, word_bank, seed=None):
        rng = random.Random(seed)
        self.target = rng.choice(word_bank)
        self.queries = 0

    def score(self, word):
        self.queries += 1
        return score(check(word, self.target))

    def reveal(self):
        # to print results after the run
        return self.target


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("usage: python check.py <guess> <target>")
        sys.exit(1)
    print("".join(check(sys.argv[1], sys.argv[2])))
