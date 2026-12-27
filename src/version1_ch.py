"""Version 1, Switzerland example: the whole national extract, no bounding box."""

from example_network import SWITZERLAND_PBF, run_example

LABEL = "v1_ch"
PBF = SWITZERLAND_PBF
BBOX = None
POPULATION_SIZE = 100
GENERATIONS = 80


def main(argv=None):
    return run_example(LABEL, PBF, BBOX, argv, generations=GENERATIONS, population_size=POPULATION_SIZE)


if __name__ == "__main__":
    main()
