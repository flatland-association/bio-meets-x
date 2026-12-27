"""Version 1, small example: the original Brugg/Baden bounding box."""

from example_network import SWISS_EXAMPLE_BBOX, SWISS_EXAMPLE_PBF, run_example

LABEL = "v1_small"
PBF = SWISS_EXAMPLE_PBF
BBOX = SWISS_EXAMPLE_BBOX
POPULATION_SIZE = 20
GENERATIONS = 10


def main(argv=None):
    return run_example(LABEL, PBF, BBOX, argv, generations=GENERATIONS, population_size=POPULATION_SIZE)


if __name__ == "__main__":
    main()
