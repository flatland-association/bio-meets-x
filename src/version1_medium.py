"""Version 1, medium example: Greater Zurich region (Baden - Zurich - Winterthur)."""

from example_network import SWITZERLAND_PBF, run_example
from osm_extract import BoundingBox

LABEL = "v1_medium"
PBF = SWITZERLAND_PBF
BBOX = BoundingBox(8.10, 47.25, 8.80, 47.65)
POPULATION_SIZE = 100
GENERATIONS = 70


def main(argv=None):
    return run_example(LABEL, PBF, BBOX, argv, generations=GENERATIONS, population_size=POPULATION_SIZE)


if __name__ == "__main__":
    main()
