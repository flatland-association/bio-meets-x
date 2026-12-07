## Plan: Robust-Ready Rail Scheduling Pilot

Build a test-first Python pilot around a real network simplified to rail assets, with seeded synthetic condition scenarios, configurable domain rules, a maintained NSGA-II library, and a browser UI. The first release intentionally excludes robustness/scenario optimization and deterioration; keep those as replaceable model components for a later iteration.

**Findings**
- Workspace is a small Python experiment: `classes.py` has ZK1–ZK5 boolean subclasses and a placeholder `Asset`; `def class(self)`/`self.class` appears syntactically invalid and likely blocks import. `test_classes.py` contains pytest checks for those predicates; `tests/` is empty.
- No rail network, data ingestion, optimizer, visualization, dependency, or project configuration exists yet. `.vscode/settings.json` configures pytest discovery.
- Run the selected interpreter's `python -m pytest -q` early to confirm the import baseline before changing the current model.

**Steps**
1. **Test-first contracts:** Add independent acceptance tests before implementation for condition transitions, repair-window adjacency/cost, schedule feasibility, objective calculations, loader errors, seeded generation, optimizer invariants, and visualization data. Confirm/fix importability as the first narrowly validated slice.
2. **Extensible domain and data:** Implemented the initial condition-state model (ZK1 best through ZK5 worst), network and asset types, plus CSV/JSON adapters into canonical objects. The adapters preserve optional geometry and topology and remain isolated in `data_pipeline.py` so they can be reshaped when the real source data arrives. A seeded snapshot generator applies the pilot condition distribution while preserving network topology and other asset fields. Keep rail assets as the only implemented kind while avoiding rail-only assumptions in shared network/schedule abstractions.
3. **Schedule and objective evaluation:** Represent January 2026 as 30 days × day/night = 60 sequential windows, with no weekend/holiday restrictions or deterioration. Include a no-repair choice; one-window work targets ZK2 and costs 1 unit by day or 1.5 at night; two adjacent windows target ZK1 and pay each window's cost. Do not schedule an action when its target would worsen the asset's current state. Adjacent windows may cross midnight. Model no shared crew limit. Minimize three objectives: total repair cost, final network condition score using fixed ZK scores (1.5, 2.5, 3.5, 4.5, 5) weighted by asset value in each state, and peak number of assets under repair in any one window (disruption). In the rail-only pilot, use rail-asset counts as the weights, equivalent to condition proportions. Validate each objective against hand-calculated schedules. Keep hard caps/resources out of the initial pilot unless later specified.
4. **NSGA-II integration:** Use a maintained multiobjective package (recommend `pymoo`) behind a small optimizer interface, with configuration for population, generations, seed, and objective selection. Encode both repair choice and start window; ensure generated candidates remain within the 60-window horizon and full-day jobs occupy adjacent windows. Test Pareto dominance, feasibility, seeded reproducibility, and a small known tradeoff fixture. Do not implement NSGA-II from scratch.
5. **Browser visualization:** Recommend a Streamlit browser app with Plotly, reusing Python domain objects directly. Provide CSV/JSON network loading and seeded condition generation, a condition-colored network map (geographic when coordinates exist, topology schematic fallback otherwise), Pareto candidate comparison, and a time-based day/night repair plan. Show candidate cost, final condition, and peak disruption together; inspect selected asset/window actions. Keep UI code separate from domain, loader, and optimizer.
6. **Later robustness extension:** Add uncertainty scenarios and robust aggregation only after baseline objectives and schedule contracts pass. Design the evaluator interface so scenario-based costs/condition can be added without changing the domain model; robustness is explicitly not part of this first implementation.

**Relevant files**
- `classes.py` — existing taxonomy/stub; first domain refactor target.
- `test_classes.py` and `tests/` — existing pytest style and location for independent behavior-focused tests.
- `.vscode/settings.json` — pytest discovery settings.
- Proposed package boundaries: `src/biox/domain/` (network, condition, maintenance, schedule), `src/biox/data/` (CSV/JSON adapters and seeded condition generator), `src/biox/optimization/` (evaluation and NSGA-II adapter), `src/biox/visualization/` (chart-ready projections), and `app.py` (Streamlit UI). Final layout should follow the repository's chosen packaging convention.

**Verification**
1. Run `python -m pytest -q` to establish/fix the current parse/import baseline; add tests before production code for each slice.
2. Domain/data tests cover ZK ordering and transitions, malformed/missing/duplicate identifiers, topology references, optional geometry, and deterministic seeded generation.
3. Schedule/evaluation tests use tiny manually calculable fixtures, including day/night cost differences, crossing-midnight consecutive windows, horizon-edge rejection, condition objective, and peak window load.
4. Optimizer tests assert valid schedules, repeatability for a fixed seed, and Pareto properties instead of brittle exact populations; finish with the full pytest suite.
5. Run the Streamlit app locally and manually inspect an uploaded/generated network, map or schematic fallback, Pareto plot, and selected schedule timeline.

**Decisions and assumptions**
- ZK1 is best condition; fixed outcomes are one window → ZK2 and two adjacent windows → ZK1. No deterioration during the planning horizon.
- Real network topology is the input; condition snapshots are synthetic and reproducible from a seed. CSV/JSON are provisional initial formats and may be replaced or extended once source data is received.
- Default condition probabilities are ZK1 0.25, ZK2 0.40, ZK3 0.17, ZK4 0.14, and ZK5 0.04. The generator accepts an override distribution and validates that it covers all states and sums to 1.
- The pilot schedule horizon is 30 days × day/night windows, with no holiday restrictions, unlimited parallel work, and no budget/resource cap. January 2026 was the original example and is now historical; choose a future start date before presenting a live schedule.
- Three minimization objectives are cost, the fixed weighted ZK score (rail counts as the initial weights), and peak concurrent repair load. Peak load gives the stated disruption preference a precise, testable definition.
- Robustness is deferred. NSGA-II uses a maintained library; UI starts as a browser-based Streamlit application.

**Further Considerations**
1. Implementation will need a representative real network sample or agreed CSV/JSON field schema before the data contract can be finalized. Preserve optional geographic geometry; use topology-only schematic rendering when absent.
2. The condition distribution generator needs scenario frequencies/parameters grounded in the observed real-world case. Keep these configuration-driven and seedable; avoid implying synthetic assignments are measured data.
