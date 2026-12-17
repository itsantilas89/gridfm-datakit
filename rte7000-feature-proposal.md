<!-- Issue title: [Feature Proposal] Support OpenSynth RTE7000 grid snapshots -->

## Summary

Add an opt-in module, `gridfm_datakit/rte7000/`, that turns a snapshot of the OpenSynth D-GITT RTE7000 datasets ([2021](https://huggingface.co/datasets/OpenSynth/D-GITT-RTE7000-2021), [2022](https://huggingface.co/datasets/OpenSynth/D-GITT-RTE7000-2022), [2023](https://huggingface.co/datasets/OpenSynth/D-GITT-RTE7000-2023)) into a grid that datakit can generate data on with `reader: powsybl`.

This would give datakit users a public, node-breaker model of the French grid with several thousand buses.

---

## Motivation and Context

The use case is generating power flow data on a large public grid, by integrating an external dataset with datakit.

The snapshots describe topology and static equipment data only, so datakit cannot use them as published. In the snapshot I worked with (2023-12-31 23:55):

- every load is 0 MW and generators have no set-points;
- the grid is split into about a hundred islands, and only about half of the generators are connected;
- most generators are not regulating voltage;
- the slack terminal is on a busbar with no generator;
- with a synthetic load added, the AC OPF does not converge until some thermal, voltage and reactive limits are widened.

I have a prototype that handles these. From that snapshot it produces a 6582-bus grid, on which datakit generated 10 scenarios in `mode: pf` with no exceptions. It needed a synthetic load (20 % of connected Pmax) and wider limits on 20 of 9661 branches, 17 of 5960 voltage levels and 53 of 6177 generators.

Following earlier advice from the maintainers, I would like to add this inside datakit rather than in a separate package, so the two cannot drift apart in version.

Prototype: https://github.com/itsantilas89/gridfm-datakit/tree/main/gridfm_datakit/xiidm_process

---

## Proposed Scope

**Core functionality**

- Download one snapshot and verify its checksum.
- Prepare it with a single command driven by a YAML file (for example `gridfm_datakit rte7000 prepare config.yaml`): synthetic loads, voltage regulation, slack placement, reactive and voltage limits, and the smallest limit widening that makes the OPF solve.
- Connecting the grid (closing switches) is a user choice, `connect: true | false`. The other fixes apply either way. If generation does not work without it, the documentation will say so.
- A report next to each prepared grid listing every invented or changed value, marking the result as synthetic. The raw file is never modified.
- A final check that runs a small generation and fails with an error if it does not work.
- Documentation in `docs/manual/` and `docs/components/`, and example and test configs in `scripts/config/` and `tests/config/`.

**Optional extensions**

- Support for `pf_solver: powsybl`.

**Explicitly excluded**

- Other OpenSynth datasets, or XIIDM files in general. The module is specific to RTE7000 and refuses other input.
- Reconstructing real loads and generation from public data.
- Plotting and publishing of generated datasets.

**Success criteria**

- No change in behaviour for other grids or readers.
- Preparation is reproducible from snapshot, config and seed.
- Tested on a sample of snapshots spread over the three years (about 150: every month, weekday and weekend, night and peak), with the pass rate published for each stage and for both `connect` settings.
- A snapshot counts as passing only within stated limits on how much was changed (share of limits widened, voltage range, share of buses kept).

---

## Target Release

- [ ] Next minor release (e.g., v0.X)
- [ ] Future release (not the next one)
- [x] Unsure / exploratory

This depends partly on when #146 is merged.

---

## Affected Components / Repositories

- [ ] Models / architectures
- [x] Data pipelines
- [ ] Training / evaluation code
- [x] Documentation
- [x] Tooling / CI
- [ ] Other (please specify)

Target repository: `gridfm-datakit` only. Expected impact: a new CLI subcommand, a new optional dependency extra and new documentation, with no changes to existing APIs.

---

## Maturity Level

- [ ] Idea / design discussion
- [x] Research prototype
- [ ] Partially implemented
- [ ] Production‑ready

The prototype has been run end to end on one snapshot only, and not in `mode: opf`.

---

## Dependencies and Risks

- **#146 (generator and bus maps, issue #143).** Preparing a grid writes new limits back to individual PowSyBl elements, so these maps must be right. On `main` (15e4f90), 6075 of 6170 generators in my connected grid map to the wrong row; with #146, none do, and the limit widening then gives the results above without any other patch. Generating data from an already prepared grid works on `main` today (`pf_solver: powermodel`).
- **`connect: false` needs the branch map fixed too.** On my unconnected grid it is wrong for 7155 of 7667 lines, even with #146. #132 targets this, but there `load_net` currently raises `ValueError: MATPOWER branch row 4 does not describe pypowsybl branch 0CHENL61SENAR` (pypowsybl 1.16.1).
- **#133 (several loads on one bus)** would only be needed for the optional `pf_solver: powsybl` support.
- **Backward compatibility.** The module is opt-in, so existing workflows are unaffected.
- **New dependencies**, as an optional extra `[rte7000]`: `pypowsybl`, `huggingface_hub`, `networkx`.
- **pypowsybl versions.** The MATPOWER export of disconnected branches differs between releases (see #132), so the supported versions need to be stated.
- **Data licence.** The datasets are under CDLA-Permissive-2.0. No snapshot files would be committed to the repository; tests would use a small made-up grid with the same defects.
- **Realism.** Loads and some limits are invented, so results are not RTE operating data.
- **Performance.** Preparing the full grid takes about 10 minutes on 8 cores, mostly in the limit widening.

---

## Breaking Changes

- [x] No
- [ ] Yes (please describe)

---

## Testing and Validation Plan

- Unit tests on the small made-up grid, with no download needed in CI.
- The existing unit and integration tests, to show nothing changes for other grids.
- The snapshot sample described under success criteria.
- `gridfm_datakit validate` on data generated from prepared grids.
- A reproducibility check: preparing the same snapshot twice with the same config and seed gives the same grid.

---

## Contribution Plan

- Primary contributor(s): @itsantilas89
- Organization(s): TODO

Pull requests will follow `CONTRIBUTING.md` and be signed off (DCO).

---

## Additional Notes

Questions for the maintainers:

1. Is `gridfm_datakit/rte7000/` with its own CLI subcommand the right place, or would you rather have it under `gridfm_datakit/powsybl/`?
2. When do you expect #146 to be merged?
3. I found two bugs on `main` that are not specific to RTE7000, and no open PR or issue for either. Should I send my fixes as separate PRs?
   - With `reader: powsybl`, one branch of each anti-parallel pair has its flows reported at swapped ends, because `PowerModels.parse_file` reverses it.
   - The PowSyBl export leaves `NaN` where a value is undefined, as in raw RTE7000 snapshots, and PowerModels then fails with `the matlab string "nan" can not be parsed to Int64 data`.
