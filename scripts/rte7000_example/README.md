# RTE7000 example

Example configs for the OpenSynth D-GITT-RTE7000 datasets (only those). See the [RTE7000 manual page](../../docs/manual/rte7000.md).

```bash
pip install 'gridfm-datakit[rte7000]'
gridfm_datakit rte7000 prepare scripts/rte7000_example/prepare.yaml   # download and prepare one snapshot
gridfm_datakit generate scripts/rte7000_example/generate.yaml         # generate data on it
```

- `prepare.yaml`: which snapshot to prepare and how.
- `generate.yaml`: a generation config for the prepared file, the same as `scripts/config/default.yaml` apart from the network and the perturbations (off).
