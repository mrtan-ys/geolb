# Data

The LP instances combine two public datasets with parameters generated from documented rules. Raw downloads (`raw/`) and built instances (`instances/*.npz`) are not committed; the scripts below recreate them.

```bash
uv run python scripts/download_data.py     # raw/  (about 1.8 GB, mostly the Azure trace)
uv run python scripts/prepare_data.py      # processed/  (small CSVs, committed)
uv run python scripts/build_instances.py   # instances/  (+ index.csv with HiGHS reference optima)
```

## Real inputs

| File | Source | License | Content |
| --- | --- | --- | --- |
| `processed/demand_profile.csv` | [Azure LLM Inference Trace 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) (code and conversation traces, one week each, collected May 2024; timestamps in UTC) | CC-BY | Requests per hour for 168 hours, indexed by local hour of the week (0 = Monday 00:00, US Central time); `share` is normalized to mean 1 |
| `processed/azure_hourly_utc.csv` | same | CC-BY | Raw hourly counts per trace in UTC, before re-indexing |
| `processed/regions.csv` | [US Census Bureau, 2020 Centers of Population by state](https://www.census.gov/geographies/reference-files/time-series/geo/centers-population.html) | Public domain | 48 contiguous states + DC: population, population-weighted centroid, UTC offset in May |
| `sites.csv` | Public city coordinates of 7 data center locations | n/a | Coordinates and time zone of each site |

Please cite the Azure trace as: Stojkovic, Zhang, Goiri, Torrellas, Choukse. *DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency*. HPCA 2025.

If `download_data.py` cannot reach census.gov, open the Census link above in a browser, download `CenPop2020_Mean_ST.txt` (state level), save it as `raw/census_cenpop2020/CenPop2020_Mean_ST.txt`, and rerun `prepare_data.py`.

## Generated parameters (seeded)

| Parameter | Rule |
| --- | --- |
| Regional demand $L_{jt}$ | Weekly profile times the region's population share, shifted to the region's local time; mean total load 1000 units per hour |
| Electricity price $p_{it}$ | Site base price (`sites.csv`, 35 to 65 USD/MWh) times a local-time daily cycle (amplitude 0.4, afternoon peak) times uniform noise of plus or minus 15% |
| PUE $\gamma_i$ | `sites.csv` (1.10 to 1.30) |
| Capacity $C_i$ | 1.3 x peak total load (interactive + average batch), split by `capacity_weight` |
| Latency $d_{ij}$ | 5 ms + great-circle distance / 100 km; admit pairs below `dmax_ms` (default 30 ms), plus each region's nearest site even if it exceeds the threshold |
| Batch jobs | 50 classes; nominal windows drawn from 4 to 48 hours, clipped at the horizon; total batch volume is `interactive_volume * 0.3 / 0.7`, i.e. 30% of combined interactive and batch load |

The base prices, PUE values and capacity weights in `sites.csv` are modelling assumptions, not measurements.

The nearest-site exception is implemented in `model.py`; this is a soft exception
to the nominal latency cutoff, not a strict latency guarantee. The data audit
lists any admitted pairs above the threshold. City coordinates approximate sites;
they are not verified provider facility coordinates. A fixed dominant May UTC
offset per state is an approximation for states spanning multiple time zones.
Request counts are normalized load proxies, not measured server-hours or energy.
The two trace weeks are aligned by weekday and hour, not added by calendar date.

## Reproducible data audit

```bash
uv run python scripts/audit_simplex_data.py
```

This reconstructs all 168 profile hours from `azure_hourly_utc.csv`, verifies
counts, normalization, geographic inputs and seeded instance reproducibility,
and checks the real LP with HiGHS. Output is `results/simplex_data_audit.json`,
including SHA-256 input fingerprints and any latency exceptions. If the Census
raw file is present at the path above, population and centroid values are also
compared with it. Otherwise the report explicitly marks that check unavailable.
It does not claim to re-aggregate the 1.8 GB Azure request-level downloads.

Azure's dataset description explicitly requests attribution to DynamoLLM and
links to its [CC BY 4.0 license](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE).
Preserve that attribution when distributing derived profiles. Source links and
audit limitations are also documented in this file.

## Synthetic families

`src/geolb/generator.py` places data centers and regions at random in a continental-US box and draws demand, prices and capacities with the same rules. Sizes (`SIZES`): XS (about 120 variables, for unit tests), S (about 8e3), M (about 2.8e5) and L (about 5e6, built with `--large`). `instances/index.csv` lists every built instance with its size and the HiGHS optimal objective `ref_obj`.
