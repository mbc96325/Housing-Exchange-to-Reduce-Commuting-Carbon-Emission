# Housing-Exchange-to-Reduce-Commuting-Carbon-Emission

## Correction to the value-of-time sensitivity analysis in Figure 4

*Updated 31 December 2026*

**This correction does not affect the paper’s main estimates of reductions in commuting distance or CO₂ emissions.** The main scenarios use the estimated coefficients directly. The estimated CO₂ reductions under the optimal consumption–investment scenario remain 11.33% in Beijing, 12.09% in Munich, and 13.42% in Singapore.

When writing the original code, we accidentally swapped the standard errors of the travel time and travel cost coefficients. The [corrected code](code/A03_generate_edges_for_matching_v2.py#L332-L348) now pairs each coefficient with its own standard error when sampling the value of time.

Only the low and high value-of-time scenarios use the simulated standard deviation. The correction therefore affects the blue ranges labeled “value of time” in [Figure 4](https://doi.org/10.1038/s41893-025-01658-x) and the corresponding sensitivity estimates in the text. The benchmarks and other sensitivity tests are unchanged.

### Recalculated results for Beijing and Munich

We independently recalculated both sets of results using the public samples for Beijing (2,032 individuals) and Munich (3,131 individuals). For each city, we used the same fitted coefficients and random seed (100) to draw 10,000 pairs of time and cost coefficients before and after the correction. We changed only the assignment of the standard errors and reran the housing allocation for each scenario.

For the **value of time** at the end of year five, the adjustment relative to the benchmark narrowed from ±35.76% to ±22.00% in Beijing and from ±26.42% to ±18.31% in Munich.

The table shows **reductions relative to the original housing assignments**. Each range runs from the low to the high value-of-time scenario. The benchmark for this test is the near-optimal consumption-focused scenario in Figure 4.

| City | Outcome | Benchmark | Before correction | After correction |
| --- | --- | ---: | ---: | ---: |
| Beijing | Commuting distance | 12.90% | 9.52%–15.57% | **10.73%–14.92%** |
| Beijing | CO₂ emissions | 13.92% | 10.19%–16.75% | **11.51%–16.06%** |
| Munich | Commuting distance | 16.38% | 12.42%–20.50% | **14.25%–19.13%** |
| Munich | CO₂ emissions | 15.57% | 11.68%–19.57% | **13.57%–18.21%** |

In both cities, a higher value of time still leads to larger reductions in commuting distance and CO₂ emissions. The ranges are narrower after the correction. The public data exclude individual records for Singapore, so this recalculation covers Beijing and Munich only.

## Installation:
**python version == 3.8**

```
pip install -r requirements.txt
```
## Unzip data
```
python code/__uncompress_data.py
```
## Run model
Run from A01 ~ A10 to replicate the model results and generate figrues.

## Data privacy
Singapore data is not sharable due to privcacy issues. Please only run Munich and Beijing data
