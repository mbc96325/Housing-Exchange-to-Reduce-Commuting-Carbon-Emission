# Housing-Exchange-to-Reduce-Commuting-Carbon-Emission

## Correction to the value-of-time sensitivity analysis in Figure 4

**This correction does not affect the paper’s main estimates of reductions in commuting distance or CO₂ emissions.** The main scenarios use the estimated coefficients directly, so the reported CO₂ reductions of 11.33% in Beijing, 12.09% in Munich, and 13.42% in Singapore are unaffected.

When writing the original code, we accidentally swapped the standard errors of the travel time and travel cost coefficients. The [corrected code](code/A03_generate_edges_for_matching_v2.py#L332-L348) now pairs each coefficient with its own standard error when sampling the value of time.

Only the high and low value-of-time scenarios use the simulated standard deviation to adjust the value of time. The correction can therefore change the blue ranges labeled “value of time” in [Figure 4](https://doi.org/10.1038/s41893-025-01658-x) and the corresponding sensitivity estimates in the text. The benchmark values and the other sensitivity tests in Figure 4 are unchanged.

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
