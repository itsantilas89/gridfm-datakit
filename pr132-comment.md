I tried this branch (82c01e6) on a public node-breaker grid, and `load_net` fails (pypowsybl 1.16.1):

```python
from huggingface_hub import hf_hub_download
from gridfm_datakit.powsybl import load_net

path = hf_hub_download(
    "OpenSynth/D-GITT-RTE7000-2023",
    "2023/12/31/recollement-auto-20231231-2355-enrichi.xiidm.bz2",
    repo_type="dataset",
)
load_net(path)
```

```
ValueError: MATPOWER branch row 4 does not describe pypowsybl branch 0CHENL61SENAR
```

The cause seems to be the line just before it, `0CHENL61CHENE`, which is disconnected at both ends. Its `bus_id` is empty at both ends, and so is the `bus_id` of its bus-breaker buses (`0CHENP6_4`, `CHENEP6_22`). The branch walk therefore skips it at `if None in buses: continue`, but the export still writes a row for it:

| Export row | Buses | In service | pypowsybl line |
|---|---|---|---|
| 3 | `0CHENP6_0` – `0PLISP6_0` | yes | `0CHENL610PLIS` |
| 4 | `0CHENP6_0` – `CHENEP6_2` | **no** | `0CHENL61CHENE` (skipped) |
| 5 | `0CHENP6_0` – `SENARP6_0` | yes | `0CHENL61SENAR` |

Row 4 is never consumed, so `0CHENL61SENAR` is compared against it.

One option might be to match an out-of-service row by the voltage levels of its end buses when the bus lookup fails. I haven't tried that.
