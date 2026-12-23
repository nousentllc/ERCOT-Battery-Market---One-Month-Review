# ERCOT Beyond the Adder: A Forensic Analysis of Price Formation

## Research guide

Reviewed 23 December 2026 · [Source revision ec7e29acd](https://github.com/nousentllc/ERCOT-Battery-Market---One-Month-Review/tree/ec7e29acd48736ac3a05ba4df98b2feca205ccbd)

### Manuscript and publication

[ERCOT Beyond the Adder · v1.0](ERCOT_Beyond_The_Adder.pdf) · [TeX](ERCOT_Beyond_The_Adder.tex). The [build receipt](docs/compilation-2026-12-13.json) documents the archived rendering.

### Findings and implications

In the winter event window, compressed real-time energy adders coexisted with high ancillary service prices. Monitoring the adder alone missed part of the scarcity signal.

### Verification and Lean coverage

The event study compares awards, price tails and proxies for storage feasibility. This repository contains no Lean proof files.

### Negative results and counterexamples

The observed prices alone cannot identify depletion as the unique cause or establish withholding.

### Open questions

Does the pattern persist outside the event in matched hours with similar load and reserve needs?

### Versions and reproduction

Reconcile the [window summary](DAMASAGG_wave1_window_summary.csv) with the hourly awards before comparing product tails. [Source inventory](docs/ARTIFACT_CATALOG.md)

## Manuscripts and preservation · December 13, 2026

[Manuscript and PDF catalog](docs/ARTIFACT_CATALOG.md) · [File identities and compilation gaps](docs/artifact-manifest-2026-12-13.json).

Compiled from the unchanged public TeX: [PDF](<ERCOT_Beyond_The_Adder.pdf>). [Compilation receipt](docs/compilation-2026-12-13.json). This is an archived rendering of the source, with no new scientific or journal-readiness claim.


**Status:** Public Release (v1.0)  
**Event Window:** January 2026 ("Fern" Stress Event)  
**Focus:** Real-Time Co-optimization (RTC+B), Battery Feasibility, and Scarcity Migration

## 📉 Overview

This repository contains the analytical code, data schema, and reproducibility artifacts for the technical report **"ERCOT Beyond the Adder."**

The project provides a forensic reconstruction of market outcomes during the **Winter Storm Fern** stress event (Jan 2026). It challenges the legacy heuristic of monitoring Operating Reserve Demand Curve (ORDC) adders, demonstrating instead that under the RTC+B regime, scarcity value structurally migrates to **Ancillary Service (AS) Market Clearing Prices for Capacity (MCPC)** when intertemporal feasibility constraints bind.

## 🔑 Key Findings

1.  **Scarcity Migration:** During the Fern event, energy-side scarcity adders ($a^{RT}$) remained compressed, while AS prices (ECRS, Reg-Up) exhibited extreme tail behavior. This is consistent with the **KKT prediction** that binding State-of-Charge (SoC) constraints isolate the AS market from the energy market.
2.  **Stack Geometry ($H_k$):** One proposed explanation for the gap between scheduled supply and real-time scarcity is **supply stack convexity**. Our analysis of Day-Ahead awards shows the Herfindahl-Hirschman Index ($H_k$) for marginal blocks spiked ($>0.4$), creating a brittle supply curve sensitive to minor feasibility shocks.
3.  **Feasibility as Scarcity:** We introduce the **Participation Exhaustion** proxy, distinguishing between strategic withholding and physical depletion. The data suggests that **Feasibility Truncation** (running out of duration) was the binding constraint for the storage fleet.

## Repository structure

- [Notebooks](notebooks/) contains the Fern selection, stack geometry, and scarcity migration analyses.
- [Source](src/) contains the geometry and feasibility functions.
- [Report source](ERCOT_Beyond_The_Adder.tex), the [TikZ assets](tikz/), and the tracked summary CSVs contain the archived analysis materials.

## 🛠️ Methodology & Replication

### 1. The "Fern" Protocol

To avoid circular reasoning, this analysis defines the stress window using **Price-Blind Physical Triggers** (Section 2.4 of the report):

* **Load Trigger:** System Load  of seasonal baseline.
* **Weather Trigger:** Temperature deviations .
* *Note: Intervals are selected BEFORE analyzing price outcomes.*

### 2. Input data

The notebooks use normalized historical inputs. Place your archived extracts in the paths below before executing the notebooks. The archived summary CSVs in the repository root are derived outputs. In particular, hourly VWAP and total MW are insufficient to reconstruct individual award-block shares for the HHI calculation.

| Notebook | Expected input relative to the repository root | Required CSV columns |
| --- | --- | --- |
| Fern protocol | `data/raw/ercot_load_2026.csv` | `Time`, `SystemLoad` |
| Fern protocol | `data/raw/weather_zones_2026.csv` | `Time`, `LZ_NORTH_Temp` |
| Stack geometry | `data/processed/damasagg_2026_jan.csv` | `DeliveryDate`, `HourEnding`, `AncillaryType`, `AwardedMW` |
| Stack geometry | `data/processed/dam_clearing_prices.csv` | `DeliveryDate`, `HourEnding`, `ClearingPrice` |
| Scarcity migration | `data/processed/rtm_spp_components.csv` | `Time`, `LMP`, `RTRDPA`, `MCPC_ECRS` |

Use compatible timestamps across the load and weather files. Use the study's ECRS award blocks labeled `ECRS` in the normalized award table. Supply one matching ECRS clearing-price row per delivery date and hour. The Fern notebook's `68000` MW threshold is a placeholder. Set it to the seasonal Q90 used in the analysis when replaying the historical selection.

[ERCOT Market Information](https://www.ercot.com/mktinfo/index.html) links to historical market prices, capacity clearing prices, and the public data portal. The [NP4-19-CD product](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-19-CD) is an aggregated DAM ancillary **offer curve**. Use archived award-block observations for `AwardedMW`.

### 3. Run the notebooks

From a clone of [this repository](https://github.com/nousentllc/ERCOT-Battery-Market---One-Month-Review), run the following with Python 3.10 or later.

```sh
python3 -m pip install -r requirements.txt jupyterlab
jupyter lab
```

Open one of the notebooks under `notebooks/` and run its cells in order. The documented paths work when the kernel starts in either the repository root or the notebook directory. A historical replay requires the normalized inputs listed above.

## 📊 Visualizations

Key visualizations generated by this codebase include:

* **Stack Convexity Plot:** Visualizing the shift from "Broad" to "Vertical" supply stacks.
* **The Price Layer Cake:** Decomposing  into LMP, Adders, and MCPC components.
* **Re-Entry CDF:** Distinguishing physical recharge latency from economic withholding.

## 📜 Citation

If you use this code or the "Stack Geometry" framework in your research, please cite:

> **Author, J.** (2026). *ERCOT Beyond the Adder: A Forensic Analysis of Price Formation During Winter Storm Fern.* Technical Report v1.0.

## ⚠️ Disclaimer

This analysis is based on public ERCOT market data and derived metrics. It does not constitute investment advice. "Fern" is a stress event designation used for analytical isolation; specific dates and outcomes are historical to the 2026 operating year. The authors are not affiliated with the Electric Reliability Council of Texas.
