# Verified Experiments Log (Elliptic++, CPU)

## A. Pre-Shutdown Chronological Split (`cut_step = 32`, 6 Seeds: 42–47)
- Source: `(8000, 182)` | Target: `(4000, 182)` | Test: `3800` (`559` illicit)
- Leakage audit: feature columns span `Local_feature_1` .. `out_BTC_total`; top RF predictors are `Local_feature_53 (0.0575)`, `55 (0.0495)`, `59 (0.0459)`, `47 (0.0354)`, `61 (0.0337)`.

### Neural + Linear Runs (`generate_all_results.py`, 30 epochs)
- **Source-Only LogReg (182):** AUC-PR `0.7626 ± 0.0000`, seed-42 AUC-ROC `0.9552`, Macro-F1 `0.8630`, MCC `0.7273`, FPR@95%TPR `0.1802`
- **DA-GAT-Trans (w/o MC-MIFF, 182):** AUC-PR `0.9086 ± 0.0124`, seed-42 AUC-ROC `0.9781`, AUC-PR `0.9289`, Macro-F1 `0.9181`, MCC `0.8366`, FPR@95%TPR `0.0978`
- **XAI-CC-DTL-MIFF (d=64, Optimal):** AUC-PR `0.8905 ± 0.0121`, JSD `0.0575 -> 0.0472 (-17.88%)`, mean `|r| = 0.1042`, CPU `0.3604 ms/tx`, seed-42 AUC-ROC `0.9666`, Macro-F1 `0.8952`, MCC `0.7906`, FPR@95%TPR `0.2018`, XAI `tau_K = 0.9556`, completeness err `5.18e-10`
  - Wilcoxon vs LogReg: `W = 0.0, p = 0.03125, diff = +0.1279, d = 10.58`
  - Wilcoxon vs D=182: `W = 1.0, p = 0.0625 (n.s.), diff = -0.0181, d = -1.091`
  - Friedman (3 models): `chi2 = 10.333, p = 0.0057`
- **XAI-CC-DTL-MIFF (d=96):** AUC-PR `0.8863 ± 0.0130`, JSD `0.0575 -> 0.0636 (+10.56%)`, mean `|r| = 0.0903`, CPU `0.6161 ms/tx`, seed-42 AUC-ROC `0.9680`, Macro-F1 `0.8885`, MCC `0.7788`, FPR@95%TPR `0.1311`, XAI `tau_K = 1.0000`, completeness err `1.51e-9`
  - Wilcoxon vs LogReg: `W = 0.0, p = 0.03125, diff = +0.1237, d = 9.48`
  - Wilcoxon vs D=182: `W = 3.0, p = 0.15625 (n.s.), diff = -0.0223, d = -1.057`
  - Friedman (3 models): `chi2 = 9.333, p = 0.0094`

### Tree Baselines (`run_tabular_baselines.py`, 6 seeds)
- **RandomForest (SO):** AUC-PR `0.9895 ± 0.0005`, AUC-ROC `0.9969 ± 0.0003`, Macro-F1 `0.9786 ± 0.0008`, MCC `0.9574 ± 0.0015`, FPR@95%TPR `0.0048 ± 0.0011`
- **RandomForest (+5% target):** AUC-PR `0.9909 ± 0.0005`, AUC-ROC `0.9976 ± 0.0002`, Macro-F1 `0.9800 ± 0.0008`, MCC `0.9601 ± 0.0015`, FPR@95%TPR `0.0037 ± 0.0005`
- **HistGBDT (SO):** AUC-PR `0.9919 ± 0.0000`, AUC-ROC `0.9977 ± 0.0000`, Macro-F1 `0.9841 ± 0.0000`, MCC `0.9683 ± 0.0000`, FPR@95%TPR `0.0012 ± 0.0000`
- **HistGBDT (+5% target):** AUC-PR `0.9929 ± 0.0000`, AUC-ROC `0.9981 ± 0.0000`, Macro-F1 `0.9835 ± 0.0000`, MCC `0.9672 ± 0.0000`, FPR@95%TPR `0.0015 ± 0.0000`

## B. Hard Dark-Market Shutdown Split (`Time step <= 34 -> >= 43`, 3 Seeds: 42–44)
- SourceFull: `(29894, 182)` (`3462` illicit) | SourceNN: `(12000, 182)` (`1963` illicit) | Target 5%: `334` (`3` illicit) | Test: `6353` (`166` illicit, baseline `0.0261`)
- MC-MIFF mean JSD shift: `0.0657 -> 0.0421 (-35.95%)`
- **LogReg (SO, full):** AUC-PR `0.0557 ± 0.0000`, AUC-ROC `0.7516 ± 0.0000`, Macro-F1 `0.4456 ± 0.0000`, FPR@95 `0.4922 ± 0.0000`
- **RandomForest (SO, full):** AUC-PR `0.0457 ± 0.0038`, AUC-ROC `0.6650 ± 0.0090`, Macro-F1 `0.4022 ± 0.0194`, FPR@95 `0.6171 ± 0.0248`
- **HistGBDT (SO, full):** AUC-PR `0.0525 ± 0.0031`, AUC-ROC `0.7314 ± 0.0124`, Macro-F1 `0.4138 ± 0.0089`, FPR@95 `0.4644 ± 0.0229`
- **RandomForest (+5% target):** AUC-PR `0.0574 ± 0.0033`, AUC-ROC `0.7551 ± 0.0070`, Macro-F1 `0.4653 ± 0.0123`, FPR@95 `0.4035 ± 0.0050`
- **HistGBDT (+5% target):** AUC-PR `0.0581 ± 0.0073`, AUC-ROC `0.7569 ± 0.0218`, Macro-F1 `0.4409 ± 0.0174`, FPR@95 `0.4401 ± 0.0441`
- **DA-GAT-Trans (w/o MC-MIFF, 182):** AUC-PR `0.0490 ± 0.0059`, AUC-ROC `0.6700 ± 0.0075`, Macro-F1 `0.5359 ± 0.0079`, FPR@95 `0.6647 ± 0.0292`
- **XAI-CC-DTL-MIFF (d=64):** AUC-PR `0.0401 ± 0.0013`, AUC-ROC `0.6757 ± 0.0109`, Macro-F1 `0.3893 ± 0.0129`, FPR@95 `0.6175 ± 0.0386`

## C. Cross-Chain BTC (Elliptic++) -> ETH (XBlock EPTransNet)
- Aligned 20 ledger-agnostic features; **14/20 invert polarity** (`log_in_deg`: BTC `-0.0507` vs ETH `+0.6524`, `in_max_to_mean`: `-0.1672` vs `+0.6061`).
- MC-MIFF (`20 -> 12`, `-40.0%`): JSD `0.2140 -> 0.1864 (-12.88%)`.
- **Zero-Shot Chronological (5 seeds, 42–46; `0/658` pos in target 5%):** Full `0.1097 ± 0.0094` vs No-MIFF `0.0862 ± 0.0095` vs LogReg `0.0526 ± 0.0000`; Friedman `chi2 = 10.0, p = 0.0067`; seed-42 XAI `tau_K = 0.8667`, err `5.36e-9`.
- **Stratified 5% Few-Shot (6 seeds, 42–47; `58/658` pos in target 5%):** Full `d=12` AUC-PR `0.8055 ± 0.0321`, Macro-F1 `0.8925 ± 0.0071` (best cross-chain), MCC `0.7869 ± 0.0145` (best cross-chain), Wilcoxon vs LogReg `W = 0.0, p = 0.03125, diff = +0.7252`, Wilcoxon vs D=20 `W = 10.0, p = 1.0000`, Friedman `chi2 = 12.2, p = 0.0067`.
