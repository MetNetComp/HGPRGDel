# Bundled networks

The tool uses the [HGPRGDel checkpoints and network inputs](../NOTICE.md) for e_coli_core, iMM904 and iML1515. Each file stores molecular features alongside the ordered gene and metabolite IDs. Prediction works offline after installation.

The graph uses full compound IDs, including compartment suffixes, for both reaction membership and target selection. The following base names are excluded from reaction edges unless the exact compound is a target.

```text
atp adp amp nad nadh nadp nadph coa h h2o pi ppi co2 nh4 o2 glutathione na1 k mg2 ca2
```

| Network | Compound–reaction edges | Compounds with SMILES | Targets with reference labels |
| --- | ---: | ---: | ---: |
| e_coli_core | 196 | 72 / 72 | 41 / 41 |
| iMM904 | 4,804 | 1,058 / 1,226 | 105 / 105 |
| iML1515 | 7,741 | 1,687 / 1,877 | 408 / 443 |

Compounds without structures retain their network connections and use the encoder output for an empty SMILES string. The tool uses the original learned parameters with corrected compartment mapping. Scores can differ from the original quick run where multiple compartments shared an index.
