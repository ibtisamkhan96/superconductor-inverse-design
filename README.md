# Inverse Design of Superconductors
### An AI engine that proposes new candidate materials, not just predictions

Forward ML predicts properties from materials. The frontier of materials AI (MatterGen, GNoME) is the **inverse problem: specify the property, generate the material.** This project implements a complete, transparent inverse design loop on real experimental data.

**Data:** 16,414 real superconductors with chemical formulas and measured critical temperatures, from the SuperCon database via Stanev et al., *npj Computational Materials* (2018).

## How it works

1. **Parse chemistry**: formulas to element-fraction vectors (87 elements)
2. **Uncertainty-aware surrogate**: bagged gradient-boosting ensemble, composition to Tc (held-out **R² 0.83, MAE 6.2 K**), sanity-checked on famous materials (YBCO, MgB2, Nb3Sn all land near their measured values)
3. **Genetic algorithm over chemistry itself**: compositions mutate, crossbreed, and evolve toward high predicted Tc, with an uncertainty penalty keeping the search inside chemistry the model understands
4. **Novelty audit**: every proposal is measured against all 16,414 known materials

## The headline result, in two phases

**Phase 1 (unconstrained): the engine rediscovered the world record holder.** Left to optimise freely, the GA converged onto Hg-Ba-Ca-Cu-O chemistry: HgBa2Ca2Cu3O8, the *real* ambient-pressure Tc record holder (~134 K). The AI found the actual champion of superconductivity from data alone. Powerful validation, zero novelty.

**Phase 2 (novelty-constrained): genuine proposals.** With a hard novelty wall (no candidate within L1 distance 0.10 of any known material) plus a crowding penalty, the engine produced **12 novel candidate compositions with predicted Tc of 119 to 132 K**, including Mo-, Pb-, and In-substituted cuprate variants, each reported with its uncertainty and its distance from known chemistry so a human can choose along the novelty-reliability frontier.

## Honest limitations (read before getting excited)

- **Composition is not a material**: Tc also depends on crystal structure, doping, synthesis, and pressure. Proposals are hypotheses for DFT screening, not discoveries.
- **No charge-balance check**: a SMACT-style validity filter is the natural next step.
- **Novelty and reliability trade off**: the further from known chemistry, the less the prediction deserves trust; the candidate table reports both numbers deliberately.
- **Database bias**: SuperCon over-represents cuprates and the engine inherits that prior.

## Repository structure

```
analysis.ipynb        # Executed notebook with all outputs
analysis.py           # Script version
data/                 # SuperCon formulas + Tc (16,414 materials)
charts/               # Surrogate validation, GA evolution, chemistry map
```

Run: `pip install pandas numpy scikit-learn scipy matplotlib seaborn` then open the notebook.

**Data source:** Stanev, V. et al. (2018), *Machine learning modeling of superconducting critical temperature*, npj Computational Materials 4, 29. Underlying data from the NIMS SuperCon database.

*Author: Ibtisam Ahmed Khan, MSc Engineering Management (Tsinghua), BEng Materials Engineering (GIKI), [linkedin.com/in/ibtisam-ahmed-khan](https://linkedin.com/in/ibtisam-ahmed-khan)*
