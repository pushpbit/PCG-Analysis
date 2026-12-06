PCG REPRODUCTION — Windows / Python 3.11

Keep PCG_Reproduce.py and PCG_Manuscript_Refined(2).docx in the same folder.
Open Command Prompt there. Install dependencies:
  py -3.11 -m pip install numpy pandas scipy scikit-learn matplotlib python-docx

Run all outputs (default 5000 paired bootstrap replicates per condition):
  py -3.11 PCG_Reproduce.py --mode all --bootstrap 5000
Quick smoke test (not suitable for final inference):
  py -3.11 PCG_Reproduce.py --mode all --bootstrap 20 --out PCG_QuickTest
Exact extraction only:
  py -3.11 PCG_Reproduce.py --mode archive
Optional CUDA numerical cross-check (requires working CUDA PyTorch):
  python PCG_Reproduce.py --mode all --device cuda
The simulation, bootstrap and plotting use CPU; CUDA mode checks a small sigmoid calculation on the GPU only. No neural network is trained.

OUTPUTS
PCG_Results/manuscript_original: 17 original CSV tables, 17 original image files,
 captions and figure SHA256 hashes. Values are copied from the source, not recomputed.
PCG_Results/independent_simulation: newly computed Tables 6–17 and Figures 7–16;
 design Tables 1–5 and conceptual Figures 1–6 and 17 copied from manuscript in all mode.
 Also includes per-unit prediction/selector CSVs for all 50 conditions, complete metrics,
 paired bootstrap contrasts, calibration metrics, proxy means, ensemble and ablation data.
 run_config.json records environment and simulation assumptions.

METHOD NOTES
Independent simulations use synthetic binary labels (116/350 and 92/350 positives in test),
 separate 400-unit validation sets, shared latent noise across corruption conditions,
 severity-dependent shifts, 30 simulated stochastic probabilities, validation-referenced
 quality component and score midranks, and validation-only L2 logistic stacking.
 No real PhysioNet or CirCor recordings are accessed. The simulated logit variants are not trained models.
 ECE uses 15 equal-width confidence bins. AURC and AUGRC use right-endpoint group integration.
 Fixed-coverage risk takes the first complete tied-score group reaching the requested coverage.
 Bootstrap resamples units jointly across selectors, 95% percentile intervals, two-sided
 sign-tail p estimates with +1 correction, Holm adjustment over 10 comparisons per condition.
 Original simulation parameters, prediction-level files and the cited companion CSV package
 are not supplied; new assumptions are documented in code and are not fitted to the published targets.
 Exact independent replication requires original generator code, random seeds/states, raw
 predictions, validation proxy data, shift parameters and the original metric conventions.
 Do not substitute newly generated results for manuscript values without updating the manuscript.
