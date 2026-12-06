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


