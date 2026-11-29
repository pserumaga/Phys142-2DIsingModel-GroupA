# Phys142-2DIsingModel-GroupA
Physics 142/242 Computational Physics: Stochastic Methods and Path Integrals - Final Project - 2D Ising Model Group A: Peera Serumaga, Ethan Baker, Jacky Mei, Marcus Palombi-Long
Affiliation: UC San Diego

Summary: We use Metropolis Markov chain Monte Carlo for the 2D Ising model in an external field E(σ) = −J Σ_<ij> σ_i σ_j − B Σ_i σ_i ,   J = k_B = 1, on L × L periodic lattices up to L = 100. Every error bar accounts for autocorrelation. Also includes Wolff cluster updates, Binder-cumulant crossings, and finite-size scaling of χ.

What's included:
1. README.md (this document)
2. requirements.txt (python packages needed)
3. tests (folder with validation test for simulation)
4. src (claude) ("ising" folder that contains the simulation)
5. scripts (claude) (one script per analysis part a-d)
6. run_all.sh (command to run all simulation scripts)
7. .gitignore (hidden) (keeps Python cache files and run log out of git)

How to run it:

1. Download all folders and files from this repo
2. Setting up the simulation environment on MacOS: 
  - cd "path-to-ising-mcmc" #this is where your src and scripts folder should be
  - python3 -m venv .venv
  - source .venv/bin/activate
  - pip install -r requirements.txt
3. Simulating on MacOS:
  - python3 tests/test_exact.py
  - chmod +x run_all.sh #run this once to create executable
  - ./run_all.sh

AI Disclosure: The code for src and scripts was generated with Claude (Anthropic) and verified by our group. See the report's AI-disclosure section for more details. 
