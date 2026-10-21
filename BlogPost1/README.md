# Blog Post 1: The P-Value — What It Really Means

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: September 2026  
**Primary Question**: *What is a p-value, why is it so widely misunderstood, and why does statistical significance not imply practical importance?*  

---

## Directory Structure

Following the reproducible structure of `BlogPost3`:

```text
1/
├── README.md                      # Replication guide and project documentation
├── BlogPost1.qmd                  # Quarto source document for Blog Post 1
├── BlogPost1.html                 # Compiled standalone HTML publication
├── BlogPost1.pdf                  # Standalone compiled PDF publication
├── code/
│   └── simulation.py              # Standalone Python script for null distribution and simulation study
├── data/
│   └── simulation_results.csv     # Monte Carlo simulation data across sample sizes
└── results/
    ├── figures/
    │   ├── fig1_null_distribution.png
    │   ├── fig1_null_distribution.pdf
    │   ├── fig2_simulation.png
    │   └── fig2_simulation.pdf
    └── tables/
        └── tbl_simulation.csv     # Simulation output table
```

---

## Replication Instructions

1. **Run Standalone Code**:
   Execute the standalone script to generate all simulation data, tables, and figures:
   ```bash
   python3 code/simulation.py
   ```

2. **Render Quarto Publications**:
   Compile the clean Quarto document (which references the generated figures and tables without embedded code blocks):
   ```bash
   quarto render BlogPost1.qmd --to html
   quarto render BlogPost1.qmd --to pdf
   ```
