# G11 final runner

This directory contains the exact final runner and the versioned decoder used for the final UCF101 selection-to-assessment experiment. The runner expects the audited repository modules and the fixed capacity checkpoint tool. The decoder repair accepts a header/effective-frame discrepancy of at most two only when native bytes and showinfo records agree. It keeps strict timestamp, geometry and 20-frame window checks.

The final numerical evidence used by this runner is kept in the local management archive. Raw UCF101 media, model checkpoints and paper artifacts are intentionally excluded from this code-only repository. Reproducible public evidence remains under `results/public_heldout`.
