# 2026-12-01 (Tuesday) [0 days left]

## Progress
- Introduction

# 2026-11-30 (Monday) [1 day left]

## Progress
- Work on Monte Carlo section
- Ensure formal requirements for the thesis

# 2026-11-29 (Sunday) [2 days left]

## Progress
- Finish experiment and implementation sections

# 2026-11-28 (Saturday) [3 days left]

## Progress
- Finish accuracy section

# 2026-11-27 (Friday) [4 days left]

## Progress
- Finish bias and variance plot

# 2026-11-26 (Thursday) [5 days left]

## Progress
- Start writing introduction
- Add speedup plot

# 2026-11-25 (Wednesday) [6 days left]

## Progress
- Cleanup code base and generate MLMC accuracy results
- Add bias and variance plot

# 2026-11-24 (Tuesday) [7 days left]

## Progress
- Busy

# 2026-11-23 (Monday) [8 days left]

## Progress
- Still working on setting up accuracy results
- Had to take a break

# 2026-11-22 (Sunday) [9 days left]

## Progress
- Setting up accuracy results

# 2026-11-21 (Saturday) [10 days left]

## Progress
- Wrote down linear solver implementation

# 2026-11-20 (Friday) [11 days left]

## Progress
- Writing implementation and experiments section

## Next tasks
- Continue describing linear solver implementation

# 2026-11-19 (Thursday) [12 days left]

## Progress
- Mean time per sample plot across batch/system size for stages (assembly/solution/reduction) in single and double precision
- Speedup plot with data from RTX4080 on cluster

# 2026-11-18 (Wednesday) [13 days left]

## Progress
- Reworked benchmark code (setup bash script for parameter sweep and simpler file format)
- Preparing plots from experiment data

# 2026-11-17 (Tuesday) [14 days left]

## Progress
- Setup timing for assembly, solve and reduction

## Next tasks
- Generate plots from timing data
- Setup parameter sweep

# 2026-11-16 (Monday) [15 days left]

## Progress
- Add assembly kernel

# 2026-11-15 (Sunday) [16 days left]

## Progress
- Start describing implementation

# 2026-11-14 (Saturday) [17 days left]

## Progress
- Restructure thesis in terms of sections and subsections instead of chapter
- Write down concrete test problem for experiments

# Next tasks
- Run experiments

# 2026-11-13 (Friday) [18 days left]

## Progress
- Reworked linear system assembly and storage to make experiments easier to run and interpret

## Next tasks
- Run residual and timing experiments

# 2026-11-12 (Thursday) [19 days left]

## Progress
- Reworked concrete problem for experiments to make analysis simpler

# 2026-11-11 (Wednesday) [20 days left]

## Progress
- Planning implementation and experiments sections

# 2026-11-10 (Tuesday) [21 days left]

## Progress
- Busy

# 2026-11-09 (Monday) [22 days left]

## Progress
- Busy

# 2026-11-08 (Sunday) [23 days left]

## Progress
- Wrote down general rule for choosing computational tolerance

## Next tasks
- Start working on experiment section

# 2026-11-07 (Saturday) [24 days left]

## Progress
- Taking a break

# 2026-11-06 (Friday) [25 days left]

## Progress
- Sketched main statements required for the bias and variance bounds
- Removed unnecessary material

## Next tasks
- Write down general choice of computational error parameter in MPML
- Finish up proof for the bias and variance bounds of model problem

# 2026-11-05 (Thursday) [26 days left]

## Progress
- Identified the essential theoretical results needed
- Collected references for proof citations

## Next tasks
- Write down all of the main bounds, give proofs/citations where possible

# 2026-11-04 (Wednesday) [27 days left]

## Progress
- Reducing theory to essential parts necessary to establish uniform mean and variance bounds

## Next tasks
- Establish sample uniform domain average and finite difference approximation error

# 2026-11-03 (Tuesday) [28 days left]

## Progress
- Introduce diffusion problem with random data

## Next tasks
- Show unique solvability of random data problem

# 2026-11-02 (Monday) [29 days left]

## Progress
- Finish basic estimator section
- Start working on inexact MLMC

## Next tasks
- Write down the formula for choosing computational error on each level

# 2026-11-01 (Sunday) [30 days left]

## Progress
- Establishing adaptive MC algorithm
- Organizing the MLMC theory exposition

## Next tasks
- Write down sample variance MSE result

# 2026-10-31 (Saturday) [31 days left]

## Progress
- Start writing up MLMC error analysis and cost estimation

## Next tasks
- Establish practical algorithm for bounding MLMC error

# 2026-10-30 (Friday) [32 days left]

## Progress
- Started writing the MLMC section

## Next tasks
- Introduce computational error in MLMC

# 2026-10-29 (Thursday) [33 days left]

## Progress
- Refined definition of composite trapezoidal rule and stated error bound

# 2026-10-28 (Wednesday) [34 days left]

## Progress
- Wrote section on grids and grid norms
- Started writing section on numerical integration

## Next tasks
- Motivate trapezoidal rule
- Add trapezoidal rule error bound
- Establish QoI error decomposition at the end of numerical integration section
- Cleanup finite difference section based on the changes made to the previous sections

# 2026-10-27 (Tuesday) [35 days left]

## Progress
- Defined continuous and discrete QoI
- Finished first draft of the error analysis

## Next tasks
- Trapezoidal rule error estimate
- Proper treatment of grid norm
- Cleanup stability proof by properly introducing discrete Laplacian
- Include inexact computations in error bound

# 2026-10-26 (Monday) [36 days left]

## Progress
- Defined finite difference operator to motivate finite difference method
- Introduced consistency and stability of the finite difference method

# Next tasks
- Finish the stability proof
- Introduce QoI and show second order convergence/error bound

# 2026-10-25 (Sunday) [37 days left]

## Progress
- Wrote down finite difference method and proved SPD

## Next tasks
- Show consistency and stability of finite difference method

# 2026-10-24 (Saturday) [38 days left]

## Progress
- Defined ODE problem and established unique solution representation

## Next tasks
- Start describing the finite difference method used to discretize the problem

# 2026-10-23 (Friday) [39 days left]

## Progress
- Finished reading up on PDE theory and noted down essential concepts for the thesis
- Drafted structure for presenting the model problem
    - General steady state diffusion PDE problem (classical solution, no further theory)
    - One-dimensional specialization with additional assumptions to show that the problem is well posed
    - Introduce random data for the MLMC application
    - Describe finite difference method, additional regularity assumptions to show second-order convergence

## Next tasks
- Fill out the drafted structure for the model problem
    - Start tomorrow with showing that the problem is well posed

# 2026-10-22 (Thursday) [40 days left]

## Progress
- Reading up on PDE and finite difference method theory
- Writing model problem section

## Next Tasks
- Continue writing model problem section

## Notes
- Need to pick up the pace when writing. Spend less time on details, simply formulate the main ideas and move on (leave a TODO).

# 2026-10-21 (Wednesday)

## Progress
- Added minimal docs for repo
- Setup thesis
- Reading up on theory for writing first section on the model problem

## Next Tasks
- Write model problem section

# 2026-10-20 (Tuesday)

## Progress
- Added theoeretical required upper bound for residual
- Examined first speedup results for large batch sizes

## Next Tasks
- Write brief docs for repository
- Start drafting thesis

# 2026-10-19 (Monday)

## Progress
- Busy

# 2026-10-18 (Sunday)

## Progress
- Setup native linux environment for better cluster workflow

# 2026-10-17 (Saturday)

## Progress
- Taking a break

# 2026-10-16 (Friday)

## Progress
- First results on cluster which are much more stable (~1% CV)
    - FP32 is consistently around 10% slower than FP64
    - Preparing more comprehensive data evaluation and profiling to determine cause  

# 2026-10-15 (Thursday)

## Progress
- Simplified dependencies for project setup on cluster

# 2026-10-14 (Wednesday)

## Progress
- Setup ASC cluster access
- Preparing environment for experiment run on cluster

# 2026-10-13 (Tuesday)

## Progress
- Busy with appointments

# 2026-10-12 (Monday)

## Progress
- Discussed current results and next steps

## Next Tasks
- Add required relative residual upper bound from Josef's paper to residual plot (using k_p=0.4)
- Reduce noise in GPU timing
    - Try running on cluster
    - Try increasing batch size/work
    - Try timing individual operations, e.g. only solve

# 2026-10-11 (Sunday)

## Progress
- Finished level evaluator implementation
- Setup and ran initial experiments
    - Comparing cuSparse Tridiagonal GPU solver in single and double precision for one representative sample set across discretization levels
        - Absolute QoI error
        - Convergence rate check
        - Relative residual
        - Sample to QoI GPU timing with varying batch sizes

## Issues
- GPU timing has large standard deviation

# 2026-10-10 (Saturday)

## Progress
- Taking a break today

# 2026-10-09 (Friday)

## Progress
- Refactored and tested assembler to reflect linear system changes
- Started preparing level evaluator abstraction for experiments

## Next tasks
- Finish level evaluator implementation
- Setup and run experiments

# 2026-10-08 (Thursday)

## Progress
- Transferred memory ownership to linear system batch abstraction to make working with multiple precisions easier
- Implemented and tested converting between precisions

## Next Tasks
- Refactor assembler to match changed linear system abstraction
- Implement residual computation
- Start working on numerical experiment setup

# 2026-10-07 (Wednesday)

## Progress
- Extended tests to diagnose difference between dense and tridiagonal solver (comparing residual, examining condition number)
    - Solution difference seems to increase with matrix size (condition number grows)
    - Likely a numerical issue, since the dense and tridiagonal solvers use different algorithms (CR/PCR vs LU)
- Preparing more comprehensive numerical experiments

# 2026-10-06 (Tuesday)

## Progress
- Finished FP32/FP64 tridiagonal solver implementation using cuSparse
- Added FP32/FP64 dense solver as reference
- Wrote tests to validate correctness of tridiagonal solver
    - Correct matrix assembly and solve with partial/full batches and solver reuse for a test system with known solution.

## Issues
- Dense and tridiagonal solvers produce slightly different solution in FP32 (relative difference ~1e-4)
