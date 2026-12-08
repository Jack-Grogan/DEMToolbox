# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

### [0.0.33] - 2026-12-08

### Added
- `lacey_mixing_curve_fit`: new `n_tau_starts` and `k_starts` arguments controlling the grid of starting points used for multi-start fitting.
- `lacey_mixing_curve_fit`: `UserWarning` raised when the fitted mixing curve is flat.
- `lacey_mixing_curve_fit`: `ValueError` raised when fewer than 3 data points lie between `t0` and `tend`.
- `lacey_mixing_curve_fit`: `RuntimeError` raised when the fit fails from every starting point.

### Changed
- `lacey_mixing_curve` is now vectorised with NumPy, replacing the per-point list comprehension, which substantially speeds up fitting.
- `lacey_mixing_curve` and `lacey_mixing_curve_fit` now accept lists and tuples as array-like inputs, consistent with their docstrings.
- `lacey_mixing_curve_fit` now fits from multiple starting points and returns the result with the lowest sum of squared errors.
- `lacey_mixing_curve_fit` now bounds `tau` to the fitted window `[t0, tend]`.

### Deprecated
None

### Removed
None

### Fixed
- `lacey_mixing_curve_fit` could silently return a flat curve (M = M0) instead of fitting the data. This occurred when the fit started at `k = 0`, or when `tau` left the fitted window; in both cases the gradients are zero, and the optimiser reported convergence.
- `lacey_mixing_curve` no longer raises overflow warnings in `np.exp` for large `k` at times before `tau`.
- Lacey curve-fit tests: exact covariance assertions that called `np.isclose` without asserting the result (and so could never fail) were replaced with checks that the covariance is symmetric and negligibly small.
- `sample_3d_cylinder` tests: the invalid-rotation test now expects `TypeError`, matching the documented behaviour of the function.


## [0.0.32] - 2026-07-30

### Added
Ability to specify the weighting column for the calculation of velocity vector fields. The user can now specify a column in the particle data to be used as weights for the calculation of the velocity vector field. This allows for more accurate representation of the velocity field, especially in cases where certain particles have more influence on the flow than others i.e. when particles have different sizes or masses. Added tests for this new functionality.

### Changed
None

### Deprecated
None

### Removed
None

### Fixed
None


### Changed

## [0.0.31] - 2026-07-21

### Added
None

### Changed
Performance improvements to Lacey mixing index calculation. The calculation of the Lacey mixing 
index has been optimized to reduce the number of computations required, resulting in faster 
execution times for large datasets. 

### Deprecated
None

### Removed
None

### Fixed
None


## [0.0.29] - 2026-07-01

### Added
Tests made more extensive

### Changed
Some error messages have been updated to be more informative and helpful for users. 
Some dead code loops in the sampling functions have been removed to improve efficiency and reduce unnecessary computations.

### Deprecated
None

### Removed
min max bounds switching checks that were impossible to trigger have been removed from the sampling functions. These checks were intended to ensure that the minimum and maximum bounds provided by the user were in the correct order, but they were not necessary as the sampling functions already handle this internally.

### Fixed
None

## [0.0.29] - 2026-07-01

### Added
None

### Changed
Centering of the meshgrid in sample_3d has been updated to be optional rather than the default behavior. The center_meshgrid parameter in sample_3d now defaults to False, meaning that the meshgrid will not be centered on the bounds provided unless the user explicitly sets center_meshgrid to True. This change was made to provide more flexibility in how the meshgrid is generated, as centering may not always be desired. This functiomality is only needed when the user is sampling with a cube length rather than a resolution, as the meshgrid will always be centered when sampling with a resolution.

### Deprecated
None

### Removed
None

### Fixed
None

## [0.0.28] - 2026-06-30

### Added
Method save to ParticleSamples class to save the sampled cells as a StructuredGrid in 3D space. If filename is provided, the StructuredGrid will be saved as a .vtk file with the specified name. If filename is not provided, the StructuredGrid will be saved as a .vtk file with the name of the samples column. This is a more efficient way to save the sampled cells than using the to_vtm method, as it does not require rendering the cubes in 3D space. Added tests for this new functionality.

### Changed
None

### Deprecated
None

### Removed
None

### Fixed
None

## [0.0.27] - 2026-06-30

### Added
None

### Changed
None

### Deprecated
None

### Removed
None

### Fixed
Transformations of the cubes in the to_vtm method of the ParticleSamples class have been updated to 
ensure that the cubes are correctly aligned with the original vectors. This was done by applying 
the rotation matrix to each individual cube before adding it to the MultiBlock object, rather than 
applying the transformation to the entire MultiBlock object after all cubes have been added. 
This change ensures that each cube is correctly oriented in 3D space.

## [0.0.26] - 2026-06-30

### Added
Method to_vtm to ParticleSamples class to render the sampled cells as cubes in 3D space. If output_file is provided, the rendered cubes will be saved as a .vtm file with the specified name. If output_file is not provided, the rendered cubes will be saved as a .vtm file with the name of the samples column. vtp files are saved for each individual cube in the sample space, in a folder named after the samples column.

### Changed
ParticleSamples now also has the option to store the normal vector of the sampled cells in addition to the bounds and centers. This allows for more information about the orientation of the sampled cells to be stored and accessed. Sample_3d has been updated to include the normal vector in the ParticleSamples object returned from the sampling function. The docstring for sample_3d has been updated to reflect these changes.

### Deprecated
None

### Removed
None

### Fixed
None


## [0.0.25] - 2026-06-22

### Added
Functionality in sample_3d to specify a cube length rather than a resolution for the sampling grid. This allows for more control over the size of the cells in the sampling grid, which can be useful for certain applications. Added tests for this new functionality.

### Changed
With this functionality, the resolution parameter in sample_3d is now optional and defaults
to `False`. If the user specifies a cube length, the resolution must be set to `False`. If the user does not specify a cube length, the resolution must be defined as a list of three integers. The docstring for sample_3d has been updated to reflect these changes.

### Deprecated
None

### Removed
None

### Fixed
None


## [0.0.24] - 2026-02-22

### Added
None

### Changed
DEMToolbox.mixing.lacey_mixing has been renamed to DEMToolbox.mixing.lacey_mixing_curve_fit to better reflect the functionality of the module. The function lacey_mixing_curve_fit has been updated to return the covariance of the fitted parameters instead of the r2 score, as this is more informative for assessing the quality of the fit. The docstring for lacey_mixing_curve_fit has been updated to reflect these changes.

### Deprecated
DEMToolbox.mixing.lacey_mixing is now deprecated. Users should switch to using DEMToolbox.mixing.lacey_mixing_curve_fit instead. r2 score is no longer returned by lacey_mixing_curve_fit, so users should not rely on this metric for assessing fit quality. This change was implemented due to the different ways in which r2 score can be calculated with one of the methods allowing for negative r2 scores and the other not, which could lead to confusion.

### Removed
DEMToolbox.mixing.lacey_mixing has been removed. Users should switch to using DEMToolbox.mixing.lacey_mixing_curve_fit instead. The r2 score is no longer returned by lacey_mixing_curve_fit.

### Fixed
None

### Security
None

## [0.0.23] - 2025-10-06

### Added
Added data regarding bounds and centers to ParticleSamples object returned from
sampling functions. This aids post procssing as the user can now easily access the
bounds and centers of each sample in each dimension. Added tests for this new
functionality.

### Changed
None

### Deprecated
None

### Removed
None

### Fixed
None

### Security
None

## [0.0.22] - 2025-09-02

### Added
Added functionality to sample_1d, sample_2d and sample_3d to allow user to
specify bounds as arrays and lists rather than just lists or vtk files.

### Changed
None

### Deprecated
None

### Removed
None

### Fixed
None

### Security
None


## [0.0.21] - 2025-09-02

### Added
None

### Changed
Internal changes in sample_1d to reflect the change away from the need for container data.

### Deprecated
None

### Removed
None

### Fixed
None

### Security
None

## [0.0.20] - 2025-09-02

### Added
Added a long awaited changelog. Added functionality for particle sampling
across the bounds of a user defined bounding box rather than requiring a 
vtk file. Added aditional test for this new functionality.

### Changed
Changed the container data field in sample inputs to bounds to match more
general functionality.

### Deprecated
None

### Removed
2D slice bounds, and as a consequnce vector field bounds, now in cartesian 
coordintes rather than the specified vector coordinate system. The bounds must therefore be given in the form [ $x$<sub>min</sub>, $x$<sub>max</sub>, $y$<sub>min</sub>, $y$<sub>max</sub>, $z$<sub>min</sub>, $z$<sub>max</sub> ].

### Fixed
Ambiguity in resolution fields.

### Security
None
