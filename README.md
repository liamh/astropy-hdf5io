# astropy-hdf5io

[![PyPI version](https://badge.fury.io/py/astropy-hdf5io.svg)](https://badge.fury.io/py/astropy-hdf5io)
[![Tests](https://github.com/liamh/astropy-hdf5io/workflows/Tests/badge.svg)](https://github.com/liamh/astropy-hdf5io/actions)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

HDF5 serialization support for AstroPy objects using `fsc.hdf5-io`.

## Features

- **Seamless integration** with `fsc.hdf5-io` for saving/loading AstroPy objects to HDF5
- **Hierarchical organization** with group-level save/load and recursive dict/Munch support
- **Comprehensive type support** including:
  - `Quantity` (with units, including logarithmic units)
  - `Time` (all formats and scales)
  - `SkyCoord` and coordinate frames
  - `Table`, `QTable`, and `TimeSeries`
  - Coordinate representations and differentials
  - `EarthLocation`, `Angle`, `Longitude`, `Latitude`, `Distance`
- **Metadata preservation** for tables and columns
- **Masked columns** support

## Installation

```bash
pip install astropy-hdf5io
```

### Requirements

- Python ≥ 3.10
- astropy ≥ 5.0
- fsc.hdf5-io ≥ 1.0
- h5py ≥ 3.0
- numpy ≥ 1.20

## Quick Start

```python
import astropy.units as u
from astropy.table import QTable
from astropy.time import Time
from astropy.coordinates import SkyCoord
from fsc.hdf5_io import save, load

# Just import astropy_hdf5io to enable serialization
import astropy_hdf5io

# Create AstroPy objects
distance = 1171 * u.Mpc
time = Time('2023-01-01T00:00:00')
coord = SkyCoord(ra=10.68458*u.degree, dec=41.26917*u.degree, distance=distance)

# Save to HDF5
save(distance, 'distance.hdf5')
save(time, 'time.hdf5')
save(coord, 'coord.hdf5')

# Load from HDF5
loaded_distance = load('distance.hdf5')
loaded_time = load('time.hdf5')
loaded_coord = load('coord.hdf5')

print(loaded_distance)  # 1171.0 Mpc
print(loaded_time)      # 2023-01-01 00:00:00.000
print(loaded_coord)     # <SkyCoord ...>
```

## Examples

### Working with Quantities

```python
import astropy.units as u
from astropy.table import QTable
from astropy.time import Time
from astropy.coordinates import SkyCoord
from fsc.hdf5_io import save, load
import astropy_hdf5io

# Scalar and array quantities
quantity = 42.0 * u.pc
velocities = [100, 200, 300] * u.km / u.s

save(quantity, 'quantity.hdf5')
save(velocities, 'velocities.hdf5')

loaded_quantity = load('quantity.hdf5')
loaded_velocities = load('velocities.hdf5')

print(loaded_quantity)  # 42.0 pc
print(loaded_velocities)  # [100, 200, 300] km / s
```

### Working with Times

```python
from astropy.time import Time
from fsc.hdf5_io import save, load

# Different time formats
time = Time(['2023-01-01', '2023-01-02'])
save(time, 'time.hdf5')
loaded_time = load('time.hdf5')
print(loaded_time)
```

### Working with Coordinates

```python
from astropy.coordinates import SkyCoord
from fsc.hdf5_io import save, load

coord = SkyCoord(ra=10*u.degree, dec=20*u.degree)
save(coord, 'coord.hdf5')
loaded_coord = load('coord.hdf5')
print(loaded_coord)
```

### Working with Tables

```python
from astropy.table import QTable
from fsc.hdf5_io import save, load

qtable = QTable({'distance': [100, 200] * u.Mpc})
save(qtable, 'qtable.hdf5')
loaded_qtable = load('qtable.hdf5')
print(loaded_qtable)
```

## Development

Requires Python ≥ 3.10.
