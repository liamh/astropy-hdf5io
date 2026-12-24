astropy-hdf5io
==============

``astropy-hdf5io`` adds HDF5 serialization support for Astropy objects to
`fsc.hdf5-io <https://github.com/FrescolinoGroup/pyhdf5io/>`_.
Importing the package registers serializers for supported Astropy types.

Install
-------

Install the package and its dependencies with pip:

.. code-block:: console

   python -m pip install astropy-hdf5io

Quick start
-----------

Import ``astropy_hdf5io`` before using ``fsc.hdf5_io.save`` and
``fsc.hdf5_io.load``. The import registers the Astropy serializers.

.. code-block:: python

   import astropy.units as u
   from astropy.time import Time
   from fsc.hdf5_io import load, save
   import astropy_hdf5io

   distance = 1171 * u.Mpc
   observation_time = Time("2023-01-01T00:00:00")

   save(distance, "distance.hdf5")
   save(observation_time, "time.hdf5")

   loaded_distance = load("distance.hdf5")
   loaded_time = load("time.hdf5")

Supported types
---------------

The package supports Astropy quantities, times, coordinates and coordinate
representations, tables (including ``QTable`` and ``TimeSeries``), and nested
dictionary or Munch structures. See the
`project README <https://github.com/liamh/astropy-hdf5io#supported-types>`_
for the complete list.

HDF5 groups
-----------

Use the group helpers to store multiple objects in one file:

.. code-block:: python

   from astropy_hdf5io import load_from_group, save_to_group
   import astropy.units as u

   save_to_group(42 * u.pc, "observations.hdf5", "target/distance")
   distance = load_from_group("observations.hdf5", "target/distance")

The helpers also include ``list_groups``, ``print_tree``, ``save_recursive``,
and ``load_recursive``. ``load_munch`` requires the optional ``munch``
dependency, installable with ``python -m pip install 'astropy-hdf5io[munch]'``.

Further information
-------------------

* `Source code and examples <https://github.com/liamh/astropy-hdf5io>`_
* `Report an issue <https://github.com/liamh/astropy-hdf5io/issues>`_
