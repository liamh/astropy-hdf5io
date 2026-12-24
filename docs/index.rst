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

Use ``list_groups`` or ``print_tree`` to inspect the file's hierarchy.

Saving nested structures with key names
---------------------------------------

``save_recursive`` traverses nested dictionaries and Munches, using their
keys as HDF5 group names rather than assigning serial numbers to the entries.
It also traverses the attributes in ``__dict__`` of objects that do not have
a ``to_hdf5`` method. Serializable leaf values are saved in the corresponding
groups. For example:

.. code-block:: python

   import astropy.units as u
   from astropy_hdf5io import load_recursive, save_recursive

   data = {"target": {"distance": 42 * u.pc, "age": 5 * u.yr}}
   saved = save_recursive(data, "target.hdf5")

   # Groups include /target/distance and /target/age.
   # `saved` maps the saved paths to their Python type names.
   restored = load_recursive("target.hdf5")
   distance = restored["target"]["distance"]

``load_recursive`` returns nested dictionaries by default; pass
``reconstruct_dicts=False`` for a flat dictionary keyed by paths such as
``target/distance``. It does not restore the original Munch or object type.
To obtain a Munch, install the optional dependency with
``python -m pip install 'astropy-hdf5io[munch]'`` and convert the result:

.. code-block:: python

   from munch import munchify

   restored_munch = munchify(load_recursive("target.hdf5"))
   distance = restored_munch.target.distance

``load_munch`` instead wraps ``fsc.hdf5_io.load``; use ``munchify`` with
``load_recursive`` for files written by ``save_recursive``.

There are important limits to this naming scheme:

* Keys are converted to strings and slashes become underscores. Spaces and
  leading digits are preserved. Non-string keys and keys containing slashes
  are not restored to their original form when loading.
* Different keys can produce the same name (for example, ``"a/b"`` and
  ``"a_b"``). A later value can overwrite an earlier one, so choose distinct
  names after sanitization.
* String keys beginning with ``_`` and callable values without a ``to_hdf5``
  method are skipped. Types supplied in ``skip_types`` are also skipped.
  Unsupported values produce a warning and are not reliably preserved.
* Empty names and the special HDF5 name ``"."`` cannot represent distinct
  child groups; names containing a null character are invalid in HDF5.
* Empty mappings and original container or object types are not preserved.
  ``save_recursive`` defaults to append mode and replaces an existing group
  at a saved leaf path; ``mode="w"`` overwrites the entire file.
* Files written by earlier versions may have spaces replaced with underscores
  and leading digits prefixed with ``n``. They remain readable with those old
  names; saving the same data again uses the new names and may leave the old
  groups in place.

Further information
-------------------

* `Source code and examples <https://github.com/liamh/astropy-hdf5io>`_
* `Report an issue <https://github.com/liamh/astropy-hdf5io/issues>`_
