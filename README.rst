viscm
=====

This is a little tool for analyzing colormaps and creating new colormaps.

Downloads:
  * https://pypi.python.org/pypi/viscm/
  * https://anaconda.org/conda-forge/viscm/

Code and bug tracker:
  https://github.com/matplotlib/viscm

Contact:
  Nathaniel J. Smith <njs@pobox.com> and Stéfan van der Walt <stefanv@berkeley.edu>

Dependencies:
  * Python 3.12+
  * `colorspacious <https://pypi.python.org/pypi/colorspacious>`_ 1.1+
  * Matplotlib 3.5+
  * NumPy 1.22+
  * SciPy 1.8+
  * one of PyQt6, PySide6

License:
  MIT, see `LICENSE <LICENSE>`__ for details.


Installation
------------

This is a GUI application, and requires Qt Python bindings.
They can be provided by PyQt (GPL) or PySide (LGPL)::

  $ pip install viscm[PySide]

...or::

  $ pip install viscm[PyQt]


Usage
-----

::

  $ viscm view jet
  $ viscm edit

There is some information available about how to interpret the
resulting visualizations and use the editor tool `on this website
<https://bids.github.io/colormap/>`_.


Saving and reopening a colormap
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the editor, choose **File > Save** and keep the ``.jscm`` extension.
The file stores the colormap and its editing parameters as JSON.
For example, if you saved ``sunset.jscm`` in the current directory,
reopen it in the editor or inspect it in the viewer with::

  $ viscm edit sunset.jscm
  $ viscm view sunset.jscm

To try both commands without creating a file, run them from the
repository root with ``viscm/examples/sample_linear.jscm`` in place
of ``sunset.jscm``.


Reproducing viridis
^^^^^^^^^^^^^^^^^^^

Load `viridis AKA option_d.py <https://github.com/BIDS/colormap/>`__ using::

  viscm --uniform-space buggy-CAM02-UCS -m Bezier edit /tmp/option_d.py

Note that there was a small bug in the assumed sRGB viewing conditions
while designing viridis. It does not affect the outcome by much. Also
see :code:`viscm --help`.
