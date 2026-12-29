"""Build just the optional in-place diffuse sweep extension."""
from Cython.Build import cythonize
from setuptools import Extension, setup

extension = Extension('scripts._sweep', ['scripts/_sweep.pyx'],
                      extra_compile_args=['-O3', '-fno-fast-math', '-ffp-contract=off'])
setup(name='beatrice-sweep', packages=['scripts'],
      ext_modules=cythonize([extension], build_dir='build'))
