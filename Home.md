# Development Guide

## Environment

`tmol` depends multiple external libraries, notably [pytorch](https://pytorch.org/) and the [pydata](http://pydata.org) software stack, and utilizes [conda](https://conda.io/docs/) to manage installation of these dependencies. 

A development and test environment can be bootstrapped via the [dev_setup](https://github.com/uw-ipd/tmol/blob/master/dev_setup) script. This script _requires_ a functional `conda` installation and, by default,
initializes a conda environment named `tmol`. It is _recommended_ that you
use [`direnv`](https://direnv.net) to ensure that the `tmol` environment
is activated.